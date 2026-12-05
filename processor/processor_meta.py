from functools import partial
import os
import time
import logging
import os.path as osp
import torch
import torch.nn as nn
from torch.cuda import amp
import torch.nn.functional as F
import torch.distributed as dist

from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from loss.triplet_loss import (
    DirectionTripletLoss,
    HistoryTripletLoss,
    MultiTripletLoss,
    SplitTripletLoss,
    TripletLoss,
    WeightTripletLoss,
)

from torch.nn.utils.stateless import functional_call


def _pairwise_geom_swd(feat_tr, lab_tr, feat_te, lab_te, max_pairs=2048):
    def _sample_dists(feats, labs):
        with torch.no_grad():
            dmat = torch.cdist(feats, feats)
            eq = labs[:, None].eq(labs[None, :])
            pos_mask = torch.triu(eq, diagonal=1)
            neg_mask = torch.triu(~eq, diagonal=1)
            pos_d = dmat[pos_mask]
            neg_d = dmat[neg_mask]
            def _down(x):
                if x.numel() <= max_pairs:
                    return x
                idx = torch.randperm(x.numel(), device=x.device)[:max_pairs]
                return x[idx]
            return _down(pos_d), _down(neg_d)

    pos_tr, neg_tr = _sample_dists(feat_tr, lab_tr)
    pos_te, neg_te = _sample_dists(feat_te, lab_te)
    loss_pos = 0.0 * (feat_tr.sum() + feat_te.sum())
    loss_neg = loss_pos
    if pos_tr.numel() > 1 and pos_te.numel() > 1:
        loss_pos = (pos_tr.sort().values - pos_te.sort().values).abs().mean()
    if neg_tr.numel() > 1 and neg_te.numel() > 1:
        loss_neg = (neg_tr.sort().values - neg_te.sort().values).abs().mean()
    return loss_pos + loss_neg


def do_train_meta(
    cfg,
    epoch_s,
    model,
    train_loader,
    train_loader_normal,
    val_loaders,
    optimizer,
    scheduler,
    num_domains,
    num_classes,
    num_images,
    num_queries,
    local_rank,
    train_type,
    speid2num_classes,
    **kwargs,
):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = f"cuda:{local_rank}"
    if train_type == "meta":
        epochs = cfg.CHANGE.METHODS.META_LEARNING_MAX_EPOCHS
    else:
        epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("OGReID.Training")
    logger.info("start training")

    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print("Using {} GPUs for training".format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], find_unused_parameters=True
            )

    loss_meter = AverageMeter()
    id_loss_meter = AverageMeter()
    tri_loss_meter = AverageMeter()
    spec_loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    id_loss = F.cross_entropy
    if cfg.CHANGE.LOSS.HISTORY_TRIPLET_LOSS:
        tri_loss = HistoryTripletLoss(
            num_pids=num_classes, margin=cfg.SOLVER.MARGIN, device=device
        )
    elif cfg.CHANGE.LOSS.DIRECTION_TRIPLET_LOSS:
        tri_loss = DirectionTripletLoss(
            num_imgs=num_images, hidden_size=768, margin=cfg.SOLVER.MARGIN
        )
    elif cfg.CHANGE.LOSS.SPLIT_TRIPLET_LOSS:
        tri_loss = SplitTripletLoss(margin=cfg.SOLVER.MARGIN)
    elif cfg.CHANGE.LOSS.MULTI_TRIPLET_LOSS:
        tri_loss = MultiTripletLoss(
            margin=cfg.SOLVER.MARGIN, randperm=cfg.CHANGE.LOSS.MULTI_TRIPLET_RANDPERM
        )
    elif cfg.CHANGE.LOSS.WEIGHT_TRIPLET_LOSS:
        tri_loss = WeightTripletLoss(margin=cfg.SOLVER.MARGIN)
    else:
        tri_loss = TripletLoss(margin=cfg.SOLVER.MARGIN)

    scaler = amp.GradScaler()

    forward_type = "species"

    ENABLE_SPECIES_HEAD = bool(getattr(getattr(cfg, "CHANGE").METHODS, "ENABLE_SPECIES_HEAD", True))

    optimizer_train = kwargs.get("optimizer_train")
    scheduler_train = kwargs.get("scheduler_train")

    for epoch in range(epoch_s, epochs + 1):
        start_time = time.time()
        loss_meter.reset(); id_loss_meter.reset(); tri_loss_meter.reset(); spec_loss_meter.reset(); acc_meter.reset()

        scheduler.step(epoch)
        if scheduler_train is not None:
            scheduler_train.step(epoch)
        model.train()

        for n_iter, (meta_train_batch, meta_test_batch) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            batch_size = 0

            img_train, pids_train, _, _, spes_train, _, marks_train, train_local_pids = meta_train_batch
            img_test,  pids_test,  _, _, spes_test,  _, marks_test,  test_local_pids  = meta_test_batch

            img_train = img_train.to(device, non_blocking=True)
            pids_train = pids_train.to(device, non_blocking=True)
            spes_train = spes_train.to(device, non_blocking=True)
            marks_train = marks_train.to(device, non_blocking=True)
            train_local_pids = train_local_pids.to(device, non_blocking=True)

            img_test = img_test.to(device, non_blocking=True)
            pids_test = pids_test.to(device, non_blocking=True)
            spes_test = spes_test.to(device, non_blocking=True)
            marks_test = marks_test.to(device, non_blocking=True)
            test_local_pids = test_local_pids.to(device, non_blocking=True)

            batch_size = img_train.size(0) + img_test.size(0)

            with amp.autocast(enabled=True):
                out_train = model(
                    forward_type=forward_type,
                    x=img_train,
                    label=pids_train,
                    spe_label=spes_train,
                    enable_species=True,
                )
                if isinstance(out_train, (tuple, list)) and len(out_train) >= 3:
                    score_train, score_spe_train, feat_train, extra_train = out_train
                else:
                    score_train, feat_train, extra_train = out_train, None, None

                loss_train_id = id_loss(score_train, pids_train)
                loss_train_tri = tri_loss(feat_train, pids_train)[0]
                loss_train_spec = id_loss(score_spe_train, train_local_pids) if (ENABLE_SPECIES_HEAD and score_spe_train is not None) else torch.zeros((), device=img_train.device)
                loss_intra = loss_train_id + loss_train_tri + loss_train_spec

            base_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            param_dict = dict(base_model.named_parameters())
            buffer_dict = dict(base_model.named_buffers())
            full_state = {**param_dict, **buffer_dict}

            with amp.autocast(enabled=True):
                out_test = functional_call(
                    base_model,
                    full_state,
                    args=(),
                    kwargs={
                        "forward_type": forward_type,
                        "x": img_test,
                        "label": pids_test,
                        "spe_label": spes_test,
                        "enable_species": False,
                    },
                )

                if isinstance(out_test, (tuple, list)) and len(out_test) >= 3:
                    score_test, score_spe_test, feat_test, extra_test = out_test
                else:
                    score_test, feat_test, extra_test = out_test, None, None

                loss_test_id = id_loss(score_test, pids_test)
                loss_cross = loss_test_id

                use_pair_align        = getattr(cfg.CHANGE.METHODS, "PAIRWISE_ALIGN", True)
                pair_align_weight     = getattr(cfg.CHANGE.METHODS, "PAIRWISE_ALIGN_WEIGHT", 0.6)
                pair_align_max_pairs  = getattr(cfg.CHANGE.METHODS, "PAIRWISE_MAX_PAIRS", 2048)

                if use_pair_align:
                    loss_pair = _pairwise_geom_swd(feat_train, pids_train, feat_test, pids_test, max_pairs=pair_align_max_pairs)
                else:
                    loss_pair = torch.zeros((), device=feat_train.device)

                loss_total = loss_intra + loss_cross + pair_align_weight * loss_pair

            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            acc = (score_test.max(1)[1] == pids_test).float().mean()
            loss_meter.update(loss_total.item(), batch_size)
            id_loss_meter.update((loss_train_id + loss_test_id).item(), batch_size)
            tri_loss_meter.update(loss_train_tri.item(), batch_size)
            spec_loss_meter.update(loss_train_spec.item(), batch_size)
            acc_meter.update(acc.item(), 1)

            if (n_iter + 1) % log_period == 0:
                logger.info(
                    f"Epoch[{epoch}/{epochs}] "
                    f"Iter[{n_iter+1}/{len(train_loader)}] "
                    f"Loss {loss_meter.avg:.3f} "
                    f"Acc {acc_meter.avg:.3f} "
                    f"Lr {scheduler._get_lr(epoch)[0]:.2e}"
                )

        logger.info(f"Epoch {epoch} done. Total time: {time.time() - start_time:.1f}s")

        is_main_process = (not cfg.MODEL.DIST_TRAIN) or (local_rank == 0)
        if is_main_process:
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            ckpt = {
                "cfg": cfg,
                "epoch": epoch,
                "model": state_dict,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            ckpt_path = osp.join(cfg.OUTPUT_DIR, f"ckpt_{epoch}.pth")
            torch.save(ckpt, ckpt_path)
            prev_ckpt_path = osp.join(cfg.OUTPUT_DIR, f"ckpt_{epoch - 1}.pth")
            if osp.exists(prev_ckpt_path):
                os.remove(prev_ckpt_path)

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(
                        model.state_dict(),
                        osp.join(cfg.OUTPUT_DIR, f"{cfg.MODEL.NAME}_{train_type}_{epoch}.pth"),
                    )
            else:
                torch.save(
                    model.state_dict(),
                    osp.join(cfg.OUTPUT_DIR, f"{cfg.MODEL.NAME}_{train_type}_{epoch}.pth"),
                )


    # ---- Training finished: run evaluation once ----
    if eval_period > 0:
        _evaluate_meta_model(
            cfg, model, val_loaders, num_queries,
            device, local_rank, forward_type,
            epoch_label=epochs,
        )

    if local_rank == 0:
        last_ckpt = osp.join(cfg.OUTPUT_DIR, f"ckpt_{epoch}.pth")
        if osp.exists(last_ckpt):
            os.remove(last_ckpt)


def _evaluate_meta_model(
    cfg, model, val_loaders, num_queries,
    device, local_rank, forward_type, epoch_label,
):
    logger = logging.getLogger("OGReID.Training")
    logger.info(
        f"[Rank {local_rank}] Start Evaluation - after training (Epoch {epoch_label})"
    )

    model.eval()

    with torch.no_grad():
        for dataset_id, (name, val_loader) in enumerate(val_loaders.items()):
            evaluator = R1_mAP_eval(
                num_queries[dataset_id],
                max_rank=50,
                feat_norm=True,
            )
            evaluator.reset()

            logger.info(
                f"[Rank {local_rank}] Evaluating [{name}] "
                f"({len(val_loader)} batches, "
                f"num_query={num_queries[dataset_id]})"
            )

            for n_iter, batch in enumerate(val_loader):
                img, pid, camid, camids, target_view, _ = batch
                img = img.to(device, non_blocking=True)

                spe_label = torch.zeros(
                    img.size(0),
                    dtype=torch.long,
                    device=img.device,
                )

                output = model(
                    forward_type=forward_type,
                    x=img,
                    spe_label=spe_label,
                )

                if isinstance(output, (tuple, list)):
                    if len(output) < 2:
                        raise RuntimeError(
                            "Model evaluation output must contain "
                            "at least (feat, feat_bn), but got "
                            f"{len(output)} outputs."
                        )
                    feat = output[0]
                else:
                    feat = output

                evaluator.update((feat, pid, camid))
                torch.cuda.synchronize()

            cmc, mAP, mINP, *_ = evaluator.compute()
            is_main_process = (not cfg.MODEL.DIST_TRAIN) or (local_rank == 0)

            if is_main_process:
                logger.info(f"Validation Results - after training - {name}")
                logger.info("mAP: {:.1%}".format(mAP))
                logger.info("mINP: {:.1%}".format(mINP))
                for r in [1, 5, 10]:
                    if r <= len(cmc):
                        logger.info(
                            "CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1])
                        )

            del evaluator

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if (
        cfg.MODEL.DIST_TRAIN
        and dist.is_available()
        and dist.is_initialized()
    ):
        dist.barrier()

    if local_rank == 0:
        logger.info(f"Evaluation Finished - Epoch {epoch_label}")
        logger.info("=" * 80)

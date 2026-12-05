
import logging
logger = logging.getLogger(__name__)

from functools import partial
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, BatchSampler
import torch.distributed as dist

from .bases import CombineImageDataset, ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler
from .sampler_ddp import (




    RandomIdentitySampler_DDP,
    RandomIdentitySamplerMetaBatch_DDP,
    RandomIdentitySamplerMetaEpoch_DDP,
)
from .combine import CombineDataset


__factory = {
    "combine": CombineDataset,
}



import torch

def _split_batch_fields(batch):
    """
    支持样本为 7/8/9 元组：
      7: (img, pid, camid, vid, speid, name, mark)
      8: (img, pid, camid, vid, speid, name, mark, pid_local)
      9: (img, pid, camid, vid, speid, name, mark, pid_local, img_name)  # 文件名将被忽略
    返回统一的 8 个字段（最后一个是 spe_local_pid）；文件名被丢弃。
    """
    first = batch[0]
    L = len(first)
    assert L in (7, 8, 9), f"Unexpected sample length {L}, expected 7/8/9."

    if L == 7:
        imgs, pids, camids, viewids, speids, names, marks = zip(*batch)
        spe_local_pids = pids
    elif L == 8:
        imgs, pids, camids, viewids, speids, names, marks, spe_local_pids = zip(*batch)
    else:  # L == 9
        imgs, pids, camids, viewids, speids, names, marks, spe_local_pids, _img_names = zip(*batch)

    return imgs, pids, camids, viewids, speids, names, marks, spe_local_pids


def train_collate_fn(batch):
    imgs, pids, camids, viewids, speids, names, marks, spe_local_pids = _split_batch_fields(batch)

    imgs = torch.stack(imgs, dim=0)
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    speids = torch.tensor(speids, dtype=torch.int64)
    marks = torch.tensor(marks, dtype=torch.int64)
    spe_local_pids = torch.tensor(spe_local_pids, dtype=torch.int64)

    return imgs, pids, camids, viewids, speids, names, marks, spe_local_pids


def meta_learn_batch_collate_fn(batch):
    imgs, pids, camids, viewids, speids, names, marks, spe_local_pids = _split_batch_fields(batch)

    imgs = torch.stack(imgs, dim=0)
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    speids = torch.tensor(speids, dtype=torch.int64)
    marks = torch.tensor(marks, dtype=torch.int64)
    spe_local_pids = torch.tensor(spe_local_pids, dtype=torch.int64)

    imgs_train, imgs_test = torch.chunk(imgs, chunks=2, dim=0)
    pids_train, pids_test = torch.chunk(pids, chunks=2, dim=0)
    camids_train, camids_test = torch.chunk(camids, chunks=2, dim=0)
    viewids_train, viewids_test = torch.chunk(viewids, chunks=2, dim=0)
    speids_train, speids_test = torch.chunk(speids, chunks=2, dim=0)
    marks_train, marks_test = torch.chunk(marks, chunks=2, dim=0)
    spe_local_train, spe_local_test = torch.chunk(spe_local_pids, chunks=2, dim=0)

    names_train = names[: len(names)//2]
    names_test  = names[len(names)//2 :]

    meta_train = (
        imgs_train,
        pids_train,
        camids_train,
        viewids_train,
        speids_train,
        names_train,
        marks_train,
        spe_local_train,
    )
    meta_test = (
        imgs_test,
        pids_test,
        camids_test,
        viewids_test,
        speids_test,
        names_test,
        marks_test,
        spe_local_test,
    )
    return meta_train, meta_test


def meta_learn_epoch_collate_fn(batch, num_task):
    imgs, pids, camids, viewids, speids, names, marks, spe_local_pids = _split_batch_fields(batch)

    batch_size = len(names)
    imgs = torch.stack(imgs, dim=0)
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    speids = torch.tensor(speids, dtype=torch.int64)
    marks = torch.tensor(marks, dtype=torch.int64)
    spe_local_pids = torch.tensor(spe_local_pids, dtype=torch.int64)

    mini_batch_size = batch_size // num_task // 2
    task_meta_batch = [[[] for _ in range(2)] for _ in range(num_task)]

    for task in range(num_task):
        for i in range(2):  # 0: train, 1: test
            st = (task * 2 + i) * mini_batch_size
            ed = (task * 2 + i + 1) * mini_batch_size
            task_meta_batch[task][i] += [
                imgs[st:ed],
                pids[st:ed],
                camids[st:ed],
                viewids[st:ed],
                speids[st:ed],
                names[st:ed],
                marks[st:ed],
                spe_local_pids[st:ed],
            ]

    return task_meta_batch


def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths


def make_dataloader(cfg):
    train_transforms = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(
                probability=cfg.INPUT.RE_PROB, mode="pixel", max_count=1, device="cpu"
            ),
        ]
    )

    val_transforms = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )

    num_workers = cfg.DATALOADER.NUM_WORKERS

    assert cfg.DATASETS.NAMES == "combine"
    train_dataset = __factory[cfg.DATASETS.NAMES](
        names=cfg.DATASETS.TRAIN_COMBINE_NAMES,
        roots=cfg.DATASETS.TRAIN_ROOTS,
        combine_pid=cfg.DATASETS.COMBINE_PID,
        wildfile_names=cfg.DATASETS.WILDLIFE71.WILDLIFE_NAMES,
    )

    train_set = CombineImageDataset(train_dataset.train, train_transforms)
    train_set_normal = CombineImageDataset(train_dataset.train, val_transforms)

    num_queries = train_dataset.num_queries
    num_images = train_dataset.num_marks
    _, _, cam_num, view_num, species_num = train_dataset.get_dataset_info(
        train_dataset.train
    )
    num_classes = train_dataset.num_classes
    speid2num_classes = train_dataset.speid2num_classes
    species_num = train_dataset.species_num  
    speid2globalids= train_dataset.speid2globalids

    if "triplet" in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            if cfg.CHANGE.METHODS.META_LEARNING_SAMPLER:
                if cfg.CHANGE.METHODS.META_LEARNING_SAMPLER_TYPE == "batch":
                    logger.debug("META_LEARNING DIST_TRAIN START")
                    mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
                    data_sampler = RandomIdentitySamplerMetaBatch_DDP(
                        train_dataset.train,
                        cfg.SOLVER.IMS_PER_BATCH * 2,
                        cfg.DATALOADER.NUM_INSTANCE,
                    )
                    batch_sampler = BatchSampler(data_sampler, mini_batch_size * 2, True)
                    train_loader = DataLoader(
                        train_set,
                        num_workers=num_workers,
                        batch_sampler=batch_sampler,
                        collate_fn=meta_learn_batch_collate_fn,
                        pin_memory=True,
                        timeout=60,
                    )
                elif cfg.CHANGE.METHODS.META_LEARNING_SAMPLER_TYPE == "epoch":
                    logger.debug("META_LEARNING DIST_TRAIN START")
                    mini_batch_size = (
                        cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
                    )  # 16
                    data_sampler = RandomIdentitySamplerMetaEpoch_DDP(
                        train_dataset.train,
                        cfg.SOLVER.IMS_PER_BATCH
                        * 2
                        * cfg.CHANGE.METHODS.META_LEARNING_NUM_TASK,  # 16(batch size per gpu) * 4(world size) * 2(train and test) * 4(num task)
                        cfg.DATALOADER.NUM_INSTANCE,
                        species_num,
                        cfg.CHANGE.METHODS.META_LEARNING_NUM_TEST,
                        cfg.CHANGE.METHODS.META_LEARNING_NUM_TASK,
                        cfg.CHANGE.METHODS.META_LEARNING_REPEAT_TEST,
                    )
                    batch_sampler = BatchSampler(
                        data_sampler,
                        mini_batch_size
                        * 2
                        * cfg.CHANGE.METHODS.META_LEARNING_NUM_TASK,  # 16 * 2 * 4
                        True,
                    )
                    train_loader = DataLoader(
                        train_set,
                        num_workers=num_workers,
                        batch_sampler=batch_sampler,
                        collate_fn=partial(
                            meta_learn_epoch_collate_fn,
                            num_task=cfg.CHANGE.METHODS.META_LEARNING_NUM_TASK,
                        ),
                        pin_memory=True,
                    )
                else:
                    raise ValueError(
                        f"[Make DataLoader] Not Supported Sampler type [{cfg.CHANGE.METHODS.META_LEARNING_SAMPLER_TYPE}]!"
                    )
            else:
                logger.debug("DIST_TRAIN START")
                mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
                data_sampler = RandomIdentitySampler_DDP(
                    train_dataset.train,
                    cfg.SOLVER.IMS_PER_BATCH,
                    cfg.DATALOADER.NUM_INSTANCE,
                )
                batch_sampler = BatchSampler(data_sampler, mini_batch_size, True)
                train_loader = DataLoader(
                    train_set,
                    num_workers=num_workers,
                    batch_sampler=batch_sampler,
                    collate_fn=train_collate_fn,
                    pin_memory=True,
                )
        else:
            train_loader = DataLoader(
                train_set,
                batch_size=cfg.SOLVER.IMS_PER_BATCH,
                sampler=RandomIdentitySampler(
                    train_dataset.train,
                    cfg.SOLVER.IMS_PER_BATCH,
                    cfg.DATALOADER.NUM_INSTANCE,
                ),
                num_workers=num_workers,
                collate_fn=train_collate_fn,
            )
    elif cfg.DATALOADER.SAMPLER == "softmax":
        logger.info("using softmax sampler")
        train_loader = DataLoader(
            train_set,
            batch_size=cfg.SOLVER.IMS_PER_BATCH,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=train_collate_fn,
        )
    else:
        print(
            "unsupported sampler! expected softmax or triplet but got {}".format(
                cfg.SAMPLER
            )
        )

    test_dataset = __factory[cfg.DATASETS.NAMES](
        names=cfg.DATASETS.TEST_COMBINE_NAMES,
        roots=cfg.DATASETS.TEST_ROOTS,
        combine_pid=cfg.DATASETS.COMBINE_PID,
    )

    val_loaders = {}
    test_num_queries = []

    for name in cfg.DATASETS.TEST_COMBINE_NAMES:
        q_list = test_dataset.query_dict[name]
        g_list = test_dataset.gallery_dict.get(name, [])
        if len(g_list) == 0:
            g_list = q_list

        val_set = ImageDataset(q_list + g_list, val_transforms)
        val_loaders[name] = DataLoader(
            val_set,
            batch_size=cfg.TEST.IMS_PER_BATCH,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=val_collate_fn,
        )
        test_num_queries.append(len(q_list))

    train_loader_normal = DataLoader(
        train_set_normal,
        batch_size=cfg.SOLVER.IMS_PER_BATCH,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=train_collate_fn,
    )

    def _inspect_train_combo(train_list, names, roots, K):
        from collections import defaultdict
        import torch.distributed as dist

        logger.debug("\n[SANITY] CombineDataset domains (names ↔ roots)")
        for i, (n, r) in enumerate(zip(names, roots)):
            logger.debug(f"  dom={i:2d}  name={n}  root={r}")

        dom_pid = defaultdict(set)
        dom_pid_counts = defaultdict(int)
        wrong_dom_name = 0
        wrong_tuple_len = 0

        for rec in train_list:
            if len(rec) < 6:
                wrong_tuple_len += 1
                continue
            path, pid, cam, view, dom, name = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]
            try:
                dom = int(dom)
                pid = int(pid)
            except Exception:
                pass

            dom_pid[dom].add(pid)
            dom_pid_counts[(dom, pid)] += 1

            try:
                if isinstance(name, str) and 0 <= dom < len(names) and names[dom] != name:
                    wrong_dom_name += 1
            except Exception:
                pass

        logger.debug(f"[SANITY] total samples: {len(train_list)}  wrong_tuple_len: {wrong_tuple_len}  wrong_dom_name_pairs: {wrong_dom_name}")

        present_doms = sorted(set([rec[4] for rec in train_list if len(rec) >= 5]))
        for dom in present_doms:
            pids = dom_pid[dom]
            cnt_geK = sum(dom_pid_counts[(dom, pid)] >= K for pid in pids)
            name_show = names[dom] if 0 <= dom < len(names) else "UNKNOWN"
            logger.debug(f"  dom={dom:2d} name≈{name_show} | #pid={len(pids)} | #pid(>=K={K})={cnt_geK}")

        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        mini = cfg.SOLVER.IMS_PER_BATCH // max(1, world)
        need_test = max(1, (mini // cfg.DATALOADER.NUM_INSTANCE) // 2)
        warn = [dom for dom in dom_pid if sum(dom_pid_counts[(dom, pid)] >= K for pid in dom_pid[dom]) < need_test]
        if warn:
            logger.debug(f"[SANITY][WARN] 这些 dom 在一个 mini-batch 的‘test half’里可能不够：{warn} (need_test≈{need_test})")


    K = int(cfg.DATALOADER.NUM_INSTANCE)
    _inspect_train_combo(train_dataset.train, cfg.DATASETS.TRAIN_COMBINE_NAMES, cfg.DATASETS.TRAIN_ROOTS, K)

    return (
        train_loader,
        train_loader_normal,
        val_loaders,
        test_num_queries, #num_queries,
        num_classes,
        cam_num,
        view_num,
        species_num,
        num_images,
        speid2num_classes,
        speid2globalids
    )
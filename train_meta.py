import os
import sys
import random
import argparse
import os.path as osp
from contextlib import contextmanager

import torch
import numpy as np
import torch.nn as nn
import torch.distributed as dist

from config import cfg
from model import make_model
from model.modules.layer_norm import (
    RoILayerNorm,
    SplitLayerNorm,
    replace_submodules_roi,
    replace_submodules_split,
)
from processor import do_train_meta

from datasets import make_dataloader
from solver import (
    make_optimizer_meta,
    create_scheduler,
)
from utils.logger import setup_logger


@contextmanager
def rank_print():
    """
    Only allows the process with rank 0 to print.
    All other processes have their stdout suppressed.
    """
    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0  # Assume non-distributed, enable print

    if rank != 0:
        # Suppress stdout
        with open(os.devnull, "w") as devnull:
            old_stdout = sys.stdout
            sys.stdout = devnull
            try:
                yield
            finally:
                sys.stdout = old_stdout
    else:
        # Allow normal printing
        yield


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OGReID Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )

    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
    else:
        local_rank = 0

    device = f"cuda:{local_rank}"

    if cfg.RESUME is not None and os.path.exists(cfg.RESUME):
        # cfg change
        resume_path = cfg.RESUME
        seed = cfg.SOLVER.SEED

        ckpt_state = torch.load(cfg.RESUME, map_location=device)
        cfg = ckpt_state["cfg"]
        cfg.defrost()

        # reassign the value
        cfg.RESUME = resume_path
        assert (
            cfg.SOLVER.SEED == seed
        ), "the seed used now have a different seed with resumed state!"

    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("OGReID.Training", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, "r") as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        torch.distributed.init_process_group(backend="nccl", init_method="env://")

    with rank_print():  # type: ignore
        (
            train_loader,
            train_loader_normal,
            val_loaders,
            num_queries,
            num_classes,
            camera_num,
            view_num,
            species_num,
            num_images,
            speid2num_classes,
            _
        ) = make_dataloader(cfg)

        model = make_model(
            cfg,
            num_class=num_classes,
            species_num=species_num,
            sub_class=speid2num_classes,
        )
        if cfg.CHANGE.METHODS.ROI_LAYERNORM:
            replace_submodules_roi(
                model,
                nn.LayerNorm,
                RoILayerNorm,
                num_features=model.in_planes,
                eps=1e-5,
                affine=cfg.CHANGE.METHODS.ROI_LAYERNORM_AFFINE,
                kernel_size=cfg.CHANGE.METHODS.ROI_LAYERNORM_KERNEL,
                stride=cfg.CHANGE.METHODS.ROI_LAYERNORM_STRIDE,
                padding=cfg.CHANGE.METHODS.ROI_LAYERNORM_PADDING,
                cls_type=cfg.CHANGE.METHODS.ROI_LAYERNORM_CLS_TYPE,
                kernel_grad=cfg.CHANGE.METHODS.ROI_LAYERNORM_KERNEL_GRAD,
                shape=[
                    size // stride
                    for size, stride in zip(cfg.INPUT.SIZE_TRAIN, cfg.MODEL.STRIDE_SIZE)
                ],
                device=device,
            )
        elif cfg.CHANGE.METHODS.SPLIT_LAYERNORM:
            replace_submodules_split(
                model,
                nn.LayerNorm,
                SplitLayerNorm,
                num_features=model.in_planes,
                eps=1e-5,
                affine=cfg.CHANGE.METHODS.SPLIT_LAYERNORM_AFFINE,
                groups=cfg.CHANGE.METHODS.SPLIT_LAYERNORM_GROUPS,
                device=device,
            )

    resume_flag = False
    # ===== Meta Learning =====
    if cfg.CHANGE.METHODS.META_LEARNING:
        optimizer, optimizer_train = make_optimizer_meta(cfg, model)

        scheduler = create_scheduler(cfg, optimizer)
        scheduler_train = create_scheduler(cfg, optimizer_train)

        if (
            cfg.RESUME is not None
            and os.path.exists(cfg.RESUME)
            and not osp.exists(
                osp.join(
                    cfg.OUTPUT_DIR,
                    f"transformer_meta_{cfg.CHANGE.METHODS.META_LEARNING_MAX_EPOCHS}.pth",
                )
            )
            and not resume_flag
        ):
            model.load_state_dict(ckpt_state["model"])

            optimizer.load_state_dict(ckpt_state["optimizer"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(local_rank)

            optimizer_train.load_state_dict(ckpt_state["optimizer_train"])
            for state in optimizer_train.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(local_rank)

            scheduler.load_state_dict(ckpt_state["scheduler"])
            scheduler_train.load_state_dict(ckpt_state["scheduler_train"])

            epoch = ckpt_state["epoch"]

            resume_flag = True

            del ckpt_state
            torch.cuda.empty_cache()
        else:
            epoch = 0

        # Meta Learning
        do_train_meta(
            cfg,
            epoch + 1,
            model,
            train_loader,
            train_loader_normal,
            val_loaders,
            optimizer,
            scheduler,
            species_num,
            num_classes,
            num_images,
            num_queries,
            local_rank,
            "meta",
            speid2num_classes,
            optimizer_train=optimizer_train,
            scheduler_train=scheduler_train,
        )

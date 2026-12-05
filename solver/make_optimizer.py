
import logging
logger = logging.getLogger(__name__)

import torch


def make_optimizer(cfg, model):
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2
                logger.info('Using two times learning rate for fc ')

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)

    return optimizer


def make_optimizer_meta(cfg, model):
    params, params_train = [], []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.CHANGE.METHODS.META_LEARNING_LR
        lr_train = cfg.CHANGE.METHODS.META_LEARNING_TRAIN_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        if "bias" in key:
            lr = cfg.CHANGE.METHODS.META_LEARNING_LR * cfg.SOLVER.BIAS_LR_FACTOR
            lr_train = cfg.CHANGE.METHODS.META_LEARNING_TRAIN_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.CHANGE.METHODS.META_LEARNING_LR * 2
                lr_train = cfg.CHANGE.METHODS.META_LEARNING_TRAIN_LR * 2
                logger.info('Using two times learning rate for fc ')

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
        params_train += [{"params": [value], "lr": lr_train, "weight_decay": weight_decay}]

    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
        optimizer_train = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_train, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.CHANGE.METHODS.META_LEARNING_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
        optimizer_train = torch.optim.AdamW(params_train, lr=cfg.CHANGE.METHODS.META_LEARNING_TRAIN_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
        optimizer_train = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_train)

    return optimizer, optimizer_train
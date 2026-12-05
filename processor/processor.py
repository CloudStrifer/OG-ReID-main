import logging

import torch
import torch.nn as nn
from tqdm import tqdm

from utils.metrics import R1_mAP_eval







def do_inference(cfg, model, val_loaders, num_queries):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    if device:
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            logger.info("Using {} GPUs for inference".format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    forward_type = 'species'
    model.eval()

    evaluator = R1_mAP_eval(
        50,
        max_rank=50,
        feat_norm=cfg.TEST.FEAT_NORM,
    )

    for dataset_id, (name, val_loader) in enumerate(val_loaders.items()):
        evaluator.num_query = num_queries[dataset_id]
        evaluator.reset()

        p_bar = tqdm(total=len(val_loader), desc="Evaluating on [{}]".format(name))
        for n_iter, (img, pid, camid, camids, target_view, _) in enumerate(val_loader):
            with torch.no_grad():
                img = img.to(device)
                camids = camids.to(device)
                target_view = target_view.to(device)
                feat, feat_bn = model(forward_type=forward_type, x=img, spe_label=torch.zeros(len(img), dtype=torch.long).to(img.device))

            evaluator.update((feat, pid, camid))
            p_bar.update(1)

        cmc, mAP, mINP, *_ = evaluator.compute()
        logger.info("Validation Results {}".format(name))
        logger.info("mAP: {:.1%}".format(mAP))
        logger.info("mINP: {:.1%}".format(mINP))
        for r in [1, 5, 10]:
            logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

    return cmc[0], cmc[4]





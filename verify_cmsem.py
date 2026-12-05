"""Exercise historical CMSEM relations on real RGB/NIR training observations.

This is a fixed-batch diagnostic, not an experiment sampler or a performance run.
Two successful steps on the same four decoded images guarantee that step two
has historical positives. Production category-balanced sampling is unchanged.
"""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
import random

import numpy as np
import torch

from datasets.unified import load_collection
from datasets.unified.clip_transforms import ClipImageTransform
from datasets.unified.torch_data import UnifiedImageDataset, collate_unified_batch
from model.clip_backbone import ClipVisionBackbone
from processor.baseline import train_one_epoch
from processor.cmsem import CMSEMLossCallback, make_memory, memory_summary
from train_baseline import (configure_cmsem, configure_idpel, make_optimizer,
                            make_reid_model, read_config, write_json)


class RecordingCallback(CMSEMLossCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = []

    def __call__(self, output, batch, epoch):
        result = super().__call__(output, batch, epoch)
        row = {key: float(result[key]) for key in ("mem_valid_anchors", "cue_memory_valid_anchors",
               "cue_batch_valid_anchors", "cue_valid_anchors")}
        row["memory_steps_before_loss"] = int(self.memory.update_steps)
        row["mem_loss"] = float(result["mem_loss"].detach())
        row["cue_loss"] = float(result["cue_loss"].detach())
        for loss_key, feature_key, count_key in (("mem_loss", "embedding", "mem_valid_anchors"),
                                               ("cue_loss", "reliability_logits", "cue_valid_anchors")):
            norm = 0.0
            if result[count_key]:
                gradient, = torch.autograd.grad(result[loss_key], output[feature_key], retain_graph=True)
                norm = float(gradient.detach().float().norm())
            row[f"{loss_key}_input_gradient_norm"] = norm
        self.reads.append(row)
        return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/object/clip_cmsem.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="logs/step4_real_relationships/verification.json")
    parser.add_argument("--data-root")
    parser.add_argument("--pretrained")
    args = parser.parse_args()
    config = read_config(args.config)
    if config["model"].get("freeze_backbone"):
        raise ValueError("This diagnostic requires an unfrozen backbone; use the default CMSEM configuration")
    overrides = Namespace(idpel_mode="idpel", cue_weight=None, cue_warmup_epochs=0,
                          cmsem=True, memory_weight=None, memory_warmup_epochs=0, memory_momentum=None)
    local = configure_idpel(config, overrides)
    structured = configure_cmsem(config, overrides)
    if args.pretrained:
        config["model"]["pretrained"] = args.pretrained
    torch.set_num_threads(config["train"]["cpu_threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = False
    collection = load_collection(config["manifests"], data_root=args.data_root or config.get("data_root"))
    by_identity = defaultdict(list)
    for record in collection.train_records:
        if record.dataset == "rgbnt201":
            by_identity[record.identity_key].append(record)
    chosen = []
    for _, records in sorted(by_identity.items()):
        rgb = next((r for r in records if r.modality == "RGB"), None)
        if rgb is None:
            continue
        nir = next((r for r in records if r.modality == "NIR" and
            r.sample_id != rgb.sample_id and
            not (r.group_id and r.group_id == rgb.group_id) and
            not (r.source_image_id and r.source_image_id == rgb.source_image_id)), None)
        if nir is not None:
            chosen.extend((rgb, nir))
        if len(chosen) == 4:
            break
    if len(chosen) != 4:
        raise ValueError("This diagnostic requires two RGBNT201 train identities with distinct-capture RGB/NIR observations")
    dataset = UnifiedImageDataset(chosen, collection.dataset_roots,
        identity_to_label=collection.identity_to_label, category_to_label=collection.category_to_label,
        modality_to_label=collection.modality_to_label, domain_to_label=collection.domain_to_label,
        transform=ClipImageTransform(image_size=tuple(config["input"]["image_size"]), train=True,
                                     resize_mode=config["input"]["resize_mode"]))
    batch = collate_unified_batch([dataset[index] for index in range(4)])
    backbone, loading = ClipVisionBackbone.from_pretrained(config["model"]["pretrained"])
    model = make_reid_model(backbone, len(collection.identity_to_label), local).to(device)
    memory = make_memory(collection, backbone.embed_dim, structured, device)
    callback = RecordingCallback(memory,
        **{key: structured[key] for key in ("memory_weight", "memory_warmup_epochs", "hard_negatives",
            "cross_category_negatives", "memory_temperature")},
        **{key: local[key] for key in ("cue_weight", "cue_warmup_epochs", "matching_temperature",
            "target_temperature", "weight_temperature", "reliability_enabled")})
    optimizer = make_optimizer(model, config["train"])
    initial_patch = model.backbone.conv1.weight.detach().cpu().clone()
    print("Checking two steps on four real RGB/NIR train images; step two must read old prototypes", flush=True)
    stats = train_one_epoch(model, [batch, batch], optimizer, device, epoch=1, extra_loss_fn=callback,
        id_weight=config["train"]["id_weight"], triplet_weight=config["train"]["triplet_weight"],
        margin=config["train"]["triplet_margin"], grad_clip=config["train"]["grad_clip"])
    first, second = callback.reads
    assert first["memory_steps_before_loss"] == 0 and first["cue_memory_valid_anchors"] == 0
    assert first["cue_batch_valid_anchors"] == 4 and first["mem_valid_anchors"] == 0
    assert second["memory_steps_before_loss"] == 1 and second["cue_memory_valid_anchors"] == 4
    assert second["cue_batch_valid_anchors"] == 0 and second["mem_valid_anchors"] == 4
    assert second["mem_loss_input_gradient_norm"] > 0 and second["cue_loss_input_gradient_norm"] > 0
    assert int(memory.modality_valid.sum()) == 4 and int(memory.update_steps) == 2
    change = float((model.backbone.conv1.weight.detach().cpu() - initial_patch).abs().max())
    assert change > 0
    report = dict(diagnostic_only=True, sampler="same fixed train batch twice; no benchmark metrics",
        pretrained_sha256=loading["sha256"], visual_keys_loaded=loading["visual_keys_loaded"],
        train_samples=[dict(sample_id=r.sample_id, identity_key=r.identity_key, modality=r.modality,
                            group_id=r.group_id, split=r.split) for r in chosen],
        reads=callback.reads, training=stats, memory=memory_summary(memory), conv1_max_change=change,
        inference_uses_memory=False)
    write_json(args.output, report)
    print(f"PASS: historical Cue and multi-modal Mem both have nonzero gradients. Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()

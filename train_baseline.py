"""Train/evaluate unified global, IDPEL, CMSEM and FMEG ReID with local visual weights."""
from __future__ import annotations

import argparse
import copy
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import make_unified_dataloaders
from datasets.unified import load_collection
from datasets.unified.clip_transforms import ClipImageTransform
from datasets.unified.schema import excluded_match
from datasets.unified.torch_data import UnifiedImageDataset, collate_unified_batch
from model.clip_backbone import ClipVisionBackbone
from model.global_baseline import GlobalReIDBaseline
from processor.baseline import (_CHECKPOINT_VERSION, _unwrap_model, load_checkpoint,
                                save_checkpoint, train_one_epoch)
from processor.fmeg_training import train_fmeg_one_epoch
from utils.retrieval import evaluate_retrieval, extract_features


def distributed_settings(args):
    """Read torchrun rank metadata; one process owns one device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("Invalid torchrun WORLD_SIZE/RANK/LOCAL_RANK")
    requested = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu for a limited local check")
        index = local_rank if world_size > 1 else requested.index or 0
        if index >= torch.cuda.device_count():
            raise ValueError("LOCAL_RANK exceeds visible CUDA devices")
        torch.cuda.set_device(index)
        requested = torch.device("cuda", index)
    if world_size > 1:
        if args.eval_only:
            raise ValueError("Use evaluate.py in one process for fixed-checkpoint evaluation")
        backend = args.dist_backend if args.dist_backend != "auto" else "nccl" if requested.type == "cuda" else "gloo"
        if requested.type == "cuda" and backend != "nccl":
            raise ValueError("Multi-GPU training requires the NCCL backend")
        if requested.type == "cpu" and backend != "gloo":
            raise ValueError("CPU distributed checks require the Gloo backend")
        if args.dist_timeout < 1:
            raise ValueError("Distributed timeout must be positive")
        torch.distributed.init_process_group(backend=backend, init_method=args.dist_init_method,
            rank=rank, world_size=world_size, timeout=timedelta(seconds=args.dist_timeout))
    else:
        backend = None
    return dict(world_size=world_size, rank=rank, local_rank=local_rank, backend=backend), requested


def shard_training_loaders(loaders, config, rank, world_size):
    """Partition the configured global batch; preserve complete identity groups."""
    if world_size == 1 or loaders["train"] is None:
        return loaders
    from datasets.unified.distributed import DistributedIdentityBatchSampler
    from datasets.unified.torch_data import _seed_worker
    sampler = DistributedIdentityBatchSampler(loaders["sampler"], rank=rank, world_size=world_size)
    generator = torch.Generator().manual_seed(config["seed"] + rank)
    loaders["train"] = DataLoader(loaders["train"].dataset, batch_sampler=sampler,
        num_workers=config["train"]["num_workers"], collate_fn=collate_unified_batch,
        worker_init_fn=_seed_worker, generator=generator,
        pin_memory=torch.cuda.is_available(),
        **({"multiprocessing_context": "spawn"} if config["train"]["num_workers"] else {}))
    loaders["sampler"] = sampler
    return loaders


def prepare_output_directory(output, *, resume=None, eval_only=False):
    """One writer checks destinations before any rank creates run artifacts."""
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    error = [None]
    if rank == 0:
        try:
            output = Path(output)
            if output.exists() and not output.is_dir():
                raise FileExistsError(f"Output is not a directory: {output}")
            if not eval_only and output.is_dir() and any(output.iterdir()):
                existing = output / "checkpoint_last.pth"
                if resume is None or (existing.exists() and existing.resolve() != Path(resume).resolve()):
                    raise FileExistsError(f"Training output is not empty: {output}. Choose a new output or resume its checkpoint.")
            output.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            error[0] = str(exc)
    if distributed:
        torch.distributed.broadcast_object_list(error, src=0)
    if error[0]:
        raise FileExistsError(error[0])


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("Unsupported baseline configuration version")
    for key in ("manifests", "output", "data_root"):
        if config.get(key):
            config[key] = str((path.parent / config[key]).resolve())
    config["model"]["pretrained"] = str((path.parent / config["model"]["pretrained"]).resolve())
    return config


def save_evaluation_snapshot(path, model, epoch, global_step, config, mappings, extra=None):
    """Write a model-only checkpoint that ``load_evaluation_model`` can read.

    A full training checkpoint also carries optimizer, scaler and CMSEM memory
    state (~1.2 GB). An epoch sweep only needs the weights and the recorded
    preprocessing, so this keeps intermediate epochs cheap to keep and compare.
    """
    payload = {
        "format_version": _CHECKPOINT_VERSION,
        "model": {name: value.detach().to(device="cpu").clone()
                  for name, value in _unwrap_model(model).state_dict().items()},
        "config": copy.deepcopy(config), "mappings": copy.deepcopy(mappings),
        "epoch": int(epoch), "global_step": int(global_step),
        "extra": copy.deepcopy(extra or {}),
    }
    torch.save(payload, path)


def checkpoint_metadata(path, *, include_memory=True):
    # Checkpoints are local artifacts created by this project and contain RNG state.
    state = torch.load(path, map_location="cpu", weights_only=False)
    metadata = {key: copy.deepcopy(state[key]) for key in ("config", "epoch", "global_step")}
    metadata["extra"] = {key: copy.deepcopy(value) for key, value in (state["extra"] or {}).items()
                         if include_memory or key != "cmsem_state"}
    return metadata


def final_evaluation_provenance(config, *, saved, output, resume, history, global_step, load_report):
    """Associate the current parameters with their actual file and training setup."""
    from utils.evaluation import describe_checkpoint, hash_file
    if history:
        checkpoint_path = Path(output) / "checkpoint_last.pth"
        provenance_config, completed_epoch = config, history[-1]["epoch"]
    else:
        if saved is None or resume is None:
            raise ValueError("Evaluation requires a saved checkpoint or a completed training update")
        checkpoint_path = Path(resume)
        provenance_config, completed_epoch = saved["config"], saved["epoch"]
    checkpoint_sha, checkpoint_size = hash_file(checkpoint_path)
    info = describe_checkpoint(provenance_config, path=checkpoint_path, sha256=checkpoint_sha,
        size_bytes=checkpoint_size, epoch=completed_epoch, global_step=global_step,
        pretrained_loading=load_report)
    return info, provenance_config


def mapping_state(collection):
    return {key: getattr(collection, key) for key in
            ("identity_to_label", "category_to_label", "modality_to_label", "domain_to_label")}


def make_optimizer(model, config):
    groups = []
    assigned = set()
    for name, parameters, lr in (
        ("backbone", model.backbone.parameters(), config["backbone_lr"]),
        ("classifier", model.classifier.parameters(), config["head_lr"]),
    ):
        parameters = [p for p in parameters if p.requires_grad]
        if parameters:
            groups.append({"params": parameters, "lr": float(lr), "group_name": name})
            assigned.update(id(p) for p in parameters)
    extra = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
    if extra:
        groups.append({"params": extra, "lr": float(config.get("part_lr", config["head_lr"])), "group_name": "extra"})
    if config["optimizer"].lower() == "adamw":
        return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    if config["optimizer"].lower() == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=config["weight_decay"])
    raise ValueError("optimizer must be adamw or sgd")


def configure_idpel(config, args, *, resuming=False):
    """Keep ablation modes and all Cue settings in the saved run configuration."""
    defaults = dict(enabled=False, num_heads=8, reliability_enabled=True,
                    weight_temperature=1.0, region_bias_strength=2.0, cue_weight=1.0,
                    cue_warmup_epochs=5, matching_temperature=0.1, target_temperature=0.1,
                    reliability_hidden_dim=None, epsilon=1e-8)
    options = {**defaults, **config.get("idpel", {})}
    original = options.copy()
    if args.idpel_mode is not None:
        options["enabled"] = args.idpel_mode != "global"
        options["reliability_enabled"] = args.idpel_mode != "parts"
    for key in ("cue_weight", "cue_warmup_epochs"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if resuming and options != original:
        raise ValueError("IDPEL/Cue settings cannot change on resume; start a new run for this ablation")
    if options["enabled"]:
        # Validate loss temperatures and warmup even when evaluating or warming up.
        from processor.idpel import IDPELLossCallback
        IDPELLossCallback(**{key: options[key] for key in (
            "cue_weight", "cue_warmup_epochs", "matching_temperature",
            "target_temperature", "weight_temperature", "reliability_enabled")})
    config["idpel"] = options
    return options


def make_reid_model(backbone, num_classes, options):
    if not options["enabled"]:
        return GlobalReIDBaseline(backbone, num_classes)
    from model.idpel import IDPELReID
    return IDPELReID(backbone, num_classes, **{key: options[key] for key in (
        "num_heads", "reliability_enabled", "weight_temperature", "region_bias_strength",
        "reliability_hidden_dim", "epsilon")})


def backbone_class(config):
    name = config["model"]["name"]
    if name == "clip_vit_b16":
        return ClipVisionBackbone
    if name == "imagenet_vit_b16":
        from model.imagenet_backbone import ImageNetVisionBackbone
        return ImageNetVisionBackbone
    raise ValueError(f"Unsupported unified backbone: {name}")


def make_image_transform(config, *, train=False):
    expected = "imagenet" if config["model"]["name"] == "imagenet_vit_b16" else "clip"
    normalization = config["input"].get("normalization", expected)
    if normalization != expected:
        raise ValueError(f"{config['model']['name']} requires its recorded {expected} normalization")
    training = config.get("train", {})
    return ClipImageTransform(image_size=tuple(config["input"]["image_size"]), train=train,
        resize_mode=config["input"]["resize_mode"], normalization=normalization,
        random_erasing_probability=training.get("random_erasing_probability", 0.0),
        photometric=training.get("photometric") if train else None)


def make_idpel_callback(options):
    if not options["enabled"]:
        return None
    from processor.idpel import IDPELLossCallback
    return IDPELLossCallback(**{key: options[key] for key in (
        "cue_weight", "cue_warmup_epochs", "matching_temperature",
        "target_temperature", "weight_temperature", "reliability_enabled")})


def configure_cmsem(config, args, *, resuming=False):
    defaults = dict(enabled=False, momentum=0.9, memory_weight=1.0,
                    memory_warmup_epochs=5, hard_negatives=4,
                    cross_category_negatives=2, memory_temperature=0.07)
    options = {**defaults, **config.get("cmsem", {})}
    original = options.copy()
    if args.cmsem is not None:
        options["enabled"] = args.cmsem
    for key in ("memory_weight", "memory_warmup_epochs"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.memory_momentum is not None:
        options["momentum"] = args.memory_momentum
    if resuming and options != original:
        raise ValueError("CMSEM settings cannot change on resume; start a new run for this ablation")
    if not isinstance(options["enabled"], bool):
        raise ValueError("cmsem.enabled must be a boolean")
    if options["enabled"]:
        if not config.get("idpel", {}).get("enabled"):
            raise ValueError("CMSEM requires the IDPEL local branch; use --no-cmsem for a global baseline")
        momentum = float(options["momentum"])
        if not math.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("memory momentum must be in [0, 1)")
        weight = float(options["memory_weight"])
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("memory_weight must be finite and nonnegative")
        temperature = float(options["memory_temperature"])
        if (not math.isfinite(temperature) or temperature <= 0 or temperature > torch.finfo(torch.float32).max
                or torch.tensor(temperature, dtype=torch.float32).item() == 0):
            raise ValueError("memory_temperature must be finite and positive in float32")
        for key in ("memory_warmup_epochs", "hard_negatives", "cross_category_negatives"):
            value = options[key]
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
    config["cmsem"] = options
    return options


def make_training_callback(idpel_options, cmsem_options, memory=None):
    if not cmsem_options["enabled"]:
        return make_idpel_callback(idpel_options)
    if memory is None:
        raise ValueError("Enabled CMSEM training needs its source-only memory")
    from processor.cmsem import CMSEMLossCallback
    return CMSEMLossCallback(memory,
        **{key: cmsem_options[key] for key in ("memory_weight", "memory_warmup_epochs",
            "hard_negatives", "cross_category_negatives", "memory_temperature")},
        **{key: idpel_options[key] for key in ("cue_weight", "cue_warmup_epochs",
            "matching_temperature", "target_temperature", "weight_temperature", "reliability_enabled")})


def configure_fmeg(config, args, *, resuming=False):
    defaults = dict(enabled=False, inner_loop=True, inner_lr=0.001, meta_weight=1.0,
                    heldout_cue_weight=1.0, warmup_epochs=5,
                    factors=["category", "modality", "domain"], adaptation_scope="local_score_fusion")
    options = {**defaults, **config.get("fmeg", {})}
    original = copy.deepcopy(options)
    if getattr(args, "rgbnt201_cross_camera", None) is not None:
        options["rgbnt201_cross_camera"] = args.rgbnt201_cross_camera
    if args.fmeg is not None:
        options["enabled"] = args.fmeg
    for key in ("inner_loop", "inner_lr", "meta_weight"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.fmeg_warmup_epochs is not None:
        options["warmup_epochs"] = args.fmeg_warmup_epochs
    if args.fmeg_factors is not None:
        options["factors"] = args.fmeg_factors
    if resuming and options != original:
        raise ValueError("FMEG settings cannot change on resume; start a new run for this ablation")
    if not isinstance(options["enabled"], bool) or not isinstance(options["inner_loop"], bool):
        raise ValueError("FMEG enabled/inner_loop must be boolean")
    if not isinstance(options.get("rgbnt201_cross_camera", False), bool):
        raise ValueError("rgbnt201_cross_camera must be boolean")
    weight = float(options.get("rgbnt201_multi_camera_weight", 1.0))
    if not math.isfinite(weight) or weight < 1:
        raise ValueError("rgbnt201_multi_camera_weight must be finite and >= 1")
    options["rgbnt201_multi_camera_weight"] = weight
    if options.get("rgbnt201_cross_camera") and not options["enabled"]:
        raise ValueError("RGBNT201 cross-camera episode sampling requires FMEG")
    if options["enabled"]:
        if not config.get("idpel", {}).get("enabled"):
            raise ValueError("FMEG requires the IDPEL local branch")
        if options["heldout_cue_weight"] > 0 and not config["idpel"]["reliability_enabled"]:
            raise ValueError("FMEG heldout Cue requires reliability; set heldout_cue_weight=0 for a parts-only ablation")
        if options["adaptation_scope"] != "local_score_fusion":
            raise ValueError("Only local/score/fusion temporary adaptation is supported")
        for key in ("inner_lr", "meta_weight", "heldout_cue_weight"):
            value = float(options[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"FMEG {key} must be finite and nonnegative")
        if options["inner_loop"] and options["inner_lr"] == 0:
            raise ValueError("Use --no-inner-loop for a no-adaptation ablation; inner_lr must be positive")
        warmup = options["warmup_epochs"]
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError("FMEG warmup_epochs must be a nonnegative integer")
        factors = options["factors"]
        if not isinstance(factors, list) or not factors or any(value not in ("category", "modality", "domain") for value in factors):
            raise ValueError("FMEG factors must be a nonempty category/modality/domain list")
        if len(set(factors)) != len(factors):
            raise ValueError("FMEG factor names must be unique")
    config["fmeg"] = options
    return options


def make_episode_loader(dataset, config, max_steps=None, *, rank=0, world_size=1):
    from datasets.unified.episodes import EpisodeLoader, FactorHeldOutEpisodeSampler
    prefer_camera = config["fmeg"].get("rgbnt201_cross_camera", False)
    multi_camera_weight = float(config["fmeg"].get("rgbnt201_multi_camera_weight", 1.0))
    sampler = FactorHeldOutEpisodeSampler(dataset.records,
        batch_size=config["train"]["batch_size"], num_instances=config["train"]["num_instances"],
        seed=config["seed"], batches_per_epoch=max_steps, factors=config["fmeg"]["factors"],
        rgbnt201_cross_camera=prefer_camera, rgbnt201_multi_camera_weight=multi_camera_weight)
    digest = hashlib.sha256()
    for record in dataset.records:
        digest.update((json.dumps([record.dataset, record.category, record.raw_pid, record.modality,
            record.path, record.sample_id, record.source_image_id, record.group_id, record.bbox],
            ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        if prefer_camera and record.dataset == "rgbnt201":
            digest.update(json.dumps(record.camera_id).encode("utf-8") + b"\n")
    if prefer_camera:
        digest.update(b"rgbnt201_cross_camera_v1\n")
        digest.update(json.dumps(multi_camera_weight).encode("utf-8") + b"\n")
    if prefer_camera:
        digest.update(b"rgbnt201_cross_camera_v1\n")
    digest.update(json.dumps(dict(seed=config["seed"], batch_size=config["train"]["batch_size"],
        num_instances=config["train"]["num_instances"], factors=config["fmeg"]["factors"],
        candidates=sampler.available_candidates), sort_keys=True).encode("utf-8"))
    if world_size > 1:
        from datasets.unified.distributed import DistributedEpisodeSampler
        sampler = DistributedEpisodeSampler(sampler, rank=rank, world_size=world_size)
    loader = EpisodeLoader(dataset, sampler, num_workers=0)
    return loader, digest.hexdigest()


def make_fmeg_objective(config):
    from processor.fmeg import FMEGObjective
    options, local = config["fmeg"], config["idpel"]
    return FMEGObjective(**{key: options[key] for key in
        ("inner_lr", "meta_weight", "heldout_cue_weight", "inner_loop")},
        triplet_margin=config["train"]["triplet_margin"],
        **{key: local[key] for key in ("matching_temperature", "target_temperature", "weight_temperature")})


def make_scheduler(optimizer, config):
    epochs = int(config["epochs"])
    warmup = min(int(config.get("warmup_epochs", 0)), max(0, epochs - 1))
    def factor(index):
        if index < warmup:
            return (index + 1) / warmup
        progress = min(1.0, (index - warmup) / max(1, epochs - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def inherit_run_limits(args, previous):
    """An ordinary resume of a short check stays short, with permanent provenance."""
    if args.full_run and (args.smoke or args.max_steps is not None):
        raise ValueError("--full-run cannot be combined with --smoke or --max-steps")
    if not args.full_run:
        args.smoke = args.smoke or bool(previous.get("smoke", False))
        if args.max_steps is None:
            args.max_steps = previous.get("max_steps_per_epoch")
    return bool(previous.get("limited_training", previous.get("smoke", False))
                or previous.get("max_steps_per_epoch"))


def bounded_test_loader(task, query_limit, gallery_limit, batch_size):
    """Build a labeled diagnostic subset; its metrics are never full-benchmark results."""
    dataset = task["loader"].dataset
    queries = task["records"][:task["num_query"]]
    gallery = task["records"][task["num_query"]:]
    if query_limit is None and gallery_limit is None:
        return task["loader"], task["num_query"], False
    if query_limit is None or query_limit < 1 or gallery_limit is None or gallery_limit < 1:
        raise ValueError("Both evaluation subset limits must be positive")
    # Prefer distinct query identities so that a tiny run exercises actual ranking.
    chosen, seen = [], set()
    for record in queries:
        if record.identity_key not in seen:
            chosen.append(record)
            seen.add(record.identity_key)
            if len(chosen) == query_limit:
                break
    if len(chosen) < query_limit:
        chosen_ids = {id(r) for r in chosen}
        chosen.extend(r for r in queries if id(r) not in chosen_ids)
        chosen = chosen[:query_limit]
    selected_gallery, sample_ids = [], set()
    for query in chosen:
        positive = next((g for g in gallery if g.identity_key == query.identity_key and
                         not excluded_match(query, g, task["protocol"])), None)
        if positive is None:
            raise ValueError("Diagnostic query has no legal positive")
        if positive.sample_id not in sample_ids:
            selected_gallery.append(positive)
            sample_ids.add(positive.sample_id)
    if len(selected_gallery) > gallery_limit:
        raise ValueError("gallery subset limit is too small to retain the required positives")
    for record in gallery:
        if len(selected_gallery) >= gallery_limit:
            break
        if record.sample_id not in sample_ids:
            selected_gallery.append(record)
            sample_ids.add(record.sample_id)
    # Labels select a valid diagnostic set, but must never reorder stable ties.
    selected_gallery = [record for record in gallery if record.sample_id in sample_ids]
    records = chosen + selected_gallery
    subset = UnifiedImageDataset(records, dataset.dataset_roots,
        identity_to_label=dataset.identity_to_label, category_to_label=dataset.category_to_label,
        modality_to_label=dataset.modality_to_label, domain_to_label=dataset.domain_to_label,
        transform=dataset.transform)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_unified_batch)
    return loader, len(chosen), True


def run_evaluation(model, loaders, device, config, *, tasks=None, query_limit=None,
                   gallery_limit=None, batch_size=64):
    available = {f"{dataset}/{name}": task for dataset, entries in loaders["tests"].items()
                 for name, task in entries.items()}
    selected = list(tasks or config["eval"].get("tasks") or available)
    unknown = set(selected) - available.keys()
    if unknown:
        raise ValueError(f"Unavailable evaluation tasks: {sorted(unknown)}")
    results = {}
    for name in selected:
        task = available[name]
        loader, num_query, limited = bounded_test_loader(task, query_limit, gallery_limit, batch_size)
        features, records = extract_features(model, loader, device)
        metrics = evaluate_retrieval(features[:num_query], features[num_query:],
            records[:num_query], records[num_query:], task["protocol"],
            max_rank=config["eval"]["max_rank"], chunk_size=config["eval"]["chunk_size"])
        metrics["diagnostic_subset"] = limited
        metrics["limited_training"] = config.get("runtime", {}).get("limited_training", False)
        results[name] = metrics
        print(f"EVAL {name} {'[diagnostic subset]' if limited else '[full task]'} "
              f"Rank1={100 * metrics['Rank1']:.2f}% mAP={100 * metrics['mAP']:.2f}%", flush=True)
    return results


def verify_checkpoint_roundtrip(path, model, loaders, device, mappings, memory=None):
    """Compare one real deterministic feature before/after disk restoration."""
    first_task = next((task for entries in loaders["tests"].values() for task in entries.values()), None)
    if first_task is None:
        return None
    sample = first_task["loader"].dataset[0]["images"].unsqueeze(0).to(device)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            result = model(sample)
            before = {key: result[key].detach().cpu() for key in
                      ("embedding", "parts", "reliability_weights") if key in result}
        memory_before = copy.deepcopy(memory.state_dict()) if memory is not None else None
        restored = load_checkpoint(path, model, expected_mappings=mappings, restore_rng=False)
        if memory is not None:
            memory.load_state_dict(restored["extra"]["cmsem_state"])
            for name, value in memory.state_dict().items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, memory_before[name], rtol=0, atol=0)
                elif value != memory_before[name]:
                    raise AssertionError(f"Memory checkpoint metadata changed: {name}")
        del restored
        with torch.no_grad():
            result = model(sample)
            after = {key: result[key].detach().cpu() for key in before}
        for key in before:
            torch.testing.assert_close(before[key], after[key], rtol=1e-5, atol=1e-6)
        return max(float((before[key] - after[key]).abs().max()) for key in before)
    finally:
        model.train(was_training)


SMOKE_TASKS = ("rgbnt201/RGB_to_RGB", "market1501/RGB_to_RGB", "gzgc/RGB_to_RGB")


def smoke_tasks(collection, limit=3):
    """Choose tiny tasks that exist in this manifest.

    The historical smoke list names market1501/gzgc, which a source-only manifest
    does not contain. Keep whichever of those three are available, then top the
    list up with the first same-modality task of other datasets, so ``--smoke``
    works with any data configuration without silently testing nothing.
    """
    available = {f"{bundle.name}/{task['name']}"
                 for bundle in collection.bundles if not bundle.pending
                 for task in bundle.protocol.get("tasks", [])}
    chosen = [name for name in SMOKE_TASKS if name in available]
    if len(chosen) >= limit:
        return chosen
    for bundle in collection.bundles:
        if bundle.pending or not bundle.protocol.get("tasks"):
            continue
        name = f"{bundle.name}/{bundle.protocol['tasks'][0]['name']}"
        if name not in chosen:
            chosen.append(name)
        if len(chosen) == limit:
            break
    return chosen or None


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/object/clip_global_baseline.json")
    for name in ("manifests", "data-root", "pretrained", "output", "resume"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dist-backend", choices=("auto", "nccl", "gloo"), default="auto")
    parser.add_argument("--dist-init-method", default="env://", help="torchrun rendezvous; file:// is useful for local CPU tests")
    parser.add_argument("--dist-timeout", type=int, default=1800)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    for name in ("epochs", "batch-size", "num-instances", "num-workers", "max-steps", "stop-after-epoch", "cpu-threads"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--freeze-backbone", action="store_true", default=None)
    parser.add_argument("--random-erasing-probability", type=float, default=None,
                        help="Training-image random erasing probability in [0, 1]; default 0")
    parser.add_argument("--smoke", action="store_true", help="One short epoch and three tiny retrieval tasks; no scientific scores")
    parser.add_argument("--full-run", action="store_true", help="Explicitly remove inherited smoke/step limits on resume; retain training provenance")
    parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=None,
                        help="Evaluate the fixed final checkpoint after training; --no-evaluate also disables smoke auto-evaluation")
    parser.add_argument("--eval-only", action="store_true", help="Requires --resume; never updates the model")
    parser.add_argument("--tasks", nargs="+", help="For example rgbnt201/RGB_to_RGB market1501/RGB_to_RGB")
    parser.add_argument("--eval-max-queries", type=int)
    parser.add_argument("--eval-max-gallery", type=int)
    parser.add_argument("--idpel-mode", choices=("global", "parts", "idpel"),
                        help="Ablation: global only, local fusion without reliability, full IDPEL")
    parser.add_argument("--cue-weight", type=float)
    parser.add_argument("--cue-warmup-epochs", type=int,
                        help="Delay Cue for this many epochs; 0 exercises it immediately in a local check")
    parser.add_argument("--cmsem", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--memory-weight", type=float)
    parser.add_argument("--memory-momentum", type=float)
    parser.add_argument("--memory-warmup-epochs", type=int,
                        help="Delay both memory collection and losses; 0 exercises them in a local check")
    parser.add_argument("--fmeg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rgbnt201-cross-camera", action="store_true", default=None,
                        help="Balance available cameras when drawing each RGBNT201 identity in FMEG episodes")
    parser.add_argument("--save-epoch-checkpoints", action="store_true",
                        help="Save a lightweight evaluation-only snapshot every N epochs")
    parser.add_argument("--save-epoch-every", type=int, default=1,
                        help="Epoch interval for --save-epoch-checkpoints (default 1)")
    parser.add_argument("--inner-loop", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--inner-lr", type=float)
    parser.add_argument("--meta-weight", type=float)
    parser.add_argument("--fmeg-warmup-epochs", type=int)
    parser.add_argument("--fmeg-factors", choices=("category", "modality", "domain"), nargs="+")
    return parser.parse_args(argv)


def _run(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    config = read_config(args.config)
    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume CHECKPOINT")
    saved = checkpoint_metadata(args.resume, include_memory=not args.eval_only) if args.resume else None
    if saved is not None:
        # Resume the recorded model/training setup; explicit CLI overrides below remain visible.
        config = copy.deepcopy(saved["config"])
    else:
        config.setdefault("experiment", {"id": Path(args.config).stem})
    idpel_options = configure_idpel(config, args, resuming=saved is not None)
    cmsem_options = configure_cmsem(config, args, resuming=saved is not None)
    fmeg_options = configure_fmeg(config, args, resuming=saved is not None)
    previously_limited = inherit_run_limits(args, config.get("runtime", {}))
    for key in ("manifests", "data_root", "output"):
        if getattr(args, key) is not None:
            config[key] = str(Path(getattr(args, key)).resolve())
    if args.pretrained:
        config["model"]["pretrained"] = str(Path(args.pretrained).resolve())
    for key in ("epochs", "batch_size", "num_instances", "num_workers", "cpu_threads"):
        if getattr(args, key) is not None:
            config["train"][key] = getattr(args, key)
    if args.random_erasing_probability is not None:
        config["train"]["random_erasing_probability"] = args.random_erasing_probability
    if args.freeze_backbone is not None:
        config["model"]["freeze_backbone"] = args.freeze_backbone
    if args.image_size is not None:
        config["input"]["image_size"] = args.image_size
    if args.deterministic is not None:
        if saved is not None and args.deterministic != bool(saved["config"]["train"].get("deterministic", False)):
            raise ValueError("Determinism settings cannot change on resume")
        config["train"]["deterministic"] = args.deterministic
    if args.smoke:
        for key, value in (("batch_size", (8 if fmeg_options["enabled"] else 4) * world_size), ("num_instances", 2), ("num_workers", 0)):
            if getattr(args, key) is None:
                config["train"][key] = value
        if args.max_steps is None:
            args.max_steps = 3 if fmeg_options["enabled"] else 2
        if args.eval_max_queries is None:
            args.eval_max_queries = 2
        if args.eval_max_gallery is None:
            args.eval_max_gallery = 8
        # Smoke tasks are resolved against the loaded manifests below, so a
        # source-only manifest without market1501/gzgc still has something to test.
        if args.evaluate is None:
            args.evaluate = True
        if not args.output:
            smoke_dir = ("logs/step5_smoke" if fmeg_options["enabled"] else
                         "logs/step4_smoke" if cmsem_options["enabled"] else
                         "logs/step3_smoke" if idpel_options["enabled"] else "logs/step2_smoke")
            config["output"] = str(Path(args.resume).resolve().parent if args.resume else Path(smoke_dir).resolve())
    train_config = config["train"]
    erasing_probability = float(train_config.get("random_erasing_probability", 0.0))
    if not math.isfinite(erasing_probability) or not 0 <= erasing_probability <= 1:
        raise ValueError("random_erasing_probability must be between zero and one")
    if args.save_epoch_every < 1:
        raise ValueError("--save-epoch-every must be positive")
    if train_config.get("photometric") is not None:
        # Reject a malformed augmentation block before any data is loaded.
        from datasets.unified.clip_transforms import photometric_options
        photometric_options(train_config["photometric"])
    for name in ("epochs", "batch_size", "num_instances", "cpu_threads"):
        if train_config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        raise ValueError("--stop-after-epoch must be positive")
    if (args.eval_max_queries is None) != (args.eval_max_gallery is None):
        raise ValueError("Set both --eval-max-queries and --eval-max-gallery for a diagnostic subset")
    if args.eval_max_queries is not None and min(args.eval_max_queries, args.eval_max_gallery) < 1:
        raise ValueError("Evaluation subset limits must be positive")
    if any(size < 16 or size % 16 for size in config["input"]["image_size"]):
        raise ValueError("CLIP input height/width must be positive multiples of 16")
    from check_environment import validate_batch_plan
    batch_plan = validate_batch_plan(config, world_size)
    if world_size > 1 and train_config["amp"]:
        raise ValueError("Synchronous functional FMEG multi-process training currently requires FP32 (train.amp=false)")
    torch.set_num_threads(train_config["cpu_threads"])
    deterministic = bool(train_config.get("deterministic", False))
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.set_float32_matmul_precision("highest")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    distributed, device = distributed_settings(args)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = bool(train_config.get("cpu_mkldnn", False))
    output = Path(config["output"])
    prepare_output_directory(output, resume=args.resume, eval_only=args.eval_only)
    if rank == 0:
        print(f"Loading manifests on {device}; processes={world_size}; global_batch={train_config['batch_size']}; output={output}", flush=True)
    collection = load_collection(config["manifests"], data_root=config.get("data_root"))
    if args.smoke and args.tasks is None:
        args.tasks = smoke_tasks(collection)
    mappings = mapping_state(collection)
    visual_type = backbone_class(config)
    if saved is None:
        backbone, load_report = visual_type.from_pretrained(config["model"]["pretrained"])
        config["model"]["architecture"] = backbone.config
        if rank == 0:
            write_json(output / "pretrained_loading.json", load_report)
            print(f"{config['model']['name']} loaded: {load_report['visual_keys_loaded']}/{load_report['visual_keys_expected']} visual keys, "
                  f"SHA256={load_report['sha256']}", flush=True)
    else:
        backbone = visual_type(**config["model"]["architecture"])
        load_report = saved["extra"].get("pretrained_loading", {})
    model = make_reid_model(backbone, len(collection.identity_to_label), idpel_options)
    if idpel_options["enabled"]:
        idpel_options.update(model.config)
    model.backbone.requires_grad_(not config["model"]["freeze_backbone"])
    model.to(device)
    if fmeg_options["enabled"]:
        adaptable = [name for name, p in model.named_parameters()
                     if p.requires_grad and not name.startswith(("backbone.", "classifier."))]
        if fmeg_options.get("adapted_parameter_names", adaptable) != adaptable:
            raise ValueError("FMEG temporary adaptation parameter selection changed from the checkpoint")
        fmeg_options["adapted_parameter_names"] = adaptable
    memory = None
    if cmsem_options["enabled"] and not args.eval_only:
        from processor.cmsem import make_memory
        memory = make_memory(collection, backbone.embed_dim, cmsem_options, device)
        if saved is not None:
            if "cmsem_state" not in saved["extra"]:
                raise ValueError("CMSEM checkpoint is missing its memory state; refusing an empty-memory resume")
            # Check all prototype metadata before changing model/optimizer state.
            memory.validate_state_dict(saved["extra"]["cmsem_state"])
    loaders = make_unified_dataloaders(collection, batch_size=train_config["batch_size"],
        num_instances=train_config["num_instances"], num_workers=train_config["num_workers"], seed=config["seed"],
        batches_per_epoch=args.max_steps, train_transform=make_image_transform(config, train=True),
        test_transform=make_image_transform(config, train=False), pin_memory=device.type == "cuda")
    loaders = shard_training_loaders(loaders, config, rank, world_size)
    episode_loader, episode_fingerprint = None, None
    if fmeg_options["enabled"] and not args.eval_only:
        if loaders["train"] is None:
            raise ValueError("FMEG requires source training records")
        episode_loader, episode_fingerprint = make_episode_loader(loaders["train"].dataset, config, args.max_steps,
            rank=rank, world_size=world_size)
        if saved is not None and saved["extra"].get("fmeg_episode_fingerprint") != episode_fingerprint:
            raise ValueError("FMEG episode training records/configuration differ from the saved fingerprint")
        if rank == 0:
            write_json(output / "episode_structure.json", {**episode_loader.batch_sampler.summary,
                "fingerprint": episode_fingerprint, "episode_workers": 0,
                "available_candidates": episode_loader.batch_sampler.available_candidates})
    optimizer = None if args.eval_only else make_optimizer(model, train_config)
    scheduler = None if args.eval_only else make_scheduler(optimizer, train_config)
    amp = bool(train_config["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, global_step = 1, 0
    if args.resume:
        previous_world = (saved["extra"].get("distributed_state") or {}).get("world_size", 1)
        trained = saved["epoch"] > 0 or saved["global_step"] > 0
        if not args.eval_only and trained and previous_world != world_size:
            raise ValueError("Training resume requires the original world_size; inference can use one process")
        state = load_checkpoint(args.resume, model, optimizer, scheduler,
            expected_mappings=mappings, scaler=None if args.eval_only else scaler,
            restore_rng=not args.eval_only and world_size == 1 and "distributed_state" not in saved["extra"])
        start_epoch, global_step = state["epoch"] + 1, state["global_step"]
        if not args.eval_only and "distributed_state" in state["extra"]:
            from utils.distributed_training import restore_rank_state
            restore_rank_state(state["extra"]["distributed_state"], world_size, rank,
                loader_generator=loaders["train"].generator)
        elif not args.eval_only and state["extra"].get("loader_rng_state") is not None:
            loaders["train"].generator.set_state(state["extra"]["loader_rng_state"])
        if memory is not None:
            memory.load_state_dict(state["extra"]["cmsem_state"])
        del state
        if rank == 0:
            print(f"Restored epoch={start_epoch - 1} global_step={global_step}", flush=True)
    if world_size > 1:
        from utils.distributed_training import synchronize_model
        synchronize_model(model)
        if saved is None or (saved["epoch"] == 0 and saved["global_step"] == 0 and "distributed_state" not in saved["extra"]):
            random.seed(config["seed"] + rank)
            np.random.seed(config["seed"] + rank)
            torch.manual_seed(config["seed"] + rank)
    if memory is not None:
        from processor.cmsem import memory_summary
        summary = memory_summary(memory)
        if rank == 0:
            write_json(output / "memory_structure.json", summary)
            print(f"CMSEM: {summary['identities']} identities, {summary['real_identity_modality_pairs']} real modality pairs; "
                  f"{summary['global_valid']} initialized, {summary['update_steps']} updates", flush=True)
    config["runtime"] = {"torch": torch.__version__, "device": str(device), "smoke": args.smoke,
                         "max_steps_per_epoch": args.max_steps,
                         "feature": "L2 normalized fused global-part" if idpel_options["enabled"] else "L2 normalized pre-projection CLS",
                         "limited_training": bool(previously_limited or args.smoke or args.max_steps),
                         "amp_enabled": amp,
                         "cmsem_inference_uses_memory": False,
                         "distributed": {**distributed, **batch_plan,
                            "strategy": "synchronous_outer_gradient_average" if world_size > 1 else "single_process",
                            "batch_mining_scope": "per_rank" if world_size > 1 else "global_batch"},
                         "cpu_mkldnn": torch.backends.mkldnn.enabled if device.type == "cpu" else None}
    from utils.run_metadata import collect_run_metadata
    metadata = collect_run_metadata(config, collection, pretrained_loading=load_report,
        device=device, distributed=config["runtime"]["distributed"])
    if saved is not None and not args.eval_only:
        recorded_manifest = saved["extra"].get("run_provenance", {}).get("manifest_sha256")
        if recorded_manifest and recorded_manifest != metadata["manifest"]["sha256"]:
            raise ValueError("Checkpoint manifest records/protocols differ; root relocation is allowed, data changes require a new run")
    run_provenance = {"source_sha256": metadata["source"]["sha256"],
        "manifest_sha256": metadata["manifest"]["sha256"], "config_sha256": metadata["config_sha256"],
        "environment": metadata["environment"], "determinism": metadata["determinism"]}
    if rank == 0:
        write_json(output / "run_config.json", config)
        write_json(output / ("evaluation_environment.json" if args.eval_only else f"run_metadata_epoch_{start_epoch:04d}.json"), metadata)
    history = []
    if not args.eval_only:
        if loaders["train"] is None:
            raise ValueError("No source training records available")
        end_epoch = train_config["epochs"]
        if args.stop_after_epoch is not None:
            end_epoch = min(end_epoch, args.stop_after_epoch)
        if args.smoke:
            end_epoch = min(end_epoch, start_epoch)
        # Keep this small tensor snapshot to verify that real visual weights change.
        initial_patch = model.backbone.conv1.weight.detach().cpu().clone()
        initial_head = model.classifier.weight.detach().cpu().clone()
        initial_extra = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                         if not name.startswith(("backbone.", "classifier."))}
        extra_loss_fn = make_training_callback(idpel_options, cmsem_options, memory)
        objective = make_fmeg_objective(config) if fmeg_options["enabled"] else None
        factor_maps = {"category": collection.category_to_label, "modality": collection.modality_to_label,
                       "domain": collection.domain_to_label}
        initial_memory_steps = int(memory.update_steps) if memory is not None else None
        for epoch in range(start_epoch, end_epoch + 1):
            epoch_function = train_fmeg_one_epoch if fmeg_options["enabled"] else train_one_epoch
            episode_arguments = dict(objective=objective, factor_maps=factor_maps,
                                     warmup_epochs=fmeg_options["warmup_epochs"]) if fmeg_options["enabled"] else {}
            stats = epoch_function(model, episode_loader if fmeg_options["enabled"] else loaders["train"], optimizer, device, epoch,
                scaler=scaler, amp=amp, max_steps=args.max_steps, grad_clip=train_config["grad_clip"],
                id_weight=train_config["id_weight"], triplet_weight=train_config["triplet_weight"],
                margin=train_config["triplet_margin"], global_step_start=global_step,
                extra_loss_fn=extra_loss_fn, **episode_arguments)
            global_step = stats["global_step"]
            scheduler.step()
            history.append(stats)
            from utils.distributed_training import gather_rank_state
            rank_states = gather_rank_state(loaders["train"].generator)
            checkpoint_extra = {"pretrained_loading": load_report,
                                "loader_rng_state": loaders["train"].generator.get_state(),
                                "distributed_state": rank_states,
                                "run_provenance": run_provenance}
            if memory is not None:
                checkpoint_extra["cmsem_state"] = memory.state_dict()
            if fmeg_options["enabled"]:
                checkpoint_extra["fmeg_episode_fingerprint"] = episode_fingerprint
            if rank == 0:
                save_checkpoint(output / "checkpoint_last.pth", model, optimizer, scheduler,
                    epoch, global_step, config, mappings, extra=checkpoint_extra, scaler=scaler)
                if args.save_epoch_checkpoints and (epoch % args.save_epoch_every == 0 or epoch == end_epoch):
                    save_evaluation_snapshot(output / f"checkpoint_epoch_{epoch:04d}.pth", model,
                        epoch, global_step, config, mappings,
                        extra={"pretrained_loading": load_report})
                with (output / "train_log.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(stats) + "\n")
                print(f"TRAIN epoch={epoch} steps={stats['steps']} loss={stats['loss']:.6f} "
                  f"ID={stats['id_loss']:.6f} Triplet={stats['triplet_loss']:.6f}" +
                  (f" Cue={stats['cue_loss']:.6f} valid={stats['cue_valid_anchors']} "
                   f"skipped={stats['cue_skipped_anchors']} active={stats['cue_active']:.0f}"
                   if idpel_options["enabled"] else "") +
                  (f" Mem={stats['mem_loss']:.6f} mem_valid={stats['mem_valid_anchors']} "
                   f"memory_cue={stats['cue_memory_valid_anchors']} batch_cue={stats['cue_batch_valid_anchors']}"
                   if cmsem_options["enabled"] else "") +
                  (f" Meta={stats['meta_loss']:.6f} adapt={stats['adaptation_max_change']:.6g} "
                   f"factors={stats['episodes_by_factor']}" if fmeg_options["enabled"] else ""), flush=True)
        # All collective work is complete. Release other ranks before rank 0's
        # diagnostics/evaluation, which may take much longer than a group timeout.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        if rank != 0:
            return
        training_report = {"history": history, "start_epoch": start_epoch, "completed_epoch": end_epoch,
            "global_step": global_step, "limited_run": bool(args.smoke or args.max_steps or args.stop_after_epoch),
            "limited_training": config["runtime"]["limited_training"],
            "conv1_max_change": float((model.backbone.conv1.weight.detach().cpu() - initial_patch).abs().max()),
            "classifier_max_change": float((model.classifier.weight.detach().cpu() - initial_head).abs().max())}
        if initial_extra:
            training_report["idpel_parameter_max_changes"] = {
                name: float((p.detach().cpu() - initial_extra[name]).abs().max())
                for name, p in model.named_parameters() if name in initial_extra}
        if memory is not None:
            from processor.cmsem import memory_summary
            training_report["memory"] = memory_summary(memory)
            training_report["memory_initial_update_steps"] = initial_memory_steps
        if fmeg_options["enabled"]:
            training_report["fmeg_episode_fingerprint"] = episode_fingerprint
        if args.smoke and history:
            training_report["checkpoint_reload_max_abs"] = verify_checkpoint_roundtrip(
                output / "checkpoint_last.pth", model, loaders, device, mappings, memory=memory)
            if memory is not None:
                training_report["memory_checkpoint_reload_exact"] = True
        write_json(output / "training_report.json", training_report)
    if rank == 0 and idpel_options["enabled"]:
        from processor.idpel_diagnostics import export_idpel_diagnostics
        export_idpel_diagnostics(model, loaders, device, output)
    if rank == 0 and (args.evaluate or args.eval_only):
        from utils.evaluation import evaluate_suite
        info, provenance_config = final_evaluation_provenance(config, saved=saved, output=output,
            resume=args.resume, history=history, global_step=global_step, load_report=load_report)
        evaluation = config.get("eval", {})
        report = evaluate_suite(model, collection, mappings, device,
            transform=make_image_transform(provenance_config, train=False), checkpoint_info=info,
            output_dir=output / "evaluation", batch_size=train_config["batch_size"],
            num_workers=train_config["num_workers"], query_limit=args.eval_max_queries,
            gallery_limit=args.eval_max_gallery, task_names=args.tasks or evaluation.get("tasks") or None,
            include_cross_modal=evaluation.get("include_cross_modal", True),
            max_rank=evaluation.get("max_rank", 50), chunk_size=evaluation.get("chunk_size", 128),
            protocol_overrides=evaluation.get("protocol_overrides", {}))
        # Preserve the earlier diagnostic artifact for existing analysis scripts.
        results = {f"{row['dataset']}/{row['task']}": {**row["metrics"],
            "diagnostic_subset": report["summary"]["diagnostic_subset"],
            "limited_training": info["limited_training"]} for row in report["rows"] if row.get("metrics")}
        write_json(output / ("smoke_retrieval.json" if args.eval_max_queries else "retrieval.json"), results)
    print(f"Done. Artifacts: {output}", flush=True)


def main(argv=None):
    args = arguments(argv)
    try:
        return _run(args)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

"""Read-only environment/data checks before local diagnostics or Ubuntu training."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from utils.run_metadata import environment_metadata, manifest_fingerprint


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_CONFIG = REPO_ROOT / "configs" / "data" / "unified.json"


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _version_at_least(value, minimum):
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", value or "")
    return bool(match and tuple(int(part or 0) for part in match.groups()) >= minimum)


def validate_batch_plan(config, world_size=1):
    """The config batch is global; every process must retain legal positives."""
    world_size = _positive_int(world_size, "world_size")
    train = config["train"]
    total = _positive_int(train["batch_size"], "batch_size")
    k = _positive_int(train["num_instances"], "num_instances")
    if k < 2:
        raise ValueError("num_instances must be at least 2")
    if total % world_size:
        raise ValueError("Global batch_size must be divisible by world_size")
    local = total // world_size
    fmeg = config.get("fmeg", {}).get("enabled", False)
    unit = 2 * k if fmeg else k
    minimum = 4 * k if fmeg else 2 * k
    if local < minimum or local % unit:
        raise ValueError(f"Local batch {local} must be >= {minimum} and divisible by {unit}; preserve at least two identities per {'FMEG side' if fmeg else 'batch'}")
    return {"global_batch_size": total, "local_batch_size": local, "world_size": world_size,
            "num_instances": k, "identities_per_local_batch": local // k,
            "identities_per_fmeg_side": local // (2 * k) if fmeg else None}


def _decode_examples(collection, transform):
    """Decode the first item for each dataset/split/modality, through real crops."""
    import torch
    from datasets.unified.torch_data import UnifiedImageDataset
    records = []
    seen = set()
    for bundle in collection.bundles:
        for record in bundle.records:
            key = (record.dataset, record.split, record.modality)
            if key not in seen:
                records.append(record)
                seen.add(key)
    dataset = UnifiedImageDataset(records, collection.dataset_roots, transform=transform)
    results = []
    for index, record in enumerate(records):
        tensor = dataset[index]["images"]
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Preprocessing produced nonfinite pixels for {record.sample_id}")
        results.append({"dataset": record.dataset, "split": record.split, "modality": record.modality,
                        "sample_id": record.sample_id, "bbox": record.bbox, "shape": list(tensor.shape)})
    return results


def _required_sources(data_config):
    data = json.loads(Path(data_config).read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("datasets"), list):
        raise ValueError("Data configuration requires version 1 and datasets")
    return {item["name"] for item in data["datasets"] if item.get("role") == "source"
            and item.get("reader") and item.get("enabled", True)}


def run_checks(config_path, *, data_root=None, manifests=None, pretrained=None, device="auto",
               world_size=1, decode_samples=False, hash_weights=False, data_config=None):
    report = {"format_version": 1, "ready": False, "fatal_errors": [], "pending": [], "warnings": [],
              "checks_start_training": False}
    fatal = report["fatal_errors"]
    if sys.version_info < (3, 10):
        fatal.append("Python >=3.10 is required")
    try:
        environment = environment_metadata()
        report["environment"] = environment
        for package, version in environment["packages"].items():
            if version is None:
                fatal.append(f"Required package is not installed: {package}")
        if not _version_at_least(environment["packages"].get("torch"), (2, 3, 0)):
            fatal.append("torch >=2.3 is required by the unified AMP and functional training APIs")
        if not _version_at_least(environment["packages"].get("Pillow"), (10, 0, 0)):
            fatal.append("Pillow >=10.0 is required by the recorded image preprocessing")
        _positive_int(world_size, "world_size")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        selected = "cuda" if device == "auto" and environment["cuda_available"] else ("cpu" if device == "auto" else device)
        report["selected_device"] = selected
        if selected == "cuda" and not environment["cuda_available"]:
            fatal.append("CUDA was requested but torch cannot access a CUDA device")
        if selected == "cuda" and environment["cuda_device_count"] < world_size:
            fatal.append(f"world_size={world_size} exceeds visible CUDA devices={environment['cuda_device_count']}")
        if world_size > 1:
            backend = "nccl" if selected == "cuda" else "gloo"
            report["distributed_backend"] = backend
            if not environment[f"{backend}_available"]:
                fatal.append(f"Requested distributed run requires an available {backend} backend")
        else:
            report["distributed_backend"] = None
        if selected == "cpu":
            report["warnings"].append("CPU checks validate functionality; they do not estimate Ubuntu GPU speed or memory needs")
    except Exception as error:
        fatal.append(f"Runtime check: {type(error).__name__}: {error}")

    config = None
    transform = None
    try:
        from utils.experiment_specs import load_experiment_config
        from train_baseline import backbone_class, make_image_transform
        config = load_experiment_config(config_path)
        for name, value in (("data_root", data_root), ("manifests", manifests)):
            if value is not None:
                config[name] = str(Path(value).resolve())
        if pretrained is not None:
            config["model"]["pretrained"] = str(Path(pretrained).resolve())
        backbone_class(config)
        transform = make_image_transform(config, train=False)
        report["configuration"] = config
        report["batch_plan"] = validate_batch_plan(config, world_size)
    except Exception as error:
        fatal.append(f"Configuration check: {type(error).__name__}: {error}")

    if config is not None:
        path = Path(config["model"]["pretrained"])
        report["pretrained"] = {"path": str(path), "exists": path.is_file(), "format_validation": "performed by the training loader, not deserialized in preflight"}
        if not path.is_file():
            fatal.append(f"Required local pretrained weights are missing: {path}")
        else:
            report["pretrained"]["size_bytes"] = path.stat().st_size
            if path.stat().st_size == 0:
                fatal.append(f"Pretrained checkpoint is empty: {path}")
            if hash_weights:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                report["pretrained"]["sha256"] = digest.hexdigest()
        try:
            from datasets.unified import load_collection
            from datasets.unified.manifest import audit_collection
            collection = load_collection(config["manifests"], data_root=config.get("data_root"), check_files=True)
            summary = audit_collection(collection, check_files=False)
            report["datasets"] = summary
            report["manifest"] = manifest_fingerprint(collection)
            report["pending"] = [{"dataset": b.name, "role": b.protocol.get("role"), "reasons": b.notes}
                                 for b in collection.bundles if b.pending]
            actual_sources = {b.name for b in collection.bundles if not b.pending and b.protocol.get("role") == "source"
                              and any(r.split == "train" for r in b.records)}
            required_sources = _required_sources(data_config or DEFAULT_DATA_CONFIG)
            report["required_source_datasets"] = sorted(required_sources)
            missing = sorted(required_sources - actual_sources)
            if missing:
                fatal.append(f"Required configured source datasets have no usable training observations: {', '.join(missing)}")
            if not collection.train_records or not collection.identity_to_label:
                fatal.append("No source training observations/identities are available")
            if any(b.protocol.get("role") != "source" and any(r.split == "train" for r in b.records)
                   for b in collection.bundles):
                fatal.append("Training observations must belong to an explicitly declared source dataset")
            if "batch_plan" in report and collection.train_records:
                batch = report["batch_plan"]["global_batch_size"]
                k = report["batch_plan"]["num_instances"]
                if config["fmeg"]["enabled"]:
                    from datasets.unified.episodes import FactorHeldOutEpisodeSampler
                    sampler = FactorHeldOutEpisodeSampler(collection.train_records, batch_size=batch,
                        num_instances=k, seed=config["seed"], factors=config["fmeg"]["factors"], batches_per_epoch=1)
                    report["factor_candidates"] = sampler.available_candidates
                    unavailable = sorted(set(config["fmeg"]["factors"]) - set(sampler.available_factors))
                    if unavailable:
                        fatal.append(f"Requested FMEG factors have no eligible episodes: {', '.join(unavailable)}")
                    if world_size > 1:
                        from datasets.unified.distributed import DistributedEpisodeSampler
                        sampler = DistributedEpisodeSampler(sampler, rank=0, world_size=world_size)
                    sampler.sample_episode(0)
                else:
                    from datasets.unified.torch_data import CategoryBalancedIdentitySampler
                    sampler = CategoryBalancedIdentitySampler(collection.train_records, batch_size=batch,
                        num_instances=k, seed=config["seed"], batches_per_epoch=1)
                    report["sampler_notes"] = sampler.sampling_notes
                    if world_size > 1:
                        from datasets.unified.distributed import DistributedIdentityBatchSampler
                        sampler = DistributedIdentityBatchSampler(sampler, rank=0, world_size=world_size)
                    next(iter(sampler))
            if decode_samples and transform is not None:
                report["decoded_samples"] = _decode_examples(collection, transform)
            else:
                report["decoded_samples"] = []
                report["warnings"].append("Image paths were checked, but decode/crop checks require --decode-samples")
        except Exception as error:
            fatal.append(f"Manifest/data check: {type(error).__name__}: {error}")
    report["ready"] = not fatal
    report["scope"] = "Environment and input readiness only; no model training, CUDA allocation stress test or distributed collective was executed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablations/full_fmeg.json")
    parser.add_argument("--data-root")
    parser.add_argument("--data-config", help="Dataset intent catalog; use a custom one for an intentional source subset")
    parser.add_argument("--manifests")
    parser.add_argument("--pretrained")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--decode-samples", action="store_true")
    parser.add_argument("--hash-weights", action="store_true")
    parser.add_argument("--output", default="logs/preflight/environment.json")
    args = parser.parse_args(argv)
    report = run_checks(args.config, data_root=args.data_root, data_config=args.data_config,
        manifests=args.manifests, pretrained=args.pretrained, device=args.device,
        world_size=args.world_size, decode_samples=args.decode_samples, hash_weights=args.hash_weights)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'READY' if report['ready'] else 'NOT READY'}: {output.resolve()}")
    if "batch_plan" in report:
        print("Batch: " + json.dumps(report["batch_plan"], ensure_ascii=False))
    for error in report["fatal_errors"]:
        print("ERROR: " + error)
    for pending in report["pending"]:
        print(f"PENDING: {pending['dataset']}: {'; '.join(pending['reasons'])}")
    for warning in report["warnings"]:
        print("NOTE: " + warning)
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

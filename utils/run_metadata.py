"""Record the inputs to a run without promising bitwise cross-device identity."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_DIRECTORIES = ("configs", "config", "datasets", "model", "loss", "processor", "solver", "utils", "tests", "scripts")
_SOURCE_SUFFIXES = {".py", ".json", ".yml", ".yaml", ".sh", ".toml", ".lock"}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def source_fingerprint(repo_root=None):
    """Hash relevant source/config files; ignore logs, data, weights and runtimes."""
    root = Path(repo_root or REPO_ROOT).resolve()
    candidates = {p for p in root.glob("*.py") if p.is_file()}
    candidates.update(p for p in root.glob("*.sh") if p.is_file())
    candidates.update(p for p in root.glob("requirements*.txt") if p.is_file())
    for directory in _SOURCE_DIRECTORIES:
        base = root / directory
        if base.is_dir():
            candidates.update(p for p in base.rglob("*") if p.is_file() and p.suffix in _SOURCE_SUFFIXES
                              and "__pycache__" not in p.parts)
    files = []
    digest = hashlib.sha256()
    for path in sorted(candidates, key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        item = {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        files.append(item)
        digest.update((canonical_json(item) + "\n").encode("utf-8"))
    return {"sha256": digest.hexdigest(), "file_count": len(files), "files": files}


def manifest_fingerprint(collection):
    """Hash ordered portable records, protocols and labels, excluding host roots.

    Notes can include an unavailable host path and are deliberately operational
    metadata. Record order stays significant because it affects sampled indices.
    """
    digest = hashlib.sha256()
    count = 0
    datasets = []
    for bundle in collection.bundles:
        header = {"dataset": bundle.name, "pending": bundle.pending, "protocol": bundle.protocol}
        digest.update((canonical_json(header) + "\n").encode("utf-8"))
        for record in bundle.records:
            digest.update((canonical_json(record.to_dict()) + "\n").encode("utf-8"))
            count += 1
        datasets.append({"name": bundle.name, "pending": bundle.pending, "records": len(bundle.records)})
    mappings = {key: getattr(collection, key) for key in
                ("identity_to_label", "category_to_label", "modality_to_label", "domain_to_label")}
    digest.update(canonical_json(mappings).encode("utf-8"))
    return {"sha256": digest.hexdigest(), "record_count": count, "datasets": datasets,
            "includes": "ordered portable records, protocols, pending flags and training mappings",
            "excludes": "absolute dataset roots, operational notes and image file bytes"}


def environment_metadata():
    """Read installed package and torch device information without downloading."""
    import torch
    packages = {}
    for package in ("torch", "numpy", "Pillow"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    available = torch.cuda.is_available()
    devices = []
    if available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({"index": index, "name": props.name,
                            "capability": list(torch.cuda.get_device_capability(index)),
                            "total_memory_bytes": props.total_memory})
    distributed = torch.distributed
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "platform": platform.platform(), "packages": packages,
            "torch_version": str(torch.__version__), "cuda_build": torch.version.cuda,
            "cuda_available": available, "cuda_device_count": len(devices), "cuda_devices": devices,
            "distributed_available": distributed.is_available(),
            "nccl_available": distributed.is_available() and distributed.is_nccl_available(),
            "gloo_available": distributed.is_available() and distributed.is_gloo_available()}


def collect_run_metadata(config, collection, *, pretrained_loading=None, repo_root=None,
                         device=None, distributed=None):
    """Capture source/manifest fingerprints and effective settings at run start.

    Use the already validated pretrained loading report to record its SHA rather
    than hashing or deserializing a second copy of a large checkpoint.
    """
    import torch
    effective_config = copy.deepcopy(config)
    payload = canonical_json(effective_config)
    report = copy.deepcopy(pretrained_loading) if pretrained_loading is not None else None
    pretrained_sha = None
    if isinstance(report, dict):
        pretrained_sha = report.get("sha256") or report.get("checkpoint_sha256")
    return {"format_version": 1, "environment": environment_metadata(), "device": str(device) if device is not None else None,
            "distributed": copy.deepcopy(distributed), "source": source_fingerprint(repo_root),
            "manifest": manifest_fingerprint(collection), "config": effective_config,
            "config_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "seed": config.get("seed"), "pretrained_sha256": pretrained_sha,
            "pretrained_loading": report,
            "determinism": {"algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
                            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                            "cpu_threads": torch.get_num_threads()},
            "reproducibility_limit": "Fingerprints identify inputs and settings; numerical identity across hardware, drivers or torch versions is not guaranteed."}

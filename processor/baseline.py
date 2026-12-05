"""Global ReID baseline training and resumable checkpoints.

Classification uses the model's logits. Batch-hard triplet learning uses exactly
its normalized retrieval ``embedding``. An optional callback adds source-only
training losses without changing the global baseline's default behavior.
"""

from __future__ import annotations

import copy
import math
import os
import random
import tempfile
import time
from collections.abc import Mapping
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils.distributed_training import distributed_active, synchronize_gradients, aggregate_epoch_stats


__all__ = [
    "compute_baseline_loss",
    "train_one_epoch",
    "save_checkpoint",
    "load_checkpoint",
]

_CHECKPOINT_VERSION = 1
_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _nonnegative_number(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"{name} contains NaN or infinity.")


def compute_baseline_loss(
    output: Mapping[str, Any],
    pids: torch.Tensor,
    id_weight: float = 1.0,
    triplet_weight: float = 1.0,
    margin: float = 0.3,
) -> dict[str, Any]:
    """Compute CE(logits) + batch-hard triplet(normalized embedding).

    ``valid_triplets`` counts valid anchors, one hardest-positive/hardest-negative
    triplet per anchor. Self is never a positive; an anchor without a different
    positive observation or a negative identity is excluded. If none is valid,
    the triplet term is a differentiable zero. Target-test labels such as -1 are
    rejected rather than silently contributing to the training objective.
    """
    id_weight = _nonnegative_number("id_weight", id_weight)
    triplet_weight = _nonnegative_number("triplet_weight", triplet_weight)
    margin = _nonnegative_number("margin", margin)
    if not isinstance(output, Mapping):
        raise TypeError("The model must return a mapping containing logits and embedding.")
    logits = output["logits"]
    embedding = output["embedding"]
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("output['logits'] must be a B-by-C tensor.")
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2:
        raise ValueError("output['embedding'] must be a B-by-D tensor.")
    if not isinstance(pids, torch.Tensor) or pids.ndim != 1 or pids.dtype not in _INTEGER_DTYPES:
        raise ValueError("pids must be a one-dimensional integer tensor.")
    batch_size, num_classes = logits.shape
    if batch_size < 1 or num_classes < 1 or embedding.shape[1] < 1:
        raise ValueError("Baseline losses require a nonempty batch, classifier and embedding.")
    if embedding.shape[0] != batch_size or pids.numel() != batch_size:
        raise ValueError("logits, embedding and pids have inconsistent batch sizes.")
    if logits.device != embedding.device or pids.device != logits.device:
        raise ValueError("logits, embedding and pids must be on the same device.")
    if not logits.is_floating_point() or not embedding.is_floating_point():
        raise TypeError("logits and embedding must have floating-point dtypes.")
    if int(pids.min()) < 0 or int(pids.max()) >= num_classes:
        raise ValueError(f"Training identity labels must be in [0, {num_classes}); received an invalid label.")
    _require_finite("logits", logits)
    _require_finite("embedding", embedding)
    pids = pids.to(dtype=torch.long)
    id_loss = F.cross_entropy(logits.float(), pids)

    # cdist/metric mining stay in at least float32 under CPU/CUDA autocast.
    metric_features = embedding if embedding.dtype == torch.float64 else embedding.float()
    distances = torch.cdist(metric_features, metric_features, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    _require_finite("embedding distances", distances)
    same_identity = pids[:, None].eq(pids[None, :])
    positive_mask = same_identity & ~torch.eye(batch_size, device=pids.device, dtype=torch.bool)
    negative_mask = ~same_identity
    valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    valid_triplets = int(valid.sum())
    if valid_triplets:
        hardest_positive = distances.masked_fill(~positive_mask, -torch.inf).max(dim=1).values[valid]
        hardest_negative = distances.masked_fill(~negative_mask, torch.inf).min(dim=1).values[valid]
        triplet_loss = F.relu(hardest_positive - hardest_negative + margin).mean()
    else:
        triplet_loss = metric_features.reshape(-1)[0] * 0.0
    loss = id_weight * id_loss + triplet_weight * triplet_loss
    _require_finite("identity loss", id_loss)
    _require_finite("triplet loss", triplet_loss)
    _require_finite("total loss", loss)
    return {"loss": loss, "id_loss": id_loss, "triplet_loss": triplet_loss, "valid_triplets": valid_triplets}


def _gradient_norm(parameters: list[nn.Parameter]) -> torch.Tensor:
    norms = []
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is not None:
            values = gradient.coalesce().values() if gradient.is_sparse else gradient
            norms.append(torch.linalg.vector_norm(values.detach().float()))
    if not norms:
        raise RuntimeError("No model gradients were produced by the baseline loss.")
    return torch.linalg.vector_norm(torch.stack(norms))


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    epoch: int,
    *,
    scaler: Any = None,
    amp: bool = False,
    max_steps: int | None = None,
    grad_clip: float | None = 5.0,
    id_weight: float = 1.0,
    triplet_weight: float = 1.0,
    margin: float = 0.3,
    global_step_start: int = 0,
    extra_loss_fn: Any = None,
) -> dict[str, Any]:
    """Train one epoch using explicit dictionary batches on each process.

    The caller places the model on ``device``, owns scheduler stepping and any
    frozen-backbone policy. The sampler's epoch is set here when supported. CPU
    AMP uses bfloat16; CUDA AMP uses float16 and a supplied persistent GradScaler
    (or an epoch-local scaler if none was supplied). Pass the persistent scaler
    to checkpoint helpers for exact AMP continuation. Scaled-gradient overflows
    are skipped and reported; nonfinite unscaled training fails explicitly.
    """
    device = torch.device(device)
    if distributed_active() and (amp or (scaler is not None and scaler.is_enabled())):
        raise ValueError("Distributed training currently requires FP32; AMP is supported only on a single process")
    epoch = _nonnegative_integer("epoch", epoch)
    global_step_start = _nonnegative_integer("global_step_start", global_step_start)
    if max_steps is not None:
        max_steps = _nonnegative_integer("max_steps", max_steps)
    if grad_clip is not None:
        grad_clip = _nonnegative_number("grad_clip", grad_clip)
        if grad_clip == 0:
            raise ValueError("grad_clip must be positive, or None to disable clipping.")
    if amp and device.type not in {"cpu", "cuda"}:
        raise ValueError("Baseline AMP currently supports CPU and CUDA devices.")
    if amp and device.type == "cuda" and scaler is None:
        scaler = torch.amp.GradScaler("cuda")
    scaling = scaler is not None and scaler.is_enabled()
    sampler = getattr(loader, "batch_sampler", None)
    if not hasattr(sampler, "set_epoch"):
        sampler = getattr(loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    totals = {"loss": 0.0, "id_loss": 0.0, "triplet_loss": 0.0}
    extra_totals, extra_counts = {}, {}
    steps = samples = correct = valid_triplets = optimizer_steps = skipped_updates = 0
    grad_norm_sum = grad_norm_count = 0
    start = time.perf_counter()
    batches = iter(loader) if max_steps is None else islice(loader, max_steps)
    for batch in batches:
        if not isinstance(batch, Mapping):
            raise TypeError("Baseline training expects dictionary batches.")
        images = batch["images"].to(device, non_blocking=True)
        pids = batch["pids"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)
            if amp else nullcontext()
        )
        with context:
            output = model(images)
            losses = compute_baseline_loss(output, pids, id_weight, triplet_weight, margin)
            extra_losses = None
            if extra_loss_fn is not None:
                extra_losses = extra_loss_fn(output, {**batch, "pids": pids}, epoch)
                extra_loss = extra_losses["loss"]
                if not isinstance(extra_loss, torch.Tensor) or extra_loss.ndim != 0:
                    raise ValueError("extra_loss_fn must return a scalar Tensor under 'loss'")
                losses["loss"] = losses["loss"] + extra_loss
                _require_finite("total loss with extra supervision", losses["loss"])
        if scaling:
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
        else:
            losses["loss"].backward()
        synchronize_gradients(parameters)
        grad_norm = _gradient_norm(parameters)
        finite_gradient = bool(torch.isfinite(grad_norm))
        if finite_gradient:
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
            grad_norm_sum += float(grad_norm)
            grad_norm_count += 1
        elif not scaling:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Unscaled model gradients contain NaN or infinity.")
        if scaling:
            # unscale_ records overflow before any clipping. GradScaler owns the
            # skip/backoff decision, so a bad scaled step cannot mutate weights.
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer_steps += int(finite_gradient)
        skipped_updates += int(not finite_gradient)
        after_step = getattr(extra_loss_fn, "after_optimizer_step", None)
        if after_step is not None:
            # The loss has finished reading its old teacher state. In particular,
            # AMP overflow must never contaminate an external prototype memory.
            after_step(output, {**batch, "pids": pids}, epoch, step_succeeded=finite_gradient)

        batch_size = int(pids.numel())
        steps += 1
        samples += batch_size
        valid_triplets += losses["valid_triplets"]
        correct += int(output["logits"].detach().argmax(dim=1).eq(pids).sum())
        for name in totals:
            totals[name] += float(losses[name].detach()) * batch_size
        if extra_losses is not None:
            for name, value in extra_losses.items():
                if name == "loss":
                    continue
                value = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
                if not math.isfinite(value):
                    raise FloatingPointError(f"Extra loss metric {name} is not finite")
                if name.endswith(("_valid_anchors", "_valid_parts", "_skipped_anchors")):
                    extra_counts[name] = extra_counts.get(name, 0) + int(value)
                else:
                    extra_totals[name] = extra_totals.get(name, 0.0) + value * batch_size
    optimizer.zero_grad(set_to_none=True)
    result: dict[str, Any] = {name: value / samples if samples else 0.0 for name, value in totals.items()}
    result.update({name: value / samples if samples else 0.0 for name, value in extra_totals.items()})
    result.update(extra_counts)
    result.update({
        "accuracy": correct / samples if samples else 0.0,
        "valid_triplets": valid_triplets,
        "steps": steps,
        "samples": samples,
        "optimizer_steps": optimizer_steps,
        "skipped_updates": skipped_updates,
        "global_step": global_step_start + optimizer_steps,
        "grad_norm": grad_norm_sum / grad_norm_count if grad_norm_count else 0.0,
        "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
        "epoch": epoch,
        "elapsed_seconds": time.perf_counter() - start,
    })
    return aggregate_epoch_stats(result)


def _unwrap_model(model: nn.Module) -> nn.Module:
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def _class_name(value: Any) -> str | None:
    if value is None:
        return None
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _optimizer_parameter_names(model: nn.Module, optimizer: Any) -> list[list[str]] | None:
    if optimizer is None:
        return None
    names = {id(parameter): name for name, parameter in _unwrap_model(model).named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        try:
            groups.append([names[id(parameter)] for parameter in group["params"]])
        except KeyError as error:
            raise ValueError("The optimizer contains a parameter outside the checkpoint model.") from error
    return groups


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count differs from the checkpoint; use restore_rng=False for inference/device changes.")
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    global_step: int,
    config: Mapping[str, Any],
    mappings: Mapping[str, Any],
    extra: Any = None,
    scaler: Any = None,
) -> None:
    """Atomically save model, optimizer/LR, scheduler, scaler and global RNGs.

    ``extra`` can carry caller-owned state such as an independent DataLoader
    generator. ``epoch`` is the completed epoch, not an implicit next-epoch index.
    """
    epoch = _nonnegative_integer("epoch", epoch)
    global_step = _nonnegative_integer("global_step", global_step)
    if not isinstance(config, Mapping) or not isinstance(mappings, Mapping):
        raise TypeError("config and mappings must be mappings.")
    payload = {
        "format_version": _CHECKPOINT_VERSION,
        "model": _unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "optimizer_class": _class_name(optimizer),
        "optimizer_parameter_names": _optimizer_parameter_names(model, optimizer),
        "scheduler_class": _class_name(scheduler),
        "epoch": epoch,
        "global_step": global_step,
        "config": copy.deepcopy(dict(config)),
        "mappings": copy.deepcopy(dict(mappings)),
        "extra": copy.deepcopy(extra),
        "rng": _rng_state(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _check_model_state(model: nn.Module, saved: Mapping[str, Any]) -> None:
    current = _unwrap_model(model).state_dict()
    missing = sorted(set(current) - set(saved))
    unexpected = sorted(set(saved) - set(current))
    if missing or unexpected:
        raise ValueError(f"Checkpoint model keys differ: missing={missing[:8]}, unexpected={unexpected[:8]}")
    for name, value in current.items():
        candidate = saved[name]
        if isinstance(value, torch.Tensor):
            if not isinstance(candidate, torch.Tensor) or value.shape != candidate.shape or value.dtype != candidate.dtype:
                raise ValueError(f"Checkpoint tensor shape/dtype differs for {name}.")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Any = None,
    scheduler: Any = None,
    *,
    expected_mappings: Mapping[str, Any] | None = None,
    scaler: Any = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Strictly restore a checkpoint and return its saved metadata/state.

    Full training state includes Python/NumPy RNG objects, so loading explicitly
    uses PyTorch's full checkpoint deserializer. Keys, shapes, dtypes, identity
    mappings, optimizer class/parameter order and scheduler class are checked
    before model or optimizer state is changed. Inference may omit training
    objects and set restore_rng=False.
    """
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != _CHECKPOINT_VERSION:
        raise ValueError("Unsupported or incomplete baseline checkpoint format.")
    required = {"model", "optimizer", "scheduler", "scaler", "epoch", "global_step", "config", "mappings", "extra", "rng"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint is missing required fields: {sorted(required - set(checkpoint))}")
    if expected_mappings is not None and checkpoint["mappings"] != dict(expected_mappings):
        raise ValueError("Checkpoint training-label mappings differ from the current manifest.")
    _check_model_state(model, checkpoint["model"])
    if optimizer is not None:
        if checkpoint["optimizer"] is None or checkpoint.get("optimizer_class") != _class_name(optimizer):
            raise ValueError("Checkpoint optimizer is missing or has a different class.")
        if checkpoint.get("optimizer_parameter_names") != _optimizer_parameter_names(model, optimizer):
            raise ValueError("Checkpoint optimizer parameter groups/order differ from the current optimizer.")
    if scheduler is not None and (
        checkpoint["scheduler"] is None or checkpoint.get("scheduler_class") != _class_name(scheduler)
    ):
        raise ValueError("Checkpoint scheduler is missing or has a different class.")
    if scaler is not None and checkpoint["scaler"] is None:
        raise ValueError("The requested gradient scaler has no checkpoint state.")

    _unwrap_model(model).load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if optimizer is not None:
        # Some custom scheduler loaders touch the optimizer; preserve the exact
        # LR recorded when this checkpoint was created.
        for group, saved in zip(optimizer.param_groups, checkpoint["optimizer"]["param_groups"]):
            group["lr"] = saved["lr"]
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng:
        _restore_rng(checkpoint["rng"])
    return checkpoint

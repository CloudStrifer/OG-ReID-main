"""Synchronous outer updates for unwrapped, functional FMEG models.

This deliberately does not wrap the model in DDP: FMEG uses autograd.grad and
functional_call for temporary local parameters. Each process computes its own
loss, then the *outer* gradients are averaged once before clipping/stepping.
Batch mining and inner adaptation remain local to a rank. All ranks must run
the same number of optimizer iterations, using the same parameter structure.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import math
import random

import numpy as np
import torch
from torch import distributed as dist
from torch import nn


def distributed_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _all_objects(value):
    if not distributed_active():
        return [value]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def _control_device():
    # NCCL's object collectives also use this current CUDA device. The launcher
    # must set it before creating the process group.
    return torch.device("cuda", torch.cuda.current_device()) if str(dist.get_backend()) == "nccl" else torch.device("cpu")


@torch.no_grad()
def synchronize_model(model: nn.Module) -> None:
    """Validate structure on every rank, then broadcast rank 0's initial state.

    Broadcast includes frozen parameters and registered buffers. ViT backbones
    have no running BatchNorm statistics; arbitrary mutable training buffers
    would need an explicit synchronization policy of their own.
    """
    if not distributed_active():
        return
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    signature = [(name, tuple(value.shape), str(value.dtype), value.device.type,
                  bool(value.requires_grad)) for name, value in tensors]
    signatures = _all_objects(signature)
    if any(value != signatures[0] for value in signatures):
        raise ValueError("Distributed model parameter/buffer structures differ across ranks")
    for _, value in tensors:
        dist.broadcast(value, src=0)


@torch.no_grad()
def synchronize_gradients(parameters_or_model, *, bucket_bytes: int = 25 * 1024 * 1024) -> None:
    """Average dense outer gradients, preserving globally unused grad=None.

    A locally unused parameter contributes zero when another rank used it.
    Globally unused parameters remain None, so optimizers do not accidentally
    apply weight decay or create momentum to them. Deterministic buckets bound
    temporary storage; parameter registration/order must match on all ranks.
    """
    if not distributed_active():
        return
    if isinstance(bucket_bytes, bool) or not isinstance(bucket_bytes, int) or bucket_bytes < 1:
        raise ValueError("bucket_bytes must be a positive integer")
    iterable = parameters_or_model.parameters() if isinstance(parameters_or_model, nn.Module) else parameters_or_model
    parameters = [parameter for parameter in iterable if parameter.requires_grad]
    if not parameters:
        return
    # One collective fixes the None pattern for every subsequent bucket, and
    # makes a sparse-gradient error visible on all ranks before the data calls.
    presence = torch.tensor(
        [int(parameter.grad is not None) for parameter in parameters]
        + [int(any(parameter.grad is not None and parameter.grad.layout != torch.strided
                   for parameter in parameters))],
        dtype=torch.int32, device=_control_device(),
    )
    dist.all_reduce(presence, op=dist.ReduceOp.SUM)
    used = presence.cpu().tolist()
    if used[-1]:
        raise ValueError("Synchronous FMEG updates require dense strided gradients")
    world_size = dist.get_world_size()

    def reduce_bucket(bucket):
        flat = torch.cat([(parameter.grad.detach() if parameter.grad is not None else torch.zeros_like(parameter)).reshape(-1)
                          for parameter in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        offset = 0
        for parameter in bucket:
            count = parameter.numel()
            averaged = flat[offset:offset + count].view_as(parameter)
            if parameter.grad is None:
                parameter.grad = averaged.clone()
            else:
                parameter.grad.copy_(averaged)
            offset += count

    bucket, size, kind = [], 0, None
    for parameter, count in zip(parameters, used[:-1]):
        if not count:
            parameter.grad = None
            continue
        next_kind = (parameter.device, parameter.dtype)
        nbytes = parameter.numel() * parameter.element_size()
        if bucket and (kind != next_kind or size + nbytes > bucket_bytes):
            reduce_bucket(bucket)
            bucket, size = [], 0
        bucket.append(parameter)
        kind, size = next_kind, size + nbytes
    if bucket:
        reduce_bucket(bucket)


_STEP_FIELDS = {"steps", "optimizer_steps", "skipped_updates", "global_step", "epoch", "learning_rates"}
_COUNT_FIELDS = {"samples", "meta_samples", "episode_observations", "valid_triplets"}


def aggregate_epoch_stats(stats: Mapping) -> dict:
    """Return global weighted metrics and global observation counts on all ranks.

    Synchronized steps/global_step are preserved, never multiplied by world
    size. Loss/accuracy use observation weights; gradient norms use optimizer
    steps. Elapsed time and adaptation size use the slowest/largest rank.
    Episode examples retain their rank so local sampling remains auditable.
    """
    if not isinstance(stats, Mapping):
        raise TypeError("Epoch statistics must be a mapping")
    gathered = _all_objects(dict(stats))
    if len(gathered) == 1:
        return dict(stats)
    result = {}
    keys = set().union(*(row.keys() for row in gathered))
    for name in _STEP_FIELDS & keys:
        values = [row.get(name) for row in gathered]
        if any(value != values[0] for value in values):
            raise ValueError(f"Distributed ranks disagree on synchronized epoch field {name}")
        result[name] = values[0]
    weights = [row.get("samples", 0) for row in gathered]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in weights):
        raise ValueError("Epoch sample counts must be finite and nonnegative")
    for name in keys - _STEP_FIELDS - {"first_episodes", "episodes_by_factor"}:
        values = [row.get(name, 0) for row in gathered]
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            if any(value != values[0] for value in values):
                raise ValueError(f"Unsupported differing distributed epoch field {name}")
            result[name] = copy.deepcopy(values[0])
        elif not all(math.isfinite(value) for value in values):
            raise FloatingPointError(f"Distributed epoch metric {name} is not finite")
        elif name in _COUNT_FIELDS or name.endswith(("_valid_anchors", "_valid_parts", "_skipped_anchors", "valid_triplets")):
            result[name] = sum(values)
        elif name in {"adaptation_max_change", "elapsed_seconds"}:
            result[name] = max(values)
        else:
            current_weights = [row.get("optimizer_steps", 0) for row in gathered] if name == "grad_norm" else weights
            total = sum(current_weights)
            result[name] = sum(value * weight for value, weight in zip(values, current_weights)) / total if total else 0.0
    if "episodes_by_factor" in keys:
        factors = set().union(*(row.get("episodes_by_factor", {}).keys() for row in gathered))
        result["episodes_by_factor"] = {name: sum(row.get("episodes_by_factor", {}).get(name, 0) for row in gathered) for name in sorted(factors)}
    if "first_episodes" in keys:
        result["first_episodes"] = copy.deepcopy(gathered[0].get("first_episodes", []))
        result["first_episodes_by_rank"] = [{"rank": rank, "episodes": copy.deepcopy(row.get("first_episodes", []))}
                                             for rank, row in enumerate(gathered)]
    result["world_size"] = len(gathered)
    result["samples_by_rank"] = weights
    return result


def gather_rank_state(loader_generator=None) -> dict:
    """Collect each process's RNG/loader state; call on *every* rank at save time."""
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    state = {"rank": rank, "python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state().cpu() if torch.cuda.is_available() else None,
             "loader_generator": loader_generator.get_state() if loader_generator is not None else None}
    states = _all_objects(state)
    return {"format_version": 1, "world_size": len(states), "rank_states": states}


def restore_rank_state(saved, world_size: int, rank: int, loader_generator=None) -> None:
    """Restore exactly one rank, rejecting changed world size or missing state.

    Only the current CUDA device RNG is restored; torchrun can remap device
    ordinals across hosts. Resumption must keep the same device type/world size.
    """
    if (isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1
            or isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world_size):
        raise ValueError("Invalid distributed restore world_size/rank")
    if (not isinstance(saved, Mapping) or saved.get("format_version") != 1
            or saved.get("world_size") != world_size):
        raise ValueError("Checkpoint distributed world size/version differs; exact resume requires the same world size")
    if dist.is_available() and dist.is_initialized() and (dist.get_world_size() != world_size or dist.get_rank() != rank):
        raise ValueError("Requested RNG rank/world size differs from the active process group")
    states = saved.get("rank_states")
    if (not isinstance(states, list) or len(states) != world_size
            or any(not isinstance(row, Mapping) for row in states)
            or [row.get("rank") for row in states] != list(range(world_size))):
        raise ValueError("Checkpoint must contain one ordered RNG state for every rank")
    state = states[rank]
    required = {"rank", "python", "numpy", "torch", "cuda", "loader_generator"}
    if not required.issubset(state):
        raise ValueError("Checkpoint rank RNG state is incomplete")
    if (state["cuda"] is not None) != torch.cuda.is_available():
        raise ValueError("Checkpoint RNG device type differs; exact resume requires the same CPU/CUDA type")
    if (state["loader_generator"] is not None) != (loader_generator is not None):
        raise ValueError("Checkpoint loader-generator state does not match the current loader")
    # Validate the portable states before mutating any process-global RNG.
    try:
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(state["numpy"])
        torch.Generator().set_state(state["torch"].cpu())
        if loader_generator is not None:
            torch.Generator(device=loader_generator.device).set_state(state["loader_generator"].cpu())
    except (TypeError, ValueError, RuntimeError, AttributeError) as error:
        raise ValueError("Checkpoint rank RNG state is invalid") from error
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())
    if loader_generator is not None:
        loader_generator.set_state(state["loader_generator"].cpu())

"""Factor-held-out training with local adaptation and synchronized outer updates."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from itertools import islice
import math
import time

import torch
from torch import nn

from processor.baseline import compute_baseline_loss, _gradient_norm, _require_finite
from utils.distributed_training import distributed_active, synchronize_gradients, aggregate_epoch_stats


def validate_episode(episode, factor_maps=None):
    """Check the real factor separation before any forward or parameter update."""
    factor = episode["factor"]
    if factor not in ("category", "modality", "domain"):
        raise ValueError("Unsupported FMEG factor")
    key = {"category": "category_ids", "modality": "modality_ids", "domain": "domain_ids"}[factor]
    for side in ("inner", "heldout"):
        batch = episode[side]
        if not isinstance(batch, Mapping) or not batch.get("records"):
            raise ValueError("FMEG needs source-training records on both episode sides")
        if any(record.split != "train" for record in batch["records"]):
            raise ValueError("FMEG cannot use formal query/gallery records")
        if len(batch["records"]) != batch["images"].shape[0]:
            raise ValueError("FMEG record count differs from image count")
        if any(int(label) < 0 for label in batch[key]):
            raise ValueError("FMEG cannot use unknown factor labels")
        identities, counts = torch.unique(batch["pids"], return_counts=True)
        if len(identities) < 2 or bool((counts < 2).any()):
            raise ValueError("FMEG requires at least two identities and two observations per identity on each side")
    inner_values, held_values = set(episode["inner"][key].tolist()), set(episode["heldout"][key].tolist())
    if inner_values & held_values or len(held_values) != 1:
        raise ValueError("The held-out factor is not strictly separated from inner training")
    if factor_maps is not None:
        value = episode["heldout_value"]
        if value not in factor_maps[factor] or held_values != {factor_maps[factor][value]}:
            raise ValueError("Held-out factor name and batch label disagree")
    if factor == "modality":
        if set(episode["inner"]["pids"].tolist()) != set(episode["heldout"]["pids"].tolist()):
            raise ValueError("Modality episodes require the same real training identities on both sides")
        for field in ("domain_ids", "category_ids"):
            both = torch.cat((episode["inner"][field], episode["heldout"][field]))
            if torch.unique(both).numel() != 1:
                raise ValueError("Modality episodes must use the same real source and semantic category")
    if factor == "domain":
        both = torch.cat((episode["inner"]["category_ids"], episode["heldout"]["category_ids"]))
        if torch.unique(both).numel() != 1:
            raise ValueError("Domain episodes must compare the same semantic category")


def memory_exclusions(memory, episode, factor_maps):
    """Mask the complete held-out factor, including unsampled memory identities."""
    factor, value = episode["factor"], episode["heldout_value"]
    if factor not in factor_maps or value not in factor_maps[factor]:
        raise ValueError("Held-out factor is absent from the training mappings")
    label = factor_maps[factor][value]
    key = {"category": "category_ids", "modality": "modality_ids", "domain": "domain_ids"}[factor]
    if set(episode["heldout"][key].tolist()) != {label}:
        raise ValueError("Held-out factor name and batch label disagree")
    device = memory.global_prototypes.device
    identities = torch.zeros(memory.num_identities, dtype=torch.bool, device=device)
    modalities = torch.zeros(memory.num_modalities, dtype=torch.bool, device=device)
    if factor == "category":
        identities = memory.identity_categories.eq(label)
    elif factor == "domain":
        identities = memory.identity_domains.eq(label)
    elif factor == "modality":
        modalities[label] = True  # Aggregate prototypes cannot safely remove this modality.
    return identities, modalities


def _on_device(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def train_fmeg_one_epoch(model, loader, optimizer, device, epoch, *, objective,
                         extra_loss_fn=None, factor_maps=None, warmup_epochs=5,
                         scaler=None, amp=False, max_steps=None, grad_clip=5.0,
                         id_weight=1.0, triplet_weight=1.0, margin=0.3, global_step_start=0):
    """Backprop base(inner)+meta(temporary params, heldout), then write inner memory.

    Warmup uses both episode sides together for ordinary source learning; active
    episodes never use heldout observations for inner adaptation or memory writes.
    """
    device = torch.device(device)
    if distributed_active() and (amp or (scaler is not None and scaler.is_enabled())):
        raise ValueError("Distributed FMEG currently requires FP32; AMP is supported only on a single process")
    if epoch < 1 or warmup_epochs < 0 or (max_steps is not None and max_steps < 1):
        raise ValueError("Invalid FMEG epoch, warmup or step limit")
    if grad_clip is not None and (not math.isfinite(grad_clip) or grad_clip <= 0):
        raise ValueError("grad_clip must be positive or None")
    if amp and device.type == "cuda" and scaler is None:
        scaler = torch.amp.GradScaler("cuda")
    scaling = scaler is not None and scaler.is_enabled()
    if hasattr(loader.batch_sampler, "set_epoch"):
        loader.batch_sampler.set_epoch(epoch)
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    totals, counts, episodes_by_factor = {}, {}, {}
    steps = samples = correct = updates = skipped = 0
    meta_samples = episode_observations = 0
    maximum_adaptation = 0.0
    first_episodes = []
    norm_sum = 0.0
    start = time.perf_counter()
    iterator = iter(loader) if max_steps is None else islice(loader, max_steps)
    for episode in iterator:
        validate_episode(episode, factor_maps)
        inner, heldout = (_on_device(episode[side], device) for side in ("inner", "heldout"))
        optimizer.zero_grad(set_to_none=True)
        active = epoch > warmup_epochs
        exclusions = {}
        if active and extra_loss_fn is not None and hasattr(extra_loss_fn, "memory"):
            identities, modalities = memory_exclusions(extra_loss_fn.memory, episode, factor_maps)
            exclusions = dict(excluded_identities=identities, excluded_modalities=modalities)

        def base_loss(output, batch, current_epoch):
            base = compute_baseline_loss(output, batch["pids"], id_weight, triplet_weight, margin)
            if extra_loss_fn is not None:
                extra = extra_loss_fn(output, batch, current_epoch, **exclusions)
                base["loss"] = base["loss"] + extra["loss"]
                base.update({key: value for key, value in extra.items() if key != "loss"})
            return base

        context = torch.autocast(device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16) if amp else nullcontext()
        with context:
            if active:
                result = objective(model, inner, heldout, base_loss_fn=base_loss, epoch=epoch)
                loss, output, stats = result["loss"], result["inner_output"], result["base_metrics"]
                stats = {**stats, "meta_loss": result["meta_loss"],
                    "base_loss": result["base_loss"],
                    "heldout_triplet_loss": result["heldout_triplet_loss"],
                    "heldout_cue_loss": result["heldout_cue_loss"],
                    "heldout_valid_triplets": result["heldout_valid_triplets"],
                    "heldout_cue_valid_anchors": result["heldout_cue_valid_anchors"],
                    "adaptation_max_change": result["adaptation_max_change"]}
                write_batch = inner
            else:
                # Collate actual examples, preserving metadata; all remain source train.
                write_batch = {}
                for key in inner:
                    left, right = inner[key], heldout[key]
                    write_batch[key] = torch.cat((left, right)) if isinstance(left, torch.Tensor) else left + right
                output = model(write_batch["images"])
                stats = base_loss(output, write_batch, epoch)
                loss = stats["loss"]
                stats = {**stats, "meta_loss": loss.detach() * 0,
                         "heldout_triplet_loss": 0.0, "heldout_cue_loss": 0.0,
                         "heldout_valid_triplets": 0, "heldout_cue_valid_anchors": 0,
                         "adaptation_max_change": 0.0}
            _require_finite("FMEG total loss", loss)
        if scaling:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        synchronize_gradients(parameters)
        norm = _gradient_norm(parameters)
        finite = bool(torch.isfinite(norm))
        if finite:
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
            norm_sum += float(norm)
        elif not scaling:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("FMEG gradients contain NaN or infinity")
        if scaling:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if hasattr(extra_loss_fn, "after_optimizer_step"):
            extra_loss_fn.after_optimizer_step(output, write_batch, epoch, step_succeeded=finite)
        n = len(write_batch["pids"])
        steps += 1
        samples += n
        updates += int(finite)
        skipped += int(not finite)
        meta_samples += len(heldout["pids"]) if active else 0
        episode_observations += len(inner["pids"]) + len(heldout["pids"])
        correct += int(output["logits"].detach().argmax(dim=1).eq(write_batch["pids"]).sum())
        episodes_by_factor[episode["factor"]] = episodes_by_factor.get(episode["factor"], 0) + 1
        stats = {**stats, "loss": loss, "meta_active": float(active),
                 "memory_disabled_for_modality": float(active and episode["factor"] == "modality" and bool(exclusions))}
        maximum_adaptation = max(maximum_adaptation, float(stats["adaptation_max_change"]))
        if len(first_episodes) < 3:
            first_episodes.append(dict(factor=episode["factor"], heldout_value=episode["heldout_value"],
                context=episode.get("context", {}), inner_identities=inner["pids"].unique().tolist(),
                heldout_identities=heldout["pids"].unique().tolist(),
                excluded_memory_identities=int(exclusions["excluded_identities"].sum()) if exclusions else 0,
                memory_disabled_for_modality=bool(stats["memory_disabled_for_modality"]),
                meta_loss=float(stats["meta_loss"].detach()) if isinstance(stats["meta_loss"], torch.Tensor) else float(stats["meta_loss"]),
                heldout_valid_triplets=int(stats["heldout_valid_triplets"]),
                heldout_cue_valid_anchors=int(stats["heldout_cue_valid_anchors"]),
                adaptation_max_change=float(stats["adaptation_max_change"])))
        for name, value in stats.items():
            if not isinstance(value, (int, float, torch.Tensor)):
                continue
            value = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite FMEG metric {name}")
            if name.endswith(("_valid_anchors", "_valid_parts", "_skipped_anchors", "valid_triplets")):
                counts[name] = counts.get(name, 0) + int(value)
            else:
                totals[name] = totals.get(name, 0.0) + value * n
        if active:
            del result  # Do not retain temporary parameter mappings between episodes.
    optimizer.zero_grad(set_to_none=True)
    report = {key: value / samples if samples else 0.0 for key, value in totals.items()}
    report.update(counts)
    report.update(steps=steps, samples=samples, optimizer_steps=updates, skipped_updates=skipped,
        meta_samples=meta_samples, episode_observations=episode_observations,
        adaptation_max_change=maximum_adaptation, first_episodes=first_episodes,
        global_step=global_step_start + updates, accuracy=correct / samples if samples else 0.0,
        grad_norm=norm_sum / updates if updates else 0.0, epoch=epoch, episodes_by_factor=episodes_by_factor,
        learning_rates=[float(group["lr"]) for group in optimizer.param_groups],
        elapsed_seconds=time.perf_counter() - start)
    return aggregate_epoch_stats(report)

"""Batch-only identity-discriminative supervision for part reliability.

The comparison branch is a detached teacher: it chooses legal identity pairs and
forms reliability targets without optimizing those targets through Cue loss.
Memory prototypes and factor-held-out episodes belong to later method stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import math
from typing import Any

import torch
from torch.nn import functional as F


__all__ = ["compute_cue_loss"]

_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _temperature(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    converted = torch.tensor(value, dtype=torch.float32).item()
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError(f"{name} must remain finite and positive in float32.")
    return converted


def _finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"{name} contains NaN or infinity.")


def _field(record: Any, name: str) -> Any:
    return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)


def _same_observation_mask(records: Sequence[Any], device: torch.device) -> torch.Tensor:
    """Group metadata is scoped to its dataset, never to numeric ID alone."""
    count = len(records)
    blocked = [[False] * count for _ in range(count)]
    for left in range(count):
        blocked[left][left] = True
        for right in range(left + 1, count):
            if _field(records[left], "dataset") != _field(records[right], "dataset"):
                continue
            duplicate = False
            for field in ("sample_id", "source_image_id", "group_id"):
                value = _field(records[left], field)
                if value is not None and value != "" and value == _field(records[right], field):
                    duplicate = True
                    break
            blocked[left][right] = blocked[right][left] = duplicate
    return torch.tensor(blocked, dtype=torch.bool, device=device)


def _soft_match(anchor_parts: torch.Tensor, candidate_parts: torch.Tensor,
                candidate_visible: torch.Tensor, temperature: float) -> torch.Tensor:
    similarities = torch.einsum("bkd,bjd->bkj", anchor_parts, candidate_parts)
    similarities = similarities.masked_fill(~candidate_visible[:, None, :], -torch.inf)
    maxima = similarities.max(dim=-1).values
    # Subtract before dividing: very small positive temperatures must not create
    # a positive infinity inside logsumexp. Each candidate has >=1 visible part.
    centered = (similarities - maxima[:, :, None]) / temperature
    log_count = candidate_visible.sum(dim=1).float().log()[:, None]
    return maxima + temperature * (torch.logsumexp(centered, dim=-1) - log_count)


def compute_cue_loss(
    parts: torch.Tensor,
    reliability_logits: torch.Tensor,
    pids: torch.Tensor,
    category_ids: torch.Tensor,
    global_features: torch.Tensor,
    *,
    records: Sequence[Any] | None = None,
    matching_temperature: float = 0.1,
    target_temperature: float = 0.1,
    weight_temperature: float = 1.0,
    visible_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Return KL(stop_gradient(target) || predicted reliability) and diagnostics.

    Legal positives have the same global training identity, excluding self and
    metadata-linked duplicate samples, original images and capture/augmentation
    groups. A different modality of the same capture is not a separate positive.
    Select the lowest global-CLS cosine positive and highest same-category,
    different-identity cosine negative. Domains do not constrain negative mining.
    Records are optional; without them only self can be identified as duplicate.

    The target compares each anchor part with *all visible parts* of its selected
    positive/negative via normalized LogSumExp cosine matching. At least two
    visible anchor parts are needed to supervise a selection distribution; a
    candidate needs one. Invisible parts have zero target/delta and no logit
    gradient. No visibility is inferred when the mask is absent.

    Targets, deltas and pair selection are detached and computed in float32 even
    under autocast. Invalid anchors have zero targets/deltas and -1 pair indices.
    ``valid_parts`` counts visible parts of supervised anchors, not all batch
    parts. A batch with no valid anchors returns a differentiable zero loss.
    """
    matching_temperature = _temperature("matching_temperature", matching_temperature)
    target_temperature = _temperature("target_temperature", target_temperature)
    weight_temperature = _temperature("weight_temperature", weight_temperature)
    if not isinstance(parts, torch.Tensor) or parts.ndim != 3 or not parts.is_floating_point():
        raise ValueError("parts must be a floating-point B-by-K-by-D tensor.")
    batch_size, part_count, dimension = parts.shape
    if min(batch_size, part_count, dimension) < 1:
        raise ValueError("parts dimensions must be nonempty.")
    for name, value, shape in (
        ("reliability_logits", reliability_logits, (batch_size, part_count)),
        ("global_features", global_features, (batch_size, dimension)),
    ):
        if not isinstance(value, torch.Tensor) or value.shape != shape or not value.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor with shape {shape}.")
        if value.device != parts.device:
            raise ValueError(f"{name} must be on the same device as parts.")
    for name, labels in (("pids", pids), ("category_ids", category_ids)):
        if not isinstance(labels, torch.Tensor) or labels.shape != (batch_size,) or labels.dtype not in _INTEGER_DTYPES:
            raise ValueError(f"{name} must be a B-element integer tensor.")
        if labels.device != parts.device or bool((labels < 0).any()):
            raise ValueError(f"{name} must contain nonnegative training labels on the parts device.")
    for name, value in (("parts", parts), ("reliability_logits", reliability_logits), ("global_features", global_features)):
        _finite(name, value)
    if visible_mask is None:
        visible = torch.ones((batch_size, part_count), dtype=torch.bool, device=parts.device)
    else:
        if not isinstance(visible_mask, torch.Tensor) or visible_mask.shape != (batch_size, part_count) or visible_mask.dtype != torch.bool:
            raise ValueError("visible_mask must be a boolean B-by-K tensor.")
        if visible_mask.device != parts.device:
            raise ValueError("visible_mask must be on the same device as parts.")
        visible = visible_mask
    if records is not None and len(records) != batch_size:
        raise ValueError("records must contain one metadata record per batch observation.")

    context = torch.autocast(device_type=parts.device.type, enabled=False) if parts.device.type in {"cpu", "cuda"} else nullcontext()
    with context:
        with torch.no_grad():
            normalized_parts = F.normalize(parts.detach().float(), p=2, dim=-1)
            normalized_global = F.normalize(global_features.detach().float(), p=2, dim=-1)
            _finite("normalized parts", normalized_parts)
            _finite("normalized global features", normalized_global)
            cosine = normalized_global @ normalized_global.T
            same_identity = pids[:, None].eq(pids[None, :])
            blocked = (
                _same_observation_mask(records, parts.device) if records is not None
                else torch.eye(batch_size, dtype=torch.bool, device=parts.device)
            )
            has_visible_candidate = visible.any(dim=1)[None, :]
            positive_mask = same_identity & ~blocked & has_visible_candidate
            negative_mask = ~same_identity & category_ids[:, None].eq(category_ids[None, :]) & has_visible_candidate
            valid = visible.sum(dim=1).ge(2) & positive_mask.any(dim=1) & negative_mask.any(dim=1)
            valid_rows = valid.nonzero(as_tuple=False).flatten()
            valid_anchors = int(valid_rows.numel())
            valid_parts = int(visible[valid].sum())
            positive_indices = torch.full((batch_size,), -1, dtype=torch.long, device=parts.device)
            negative_indices = torch.full_like(positive_indices, -1)
            targets = torch.zeros((batch_size, part_count), dtype=torch.float32, device=parts.device)
            deltas = torch.zeros_like(targets)
            if valid_anchors:
                positives = cosine.masked_fill(~positive_mask, torch.inf).argmin(dim=1)[valid]
                negatives = cosine.masked_fill(~negative_mask, -torch.inf).argmax(dim=1)[valid]
                positive_indices[valid] = positives
                negative_indices[valid] = negatives
                positive_match = _soft_match(normalized_parts[valid], normalized_parts[positives], visible[positives], matching_temperature)
                negative_match = _soft_match(normalized_parts[valid], normalized_parts[negatives], visible[negatives], matching_temperature)
                differences = (positive_match - negative_match).masked_fill(~visible[valid], 0.0)
                _finite("part discrimination deltas", differences)
                deltas[valid] = differences
                target_logits = differences.masked_fill(~visible[valid], -torch.inf)
                target_logits = (target_logits - target_logits.max(dim=1, keepdim=True).values) / target_temperature
                targets[valid] = F.softmax(target_logits, dim=1)
                _finite("reliability targets", targets)

        per_anchor_loss = reliability_logits.float()[:, 0] * 0.0
        if valid_anchors:
            prediction_logits = reliability_logits[valid].float().masked_fill(~visible[valid], -torch.inf)
            prediction_logits = (prediction_logits - prediction_logits.max(dim=1, keepdim=True).values) / weight_temperature
            log_prediction = F.log_softmax(prediction_logits, dim=1).masked_fill(~visible[valid], 0.0)
            per_anchor_loss = per_anchor_loss.index_copy(0, valid_rows,
                F.kl_div(log_prediction, targets[valid], reduction="none").sum(dim=1))
            cue_loss = per_anchor_loss[valid].mean()
        else:
            cue_loss = reliability_logits.float().reshape(-1)[0] * 0.0
        _finite("Cue loss", cue_loss)
    return {
        "cue_loss": cue_loss,
        "valid_anchors": valid_anchors,
        "valid_parts": valid_parts,
        "targets": targets,
        "deltas": deltas,
        "positive_indices": positive_indices,
        "negative_indices": negative_indices,
        "valid_mask": valid,
        "per_anchor_loss": per_anchor_loss,
    }

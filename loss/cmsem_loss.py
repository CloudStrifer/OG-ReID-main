"""Detached-prototype CMSEM objectives for the fused retrieval space.

Memory owns prototypes and their post-optimization updates. These functions only
read it: Cue differentiates reliability logits, and Mem differentiates the input
embedding. They do not update memory or implement factor-held-out episodes.
"""

from __future__ import annotations

from contextlib import nullcontext
import operator
from typing import Any

import torch
from torch.nn import functional as F

from .idpel_loss import _finite, _soft_match, _temperature


__all__ = ["compute_memory_cue_loss", "compute_memory_contrastive_loss"]
_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _count(name, value):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a nonnegative integer.") from error
    if isinstance(value, bool) or result < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return result


def _mask(name, value, size, device):
    if value is None:
        return torch.zeros(size, device=device, dtype=torch.bool)
    if not isinstance(value, torch.Tensor) or value.dtype != torch.bool or value.shape != (size,) or value.device != device:
        raise ValueError(f"{name} must be a boolean tensor of shape ({size},) on the embedding device.")
    return value


def _state(embedding, pids, category_ids, memory, excluded_identities, excluded_modalities):
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2 or not embedding.is_floating_point() or min(embedding.shape) < 1:
        raise ValueError("embedding must be a nonempty floating-point B-by-D tensor.")
    _finite("embedding", embedding)
    batch_size, dimension = embedding.shape
    state = {}
    for name in ("global_prototypes", "modality_prototypes", "part_prototypes", "global_valid", "modality_valid", "part_valid", "identity_categories", "modality_pairs", "pair_lookup"):
        value = getattr(memory, name)
        if not isinstance(value, torch.Tensor) or value.device != embedding.device:
            raise ValueError(f"memory.{name} must be a tensor on the embedding device.")
        state[name] = value.detach()
    global_prototypes = state["global_prototypes"]
    if global_prototypes.ndim != 2 or global_prototypes.shape[1] != dimension or global_prototypes.shape[0] < 1:
        raise ValueError("Memory global prototypes must have shape N-by-embedding_dim.")
    identities = global_prototypes.shape[0]
    parts = state["part_prototypes"]
    modal = state["modality_prototypes"]
    if parts.ndim != 3 or parts.shape[0] != identities or parts.shape[2] != dimension or parts.shape[1] < 1:
        raise ValueError("Memory part prototypes have inconsistent dimensions.")
    if modal.ndim != 2 or modal.shape[1] != dimension:
        raise ValueError("Memory modality prototypes have inconsistent dimensions.")
    for name, shape in (("global_valid", (identities,)), ("modality_valid", (modal.shape[0],)), ("part_valid", parts.shape[:2])):
        if state[name].shape != shape or state[name].dtype != torch.bool:
            raise ValueError(f"memory.{name} has an invalid shape or dtype.")
    if state["identity_categories"].shape != (identities,) or state["identity_categories"].dtype not in _INTEGER_DTYPES:
        raise ValueError("Memory identity categories must be N integer labels.")
    if state["modality_pairs"].shape != (modal.shape[0], 2) or state["modality_pairs"].dtype not in _INTEGER_DTYPES:
        raise ValueError("Memory modality_pairs must contain P integer (pid, modality) pairs.")
    lookup = state["pair_lookup"]
    if lookup.ndim != 2 or lookup.shape[0] != identities or lookup.dtype not in _INTEGER_DTYPES:
        raise ValueError("Memory pair_lookup must have shape N-by-M and integer dtype.")
    for name in ("global_prototypes", "modality_prototypes", "part_prototypes"):
        if not state[name].is_floating_point():
            raise ValueError(f"memory.{name} must have floating-point dtype.")
        _finite(f"memory.{name}", state[name])
        state[name] = state[name].float()
    for name, labels in (("pids", pids), ("category_ids", category_ids)):
        if not isinstance(labels, torch.Tensor) or labels.shape != (batch_size,) or labels.dtype not in _INTEGER_DTYPES or labels.device != embedding.device:
            raise ValueError(f"{name} must contain B integer labels on the embedding device.")
        if bool((labels < 0).any()):
            raise ValueError(f"{name} cannot contain negative training labels.")
    if bool((pids >= identities).any()):
        raise ValueError("pids must be valid memory identity row indices.")
    if not torch.equal(category_ids.long(), state["identity_categories"][pids.long()].long()):
        raise ValueError("category_ids disagree with memory identity categories for the supplied pids.")
    excluded = _mask("excluded_identities", excluded_identities, identities, embedding.device)
    excluded_modal = _mask("excluded_modalities", excluded_modalities, lookup.shape[1], embedding.device)
    state["allowed"] = ~excluded
    state["aggregates_blocked"] = bool(excluded_modal.any())
    return state


def _context(device):
    return torch.autocast(device_type=device.type, enabled=False) if device.type in {"cpu", "cuda"} else nullcontext()


def _select(scores, mask, count):
    indices = torch.full((scores.shape[0], count), -1, dtype=torch.long, device=scores.device)
    take = min(count, scores.shape[1])
    if take:
        order = scores.masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :take]
        indices[:, :take] = order.masked_fill(~mask.gather(1, order), -1)
    return indices


def _mine(embedding, pids, category_ids, state, same_count, cross_count=0, require_parts=False):
    with torch.no_grad():
        query = F.normalize(embedding.detach().float(), dim=-1)
        prototypes = F.normalize(state["global_prototypes"], dim=-1)
        scores = query @ prototypes.T
        candidates = state["global_valid"] & state["allowed"]
        if require_parts:
            candidates = candidates & state["part_valid"].any(dim=1)
        if state["aggregates_blocked"]:
            candidates = torch.zeros_like(candidates)
        eligible = candidates[None, :].expand(scores.shape).clone()
        eligible.scatter_(1, pids.long()[:, None], False)
        eligible &= state["allowed"][pids.long(), None]
        same = category_ids[:, None].eq(state["identity_categories"][None, :])
        same_indices = _select(scores, eligible & same, same_count)
        cross_indices = _select(scores, eligible & ~same, cross_count)
        return torch.cat((same_indices, cross_indices), dim=1)


def compute_memory_cue_loss(
    parts, reliability_logits, pids, category_ids, embedding, memory, *,
    hard_negatives=4, matching_temperature=0.1, target_temperature=0.1,
    weight_temperature=1.0, visible_mask=None, excluded_identities=None,
    excluded_modalities=None,
) -> dict[str, Any]:
    """Use historical part sets to supervise the current reliability prediction.

    Own valid part prototypes are the positive set. Same-category hard-negative
    identities are mined with fused z/global-prototype cosine, then *all* their
    valid parts form one negative set, with no slot-to-slot semantic alignment.
    Each set's LogSumExp is normalized by its actual number of valid parts.
    Missing supervision is marked per anchor for caller-controlled batch fallback.

    Any excluded modality conservatively disables every aggregated global/part
    prototype, so this objective skips the whole batch. This is a guard for a
    future interface, not a claim of modality-isolated aggregate memory.
    """
    hard_negatives = _count("hard_negatives", hard_negatives)
    matching_temperature = _temperature("matching_temperature", matching_temperature)
    target_temperature = _temperature("target_temperature", target_temperature)
    weight_temperature = _temperature("weight_temperature", weight_temperature)
    state = _state(embedding, pids, category_ids, memory, excluded_identities, excluded_modalities)
    batch_size, dimension = embedding.shape
    part_count = state["part_prototypes"].shape[1]
    if not isinstance(parts, torch.Tensor) or parts.shape != (batch_size, part_count, dimension) or not parts.is_floating_point() or parts.device != embedding.device:
        raise ValueError("parts must match the memory's B-by-K-by-D shape and device.")
    if not isinstance(reliability_logits, torch.Tensor) or reliability_logits.shape != (batch_size, part_count) or not reliability_logits.is_floating_point() or reliability_logits.device != embedding.device:
        raise ValueError("reliability_logits must be B-by-K floats on the embedding device.")
    _finite("parts", parts)
    _finite("reliability_logits", reliability_logits)
    if visible_mask is None:
        visible = torch.ones_like(reliability_logits, dtype=torch.bool)
    elif not isinstance(visible_mask, torch.Tensor) or visible_mask.shape != reliability_logits.shape or visible_mask.dtype != torch.bool or visible_mask.device != embedding.device:
        raise ValueError("visible_mask must be a B-by-K boolean tensor on the embedding device.")
    else:
        visible = visible_mask
    with _context(embedding.device):
        with torch.no_grad():
            indices = _mine(embedding, pids, category_ids, state, hard_negatives, require_parts=True)
            positive_visible = state["part_valid"][pids.long()] & state["allowed"][pids.long(), None]
            if state["aggregates_blocked"]:
                positive_visible = torch.zeros_like(positive_visible)
            negative_visible = state["part_valid"][indices.clamp_min(0)] & indices.ge(0)[:, :, None]
            negative_visible = negative_visible.reshape(batch_size, hard_negatives * part_count)
            valid = visible.sum(dim=1).ge(2) & positive_visible.any(dim=1) & negative_visible.any(dim=1)
            rows = valid.nonzero(as_tuple=False).flatten()
            targets = torch.zeros_like(reliability_logits, dtype=torch.float32)
            deltas = torch.zeros_like(targets)
            if rows.numel():
                normalized_parts = F.normalize(parts.detach().float(), dim=-1)
                prototypes = F.normalize(state["part_prototypes"], dim=-1)
                positives = prototypes[pids.long()]
                negatives = prototypes[indices.clamp_min(0)].reshape(batch_size, hard_negatives * part_count, dimension)
                positive_match = _soft_match(normalized_parts[valid], positives[valid], positive_visible[valid], matching_temperature)
                negative_match = _soft_match(normalized_parts[valid], negatives[valid], negative_visible[valid], matching_temperature)
                delta = (positive_match - negative_match).masked_fill(~visible[valid], 0.0)
                _finite("memory Cue deltas", delta)
                deltas[valid] = delta
                target_logits = delta.masked_fill(~visible[valid], -torch.inf)
                target_logits = (target_logits - target_logits.max(dim=1, keepdim=True).values) / target_temperature
                targets[valid] = target_logits.softmax(dim=1)
                _finite("memory Cue targets", targets)
        per_anchor_loss = reliability_logits[:, 0].float() * 0.0
        if rows.numel():
            prediction = reliability_logits[valid].float().masked_fill(~visible[valid], -torch.inf)
            prediction = (prediction - prediction.max(dim=1, keepdim=True).values) / weight_temperature
            log_prediction = prediction.log_softmax(dim=1).masked_fill(~visible[valid], 0.0)
            losses = F.kl_div(log_prediction, targets[valid], reduction="none").sum(dim=1)
            per_anchor_loss = per_anchor_loss.index_copy(0, rows, losses)
        cue_loss = per_anchor_loss[valid].mean() if rows.numel() else per_anchor_loss.sum()
        _finite("memory Cue loss", cue_loss)
    return dict(cue_loss=cue_loss, per_anchor_loss=per_anchor_loss, valid_mask=valid,
                valid_anchors=int(rows.numel()), valid_parts=int(visible[valid].sum()),
                targets=targets, deltas=deltas, negative_identity_indices=indices)


def compute_memory_contrastive_loss(
    embedding, pids, category_ids, memory, *, hard_negatives=4,
    cross_category_negatives=2, temperature=0.07, excluded_identities=None,
    excluded_modalities=None,
) -> dict[str, Any]:
    """Multi-positive prototype contrast: real modalities first, global fallback.

    A valid observed modality prototype is one positive. The global own-identity
    prototype is used only when there are no modal positives, avoiding duplicate
    RGB-only positives. Each negative identity contributes its global prototype
    exactly once. Same/cross-category candidate sets are disjoint and omit self.

    Any excluded modality makes aggregate negative prototypes unsafe, so all
    anchors are conservatively skipped, rather than pretending that aggregate
    memory has been separated by modality. No prototype receives gradients.
    """
    hard_negatives = _count("hard_negatives", hard_negatives)
    cross_category_negatives = _count("cross_category_negatives", cross_category_negatives)
    temperature = _temperature("temperature", temperature)
    state = _state(embedding, pids, category_ids, memory, excluded_identities, excluded_modalities)
    batch_size = embedding.shape[0]
    with _context(embedding.device):
        with torch.no_grad():
            indices = _mine(embedding, pids, category_ids, state, hard_negatives, cross_category_negatives)
            modal_positive = pids[:, None].eq(state["modality_pairs"][None, :, 0]) & state["modality_valid"][None, :]
            modal_positive &= state["allowed"][pids.long(), None]
            global_positive = ~modal_positive.any(dim=1) & state["global_valid"][pids.long()] & state["allowed"][pids.long()]
            if state["aggregates_blocked"]:
                modal_positive = torch.zeros_like(modal_positive)
                global_positive = torch.zeros_like(global_positive)
            positive_counts = modal_positive.sum(dim=1) + global_positive.long()
            same_counts = indices[:, :hard_negatives].ge(0).sum(dim=1)
            cross_counts = indices[:, hard_negatives:].ge(0).sum(dim=1)
            valid = positive_counts.gt(0) & (same_counts + cross_counts).gt(0)
            rows = valid.nonzero(as_tuple=False).flatten()
            global_prototypes = F.normalize(state["global_prototypes"], dim=-1)
            modal_prototypes = F.normalize(state["modality_prototypes"], dim=-1)
        per_anchor_loss = embedding[:, 0].float() * 0.0
        if rows.numel():
            query = F.normalize(embedding.float(), dim=-1)
            global_scores = query @ global_prototypes.T
            modal_scores = query @ modal_prototypes.T
            own_global_scores = global_scores.gather(1, pids.long()[:, None])
            positive_scores = torch.cat((modal_scores.masked_fill(~modal_positive, -torch.inf),
                                         own_global_scores.masked_fill(~global_positive[:, None], -torch.inf)), dim=1)[valid]
            negative_scores = global_scores.gather(1, indices.clamp_min(0)).masked_fill(indices.lt(0), -torch.inf)[valid]
            all_scores = torch.cat((positive_scores, negative_scores), dim=1)
            shift = all_scores.max(dim=1, keepdim=True).values.detach()
            log_all = torch.logsumexp((all_scores - shift) / temperature, dim=1)
            log_positive = torch.logsumexp((positive_scores - shift) / temperature, dim=1)
            per_anchor_loss = per_anchor_loss.index_copy(0, rows, log_all - log_positive)
        mem_loss = per_anchor_loss[valid].mean() if rows.numel() else per_anchor_loss.sum()
        _finite("memory contrastive loss", mem_loss)
    return dict(mem_loss=mem_loss, per_anchor_loss=per_anchor_loss, valid_mask=valid,
                valid_anchors=int(rows.numel()), positive_counts=positive_counts,
                same_category_negative_counts=same_counts, cross_category_negative_counts=cross_counts,
                negative_identity_indices=indices)

"""Basic, protocol-aware retrieval for the shared CLIP baseline.

Metrics use fractions in [0, 1], cosine similarity and stable gallery order for
ties. Feature matrices are normalized on the CPU and scored in query chunks;
there is no full query-by-gallery GPU allocation or target-time model update.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import islice
import json
import operator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from datasets.unified.schema import (SampleRecord, excluded_match,
    validate_retrieval_protocol, validate_temporal_records, validate_camera_records)


def _positive_integer(value, name: str) -> int:
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _features(value, expected_rows: int, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        features = value.detach().to(device="cpu", dtype=torch.float32)
    else:
        features = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if features.ndim != 2 or features.shape[0] != expected_rows or features.shape[1] == 0:
        raise ValueError(f"{name} must have shape ({expected_rows}, embedding_dim), got {tuple(features.shape)}")
    if not torch.isfinite(features).all():
        raise ValueError(f"{name} contains nonfinite values")
    return F.normalize(features, p=2, dim=1)


def evaluate_retrieval(
    query_features,
    gallery_features,
    query_records: Sequence[SampleRecord],
    gallery_records: Sequence[SampleRecord],
    protocol: Mapping[str, Any],
    *,
    max_rank: int = 50,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Calculate CMC, mAP and mINP after the manifest's exact exclusions.

    ``max_rank`` limits the returned CMC array. Rank1/5/10 still describe their
    named ranks, even when ``max_rank`` is lower. Queries without a legal
    positive are skipped and counted. An empty query set returns zero metrics;
    an empty gallery or malformed features raises a ValueError.

    AP averages precision at every positive; INP is the positive count divided
    by the rank of the last positive. Neither metric is truncated at max_rank.
    """
    max_rank = _positive_integer(max_rank, "max_rank")
    chunk_size = _positive_integer(chunk_size, "chunk_size")
    queries, gallery = list(query_records), list(gallery_records)
    if not gallery:
        raise ValueError("gallery_records must not be empty")
    query_features = _features(query_features, len(queries), "query_features")
    gallery_features = _features(gallery_features, len(gallery), "gallery_features")
    if query_features.shape[1] != gallery_features.shape[1]:
        raise ValueError("Query and gallery embedding dimensions do not match")
    # Normalize protocol tuples to JSON arrays and reject unserializable values.
    protocol_copy = validate_retrieval_protocol(json.loads(json.dumps(dict(protocol))))
    validate_temporal_records(queries + gallery, protocol_copy)
    validate_camera_records(queries + gallery, protocol_copy)
    filtering = protocol_copy.get("filter", "self")
    by_identity, by_sample, by_group = defaultdict(list), defaultdict(list), defaultdict(list)
    by_camera = defaultdict(list)
    identity_labels = {}
    gallery_labels = []
    for index, record in enumerate(gallery):
        by_identity[record.identity_key].append(index)
        by_sample[record.sample_id].append(index)
        if filtering == "same_camera":
            by_camera[(record.dataset, record.camera_id)].append(index)
        if record.group_id is not None:
            by_group[record.group_id].append(index)
        if record.identity_key not in identity_labels:
            identity_labels[record.identity_key] = len(identity_labels)
        gallery_labels.append(identity_labels[record.identity_key])
    gallery_labels = np.asarray(gallery_labels, dtype=np.int64)
    rank_count = min(max_rank, len(gallery))
    cmc_counts = np.zeros(rank_count, dtype=np.float64)
    rank_hits = {1: 0, 5: 0, 10: 0}
    sum_ap, sum_inp, valid = 0.0, 0.0, 0
    for start in range(0, len(queries), chunk_size):
        scores = query_features[start:start + chunk_size] @ gallery_features.T
        orders = torch.argsort(scores, dim=1, descending=True, stable=True).numpy()
        for offset, query in enumerate(queries[start:start + chunk_size]):
            # Index only potentially excluded records, while delegating the
            # decision to the same predicate used by manifest validation.
            candidates = set(by_sample.get(query.sample_id, ()))
            if filtering == "same_camera":
                candidates.update(by_camera.get((query.dataset, query.camera_id), ()))
            elif filtering == "self_and_group" and query.group_id is not None:
                candidates.update(by_group.get(query.group_id, ()))
            elif filtering in {"same_identity_same_camera", "same_identity_same_scene", "same_identity_time_window"}:
                candidates.update(by_identity.get(query.identity_key, ()))
            # With validated cameras these indexes exactly encode self OR
            # same-camera exclusion, avoiding a gallery-sized Python predicate loop.
            excluded = candidates if filtering == "same_camera" else {
                index for index in candidates if excluded_match(query, gallery[index], protocol_copy)}
            positives = by_identity.get(query.identity_key, ())
            if not any(index not in excluded for index in positives):
                continue
            order = orders[offset]
            if excluded:
                order = order[~np.isin(order, np.fromiter(excluded, dtype=np.int64))]
            identity_label = identity_labels[query.identity_key]
            positive_ranks = np.flatnonzero(gallery_labels[order] == identity_label) + 1
            # Validity was checked before ranking; keep an explicit invariant.
            if len(positive_ranks) == 0:
                raise RuntimeError("A retrieval query lost all positives during ranking")
            first_rank = int(positive_ranks[0])
            if first_rank <= rank_count:
                cmc_counts[first_rank - 1:] += 1.0
            for rank in rank_hits:
                rank_hits[rank] += int(first_rank <= rank)
            sum_ap += float((np.arange(1, len(positive_ranks) + 1) / positive_ranks).mean())
            sum_inp += float(len(positive_ranks) / positive_ranks[-1])
            valid += 1
    denominator = valid or 1
    result = {
        "Rank1": float(rank_hits[1] / denominator),
        "Rank5": float(rank_hits[5] / denominator),
        "Rank10": float(rank_hits[10] / denominator),
        "mAP": float(sum_ap / denominator),
        "mINP": float(sum_inp / denominator),
        "num_query": len(queries), "num_gallery": len(gallery),
        "valid_queries": valid, "skipped_queries": len(queries) - valid,
        "skipped_query_reasons": {"no_legal_positive": len(queries) - valid},
        "metric_scale": "fraction", "similarity": "cosine",
        "tie_break": "original_gallery_order", "max_rank": rank_count,
        "cmc": (cmc_counts / denominator).tolist(), "protocol": protocol_copy,
    }
    if protocol_copy.get("official_temporal_filter_pending"):
        result["evaluation_note"] = (
            "Custom retrieval only: official ATRW temporal-neighbor filtering is pending."
        )
    return result


def extract_features(
    model: torch.nn.Module,
    loader,
    device,
    *,
    max_batches: int | None = None,
) -> tuple[torch.Tensor, list[SampleRecord]]:
    """Extract ordered ``model(images)['embedding']`` tensors on the CPU.

    The caller places the model on ``device``. No optimizer, memory bank, BN
    update or gradient operation is performed. Every module's original train/
    eval flag is restored, including mixed-mode models and failed forwards.
    """
    if max_batches is not None:
        try:
            max_batches = operator.index(max_batches)
        except TypeError as error:
            raise ValueError("max_batches must be a nonnegative integer or None") from error
        if max_batches < 0:
            raise ValueError("max_batches must be a nonnegative integer or None")
    original_modes = [(module, module.training) for module in model.modules()]
    features, records = [], []
    dimension = None
    try:
        model.eval()
        batches = loader if max_batches is None else islice(loader, max_batches)
        with torch.no_grad():
            for batch in batches:
                if not isinstance(batch, Mapping) or "images" not in batch or "records" not in batch:
                    raise ValueError("Feature extraction expects batches with images and records")
                images = batch["images"]
                if not isinstance(images, torch.Tensor):
                    raise TypeError("Batch images must be a Tensor")
                batch_records = list(batch["records"])
                if images.shape[0] != len(batch_records):
                    raise ValueError("Image/record count mismatch during feature extraction")
                output = model(images.to(device, non_blocking=True))
                if not isinstance(output, Mapping) or not isinstance(output.get("embedding"), torch.Tensor):
                    raise TypeError("Model output must contain a Tensor under 'embedding'")
                embedding = output["embedding"]
                if embedding.ndim != 2 or embedding.shape[0] != len(batch_records) or embedding.shape[1] == 0:
                    raise ValueError("Model embedding must be a nonempty-dimensional B-by-D Tensor")
                if dimension is not None and embedding.shape[1] != dimension:
                    raise ValueError("Model embedding dimensions changed between batches")
                dimension = embedding.shape[1]
                if not torch.isfinite(embedding).all():
                    raise ValueError("Model produced nonfinite embeddings")
                features.append(embedding.detach().to(device="cpu", dtype=torch.float32))
                records.extend(batch_records)
    finally:
        for module, original_training in original_modes:
            module.training = original_training
    if not features:
        return torch.empty((0, 0), dtype=torch.float32), records
    return torch.cat(features, dim=0), records


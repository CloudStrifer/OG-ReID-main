"""Training-only category/modality identity prototypes, updated without gradients.

The caller updates this bank only after a successful source-training optimizer
step. This module neither reads datasets nor admits unregistered identity/modal
combinations. It is not needed by retrieval-time image forward passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from typing import Any

import torch
from torch import distributed as dist
from torch import nn


_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
_PROTOTYPES = ("global_prototypes", "modality_prototypes", "part_prototypes")
_METADATA = ("identity_categories", "identity_domains", "modality_pairs", "pair_lookup")


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _integer_data(value: Any, name: str, ndim: int) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"{name} must contain integers") from error
    if tensor.ndim != ndim or tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{name} must be a rank-{ndim} integer tensor/sequence")
    return tensor.detach().to(device="cpu", dtype=torch.long).clone()


class StructuredEvidenceMemory(nn.Module):
    """Sparse identity/modality EMA prototypes with a strict, portable state.

    Global and modality prototypes use the fused retrieval embedding; six local
    slots use corresponding part-query features. Input rows are averaged before
    normalization and each identity/pair/part is updated once per optimizer step.
    Means and norms accumulate in float64; stored prototypes always remain FP32.
    Counts are the observations supporting successfully written group means.
    Zero-norm means or cancelling EMA candidates leave prototypes/counts intact.

    Distributed updates concatenate detached rows in rank order, allowing zero
    or unequal per-rank batch sizes. All ranks must call a synchronized update.
    """

    def __init__(
        self,
        num_identities: int,
        feature_dim: int,
        identity_categories: Sequence[int] | torch.Tensor,
        identity_modality_pairs: Sequence[Sequence[int]] | torch.Tensor,
        *,
        num_modalities: int | None = None,
        num_parts: int = 6,
        momentum: float = 0.9,
        identity_domains: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_identities = _positive_integer(num_identities, "num_identities")
        self.feature_dim = _positive_integer(feature_dim, "feature_dim")
        self.num_parts = _positive_integer(num_parts, "num_parts")
        if isinstance(momentum, bool) or not isinstance(momentum, (int, float)):
            raise ValueError("momentum must be finite and in [0, 1)")
        self.momentum = float(momentum)
        if not math.isfinite(self.momentum) or not 0 <= self.momentum < 1:
            raise ValueError("momentum must be finite and in [0, 1)")
        categories = _integer_data(identity_categories, "identity_categories", 1)
        if categories.shape != (self.num_identities,) or (categories < 0).any().item():
            raise ValueError("identity_categories must give one nonnegative category per identity")
        if identity_domains is None:
            domains = torch.full((self.num_identities,), -1, dtype=torch.long)
        else:
            domains = _integer_data(identity_domains, "identity_domains", 1)
            if domains.shape != (self.num_identities,) or (domains < -1).any().item():
                raise ValueError("identity_domains must give one domain >=-1 per identity")
        if isinstance(identity_modality_pairs, (list, tuple)) and not identity_modality_pairs:
            pairs = torch.empty(0, 2, dtype=torch.long)
        else:
            pairs = _integer_data(identity_modality_pairs, "identity_modality_pairs", 2)
        if pairs.shape[1] != 2:
            raise ValueError("identity_modality_pairs must have shape [P, 2]")
        if pairs.numel() and ((pairs[:, 0] < 0).any().item()
                              or (pairs[:, 0] >= self.num_identities).any().item()
                              or (pairs[:, 1] < 0).any().item()):
            raise ValueError("identity_modality_pairs contains an invalid identity or modality")
        pair_values = [tuple(pair) for pair in pairs.tolist()]
        if len(set(pair_values)) != len(pair_values):
            raise ValueError("identity_modality_pairs must not contain duplicate pairs")
        if num_modalities is None:
            if not pair_values:
                raise ValueError("num_modalities is required when no modality pairs exist")
            num_modalities = max(pair[1] for pair in pair_values) + 1
        self.num_modalities = _positive_integer(num_modalities, "num_modalities")
        if pair_values and max(pair[1] for pair in pair_values) >= self.num_modalities:
            raise ValueError("A registered modality is outside num_modalities")
        pairs = torch.tensor(sorted(pair_values), dtype=torch.long).reshape(-1, 2)
        lookup = torch.full((self.num_identities, self.num_modalities), -1, dtype=torch.long)
        if len(pairs):
            lookup[pairs[:, 0], pairs[:, 1]] = torch.arange(len(pairs))
        self.register_buffer("global_prototypes", torch.zeros(self.num_identities, self.feature_dim, dtype=torch.float32))
        self.register_buffer("modality_prototypes", torch.zeros(len(pairs), self.feature_dim, dtype=torch.float32))
        self.register_buffer("part_prototypes", torch.zeros(self.num_identities, self.num_parts, self.feature_dim, dtype=torch.float32))
        self.register_buffer("global_valid", torch.zeros(self.num_identities, dtype=torch.bool))
        self.register_buffer("modality_valid", torch.zeros(len(pairs), dtype=torch.bool))
        self.register_buffer("part_valid", torch.zeros(self.num_identities, self.num_parts, dtype=torch.bool))
        self.register_buffer("identity_categories", categories)
        self.register_buffer("identity_domains", domains)
        self.register_buffer("modality_pairs", pairs)
        self.register_buffer("pair_lookup", lookup)
        self.register_buffer("global_counts", torch.zeros(self.num_identities, dtype=torch.long))
        self.register_buffer("modality_counts", torch.zeros(len(pairs), dtype=torch.long))
        self.register_buffer("part_counts", torch.zeros(self.num_identities, self.num_parts, dtype=torch.long))
        self.register_buffer("update_steps", torch.zeros((), dtype=torch.long))
        self._metadata_reference = {name: getattr(self, name).clone() for name in _METADATA}
        signature = {**self.get_extra_state(), **{name: value.tolist() for name, value in self._metadata_reference.items()}}
        self._metadata_digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).digest()

    def _apply(self, function, recurse=True):
        previous = {name: self._buffers[name] for name in _PROTOTYPES}
        super()._apply(function, recurse=recurse)
        # AMP/module dtype conversions must not reduce accumulated bank precision.
        for name in _PROTOTYPES:
            self._buffers[name] = previous[name].to(device=self._buffers[name].device, dtype=torch.float32)
        return self

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "version": 1, "num_identities": self.num_identities, "feature_dim": self.feature_dim,
            "num_parts": self.num_parts, "num_modalities": self.num_modalities, "momentum": self.momentum,
        }

    def set_extra_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or dict(state) != self.get_extra_state():
            raise ValueError("Memory checkpoint architecture/momentum differs from its constructor configuration")

    def validate_state_dict(self, state_dict: Mapping[str, Any]) -> dict[str, int]:
        """Reject partial, corrupted, or differently configured memory states."""
        if not isinstance(state_dict, Mapping):
            raise ValueError("Memory state_dict must be a mapping")
        expected = super().state_dict()
        missing, unexpected = sorted(set(expected) - set(state_dict)), sorted(set(state_dict) - set(expected))
        if missing or unexpected:
            raise ValueError(f"Memory state keys differ: missing={missing}, unexpected={unexpected}")
        self.set_extra_state(state_dict["_extra_state"])
        for name, reference in expected.items():
            if name == "_extra_state":
                continue
            value = state_dict[name]
            if not isinstance(value, torch.Tensor) or value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError(f"Memory state {name} has a different shape or dtype")
            if value.is_floating_point() and not torch.isfinite(value).all().item():
                raise ValueError(f"Memory state {name} contains nonfinite values")
        for name, reference in self._metadata_reference.items():
            if not torch.equal(state_dict[name].detach().cpu(), reference):
                raise ValueError(f"Memory checkpoint {name} differs from configured identity metadata")
        if state_dict["update_steps"].item() < 0:
            raise ValueError("Memory update_steps must be nonnegative")
        for prefix in ("global", "modality", "part"):
            counts, valid = state_dict[f"{prefix}_counts"], state_dict[f"{prefix}_valid"]
            prototype = state_dict[f"{prefix}_prototypes"]
            if (counts < 0).any().item() or not torch.equal(counts > 0, valid):
                raise ValueError(f"Memory {prefix} counts and validity disagree")
            if valid.any().item():
                norms = prototype[valid].double().norm(dim=-1)
                if not torch.allclose(norms, torch.ones_like(norms), rtol=1e-4, atol=1e-5):
                    raise ValueError(f"Memory {prefix} valid prototypes must have unit norm")
            if (~valid).any().item() and torch.count_nonzero(prototype[~valid]).item():
                raise ValueError(f"Memory {prefix} invalid prototypes must remain zero")
        return {"validated_keys": len(expected)}

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict or assign:
            raise ValueError("Memory states require strict=True and copy-based assign=False")
        self.validate_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=True, assign=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Also protect loading when this bank is a child of a larger nn.Module.
        local = {key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)}
        try:
            self.validate_state_dict(local)
        except (ValueError, TypeError, RuntimeError) as error:
            error_msgs.append(f"{prefix}memory validation failed: {error}")
            return
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _validate_inputs(self, embedding, parts, pids, modality_ids, category_ids):
        if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 2
                or embedding.shape[1] != self.feature_dim or not embedding.is_floating_point()):
            raise ValueError("embedding must be floating-point [B, feature_dim]")
        batch_size = embedding.shape[0]
        if (not isinstance(parts, torch.Tensor) or not parts.is_floating_point()
                or tuple(parts.shape) != (batch_size, self.num_parts, self.feature_dim)):
            raise ValueError("parts must be floating-point [B, num_parts, feature_dim]")
        for name, value in (("embedding", embedding), ("parts", parts)):
            if not torch.isfinite(value).all().item():
                raise ValueError(f"{name} must contain only finite values")
        device = self.global_prototypes.device
        checked_labels = []
        for name, value in (("pids", pids), ("modality_ids", modality_ids)):
            if (not isinstance(value, torch.Tensor) or value.dtype not in _INTEGER_DTYPES
                    or tuple(value.shape) != (batch_size,)):
                raise ValueError(f"{name} must be an integer [B] tensor")
            checked_labels.append(value.detach().to(device=device, dtype=torch.long))
        pids, modality_ids = checked_labels
        if ((pids < 0).any().item() or (pids >= self.num_identities).any().item()
                or (modality_ids < 0).any().item() or (modality_ids >= self.num_modalities).any().item()):
            raise ValueError("Memory update contains an identity/modality outside registered label ranges")
        if (self.pair_lookup[pids, modality_ids] < 0).any().item():
            raise ValueError("Memory update contains an unregistered identity-modality pair")
        if category_ids is not None:
            if (not isinstance(category_ids, torch.Tensor) or category_ids.dtype not in _INTEGER_DTYPES
                    or tuple(category_ids.shape) != (batch_size,)):
                raise ValueError("category_ids must be an integer [B] tensor")
            categories = category_ids.detach().to(device=device, dtype=torch.long)
            if not torch.equal(categories, self.identity_categories[pids]):
                raise ValueError("Memory update categories disagree with identity metadata")
        embedding = embedding.detach().to(device=device, dtype=torch.float32)
        parts = parts.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(embedding).all().item() or not torch.isfinite(parts).all().item():
            raise ValueError("Memory observations must remain finite when stored as float32")
        return embedding, parts, pids, modality_ids

    def _synchronized_rows(self, rows, local_error):
        world_size = dist.get_world_size()
        device = self.global_prototypes.device
        # Fixed-size metadata/error preflight prevents shape mismatches or one
        # locally rejected rank from leaving peers blocked in a data collective.
        preflight = torch.tensor([int(local_error is not None), *self._metadata_digest], dtype=torch.uint8, device=device)
        checks = [torch.empty_like(preflight) for _ in range(world_size)]
        dist.all_gather(checks, preflight)
        if any(check[0].item() for check in checks):
            raise ValueError(local_error or "Another rank supplied an invalid memory update")
        if any(not torch.equal(check[1:], preflight[1:]) for check in checks):
            raise ValueError("Distributed memory structures/categories/domains/pairs/momentum differ across ranks")
        size = torch.tensor([rows[0].shape[0]], dtype=torch.long, device=device)
        sizes = [torch.empty_like(size) for _ in range(world_size)]
        dist.all_gather(sizes, size)
        lengths = [int(value.item()) for value in sizes]
        maximum = max(lengths)
        if maximum == 0:
            return rows, world_size
        gathered_rows = []
        for value in rows:
            padded = torch.zeros((maximum, *value.shape[1:]), dtype=value.dtype, device=device)
            padded[:value.shape[0]].copy_(value)
            gathered = [torch.empty_like(padded) for _ in range(world_size)]
            dist.all_gather(gathered, padded)
            gathered_rows.append(torch.cat([tensor[:length] for tensor, length in zip(gathered, lengths)], dim=0))
        return tuple(gathered_rows), world_size

    @staticmethod
    def _normalized(value):
        value = value.double()
        norm = value.norm(dim=-1, keepdim=True)
        valid = norm.squeeze(-1) > 0
        return (value / norm.clamp_min(torch.finfo(torch.float64).tiny)).float(), valid

    def _write(self, prefix: str, index: int, mean: torch.Tensor, count: int) -> tuple[int, int]:
        normalized, valid = self._normalized(mean)
        prototypes = getattr(self, f"{prefix}_prototypes")
        seen = getattr(self, f"{prefix}_valid")
        counts = getattr(self, f"{prefix}_counts")
        previous = prototypes[index]
        candidate = torch.where(seen[index].unsqueeze(-1),
                                self.momentum * previous + (1 - self.momentum) * normalized,
                                normalized)
        candidate, candidate_valid = self._normalized(candidate)
        valid = valid & candidate_valid
        if prefix == "part":
            prototypes[index, valid] = candidate[valid]
            seen[index, valid] = True
            counts[index, valid] += count
            written = int(valid.sum().item())
            return written, self.num_parts - written
        if valid.item():
            prototypes[index].copy_(candidate)
            seen[index] = True
            counts[index] += count
            return 1, 0
        return 0, 1

    @torch.no_grad()
    def update(self, embedding, parts, pids, modality_ids, *, category_ids=None, synchronize=True) -> dict[str, int]:
        """Update after a successful source optimizer step; inputs are detached."""
        if not isinstance(synchronize, bool):
            raise ValueError("synchronize must be a boolean")
        distributed = synchronize and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        rows, local_error = None, None
        try:
            rows = self._validate_inputs(embedding, parts, pids, modality_ids, category_ids)
        except (ValueError, TypeError, RuntimeError) as error:
            local_error = str(error)
        if distributed:
            rows, world_size = self._synchronized_rows(rows, local_error)
        else:
            if local_error is not None:
                raise ValueError(local_error)
            world_size = 1
        embedding, parts, pids, modality_ids = rows
        result = {
            "observations": len(pids), "world_size": world_size,
            "updated_global": 0, "updated_modality": 0, "updated_parts": 0,
            "skipped_zero_global": 0, "skipped_zero_modality": 0, "skipped_zero_parts": 0,
        }
        if len(pids):
            for identity in pids.unique(sorted=True).tolist():
                selected = pids == identity
                count = int(selected.sum().item())
                written, skipped = self._write("global", identity, embedding[selected].double().mean(dim=0), count)
                result["updated_global"] += written
                result["skipped_zero_global"] += skipped
                written, skipped = self._write("part", identity, parts[selected].double().mean(dim=0), count)
                result["updated_parts"] += written
                result["skipped_zero_parts"] += skipped
            pairs = self.pair_lookup[pids, modality_ids]
            for pair in pairs.unique(sorted=True).tolist():
                selected = pairs == pair
                written, skipped = self._write("modality", pair, embedding[selected].double().mean(dim=0), int(selected.sum().item()))
                result["updated_modality"] += written
                result["skipped_zero_modality"] += skipped
            self.update_steps.add_(1)
        result.update({
            "update_steps": int(self.update_steps.item()),
            "global_valid": int(self.global_valid.sum().item()),
            "modality_valid": int(self.modality_valid.sum().item()),
            "part_valid": int(self.part_valid.sum().item()),
        })
        return result

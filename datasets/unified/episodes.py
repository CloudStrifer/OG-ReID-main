"""Real source-data factor-held-out episodes, independent of legacy meta loaders."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import copy
import hashlib
import math
import random
from typing import Any

from .schema import SampleRecord


_FACTORS = ("category", "modality", "domain")


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _observation(record: SampleRecord) -> tuple[str, str, str]:
    # Augmentations of one source image do not create new real observations;
    # observed spectral images remain distinct even when their capture ID agrees.
    source = record.source_image_id or record.sample_id or record.path
    return record.dataset, record.modality, str(source)


def _capture(record: SampleRecord) -> tuple[str, str]:
    source = record.group_id or record.source_image_id or record.sample_id or record.path
    return record.dataset, str(source)


@dataclass
class _Candidate:
    factor: str
    heldout_value: str
    context: dict[str, Any]
    inner: dict[str, list[int]]
    heldout: dict[str, list[int]]
    shared: tuple[str, ...] = ()
    # Optional per-identity draw weights; empty means a uniform sample.
    weights: dict[str, float] = field(default_factory=dict)

    def description(self):
        return {
            "factor": self.factor, "heldout_value": self.heldout_value,
            "context": copy.deepcopy(self.context),
            "inner_identities": len(self.inner), "heldout_identities": len(self.heldout),
            "shared_identities": len(self.shared),
            "weighted_identities": len(self.weights),
        }


class FactorHeldOutEpisodeSampler:
    """Finite deterministic episodes with P identities and K rows per side.

    ``batch_size`` counts both sides. Each identity must have >=2 distinct real
    observations in its side's eligible pool; K can exceed its available rows,
    in which case existing observations are reused only after all were visited.
    Category and domain sides have different identities. Modality sides use the
    same sampled identities in one actual dataset/category, with disjoint real
    modality sets. Capture groups are preferred, not treated as artificial IDs.
    With ``rgbnt201_cross_camera`` the RGBNT201 rows additionally require distinct
    cameras whenever the identity has enough viewpoints, because consecutive
    frames of one camera are near-duplicates and would keep the triplet trivial.

    Input indices are preserved. Non-train rows are ignored without inspecting
    their category/domain/modality, and can never be returned in an episode.
    ``sample_episode(step)`` depends only on configuration, epoch, and step.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        batch_size: int = 32,
        num_instances: int = 4,
        *,
        seed: int = 1234,
        batches_per_epoch: int | None = None,
        factors: Sequence[str] = _FACTORS,
        rgbnt201_cross_camera: bool = False,
        rgbnt201_multi_camera_weight: float = 1.0,
    ) -> None:
        self.records = list(records)
        self.rgbnt201_cross_camera = rgbnt201_cross_camera
        weight = float(rgbnt201_multi_camera_weight)
        if not math.isfinite(weight) or weight < 1:
            raise ValueError("rgbnt201_multi_camera_weight must be finite and >= 1")
        self.rgbnt201_multi_camera_weight = weight
        self.batch_size = _positive_integer(batch_size, "batch_size")
        self.num_instances = _positive_integer(num_instances, "num_instances")
        if self.num_instances < 2:
            raise ValueError("num_instances must be >=2 for actual identity-positive relations")
        if self.batch_size < 4 * self.num_instances or self.batch_size % (2 * self.num_instances):
            raise ValueError("batch_size must be >=4*K and divisible by 2*K")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        self.seed, self.epoch = seed, 0
        self.identities_per_side = self.batch_size // (2 * self.num_instances)
        self.side_batch_size = self.batch_size // 2
        if isinstance(factors, str):
            factors = (factors,)
        self.factors = tuple(dict.fromkeys(factors))
        if not self.factors or any(factor not in _FACTORS for factor in self.factors):
            raise ValueError(f"factors must be a nonempty selection from {_FACTORS}")
        train_indices = [index for index, record in enumerate(self.records) if record.split == "train"]
        if not train_indices:
            raise ValueError("Factor episodes require real source train records")
        self.batches_per_epoch = (_positive_integer(batches_per_epoch, "batches_per_epoch")
                                  if batches_per_epoch is not None
                                  else max(1, math.ceil(len(train_indices) / self.batch_size)))
        categories = defaultdict(list)
        source_categories = defaultdict(list)
        for index in train_indices:
            row = self.records[index]
            categories[row.category].append(index)
            source_categories[(row.dataset, row.category)].append(index)
        self._candidates: dict[str, list[_Candidate]] = {factor: [] for factor in self.factors}
        rejected = []
        # Only multi-camera RGBNT201 identities can supply a cross-view positive
        # pair; single-camera identities can only teach same-camera near-duplicate
        # matching, which the evaluation deletes. Weighting the former makes the
        # tested skill a larger share of each episode without dropping any identity.
        self._identity_weights: dict[str, float] = {}
        if rgbnt201_cross_camera and weight > 1:
            identity_cameras: dict[str, set] = defaultdict(set)
            for index in train_indices:
                record = self.records[index]
                if record.dataset == "rgbnt201":
                    identity_cameras[record.identity_key].add(record.camera_id)
            self._identity_weights = {
                identity: (weight if len(values) >= 2 else 1.0)
                for identity, values in identity_cameras.items()}
            self._multi_camera_identities = sum(1 for values in identity_cameras.values() if len(values) >= 2)

        def add(factor, value, context, inner_indices, heldout_indices, shared_required=False):
            inner = self._eligible(inner_indices)
            heldout = self._eligible(heldout_indices)
            shared = tuple(sorted(set(inner) & set(heldout))) if shared_required else ()
            enough = (len(shared) >= self.identities_per_side if shared_required else
                      min(len(inner), len(heldout)) >= self.identities_per_side)
            if enough:
                if shared_required:
                    inner = {identity: inner[identity] for identity in shared}
                    heldout = {identity: heldout[identity] for identity in shared}
                weights = {identity: self._identity_weights[identity]
                           for identity in set(inner) | set(heldout) if identity in self._identity_weights}
                self._candidates[factor].append(
                    _Candidate(factor, str(value), context, inner, heldout, shared, weights))
            else:
                rejected.append({"factor": factor, "heldout_value": str(value), "context": context,
                                 "reason": f"Need {self.identities_per_side} eligible identities per side, with >=2 real observations each",
                                 "inner_identities": len(inner), "heldout_identities": len(heldout),
                                 "shared_identities": len(shared)})

        if "category" in self.factors:
            for category in sorted(categories):
                other_categories = [value for value in sorted(categories) if value != category]
                add("category", category,
                    {"heldout_category": category, "inner_categories": other_categories},
                    [index for value in other_categories for index in categories[value]], categories[category])
        if "modality" in self.factors:
            for (dataset, category), indices in sorted(source_categories.items()):
                modalities = sorted({self.records[index].modality for index in indices})
                for modality in modalities:
                    others = [value for value in modalities if value != modality]
                    add("modality", modality,
                        {"dataset": dataset, "category": category, "heldout_modality": modality,
                         "inner_modalities": others},
                        [index for index in indices if self.records[index].modality != modality],
                        [index for index in indices if self.records[index].modality == modality], True)
        if "domain" in self.factors:
            for category, indices in sorted(categories.items()):
                domains = sorted({self.records[index].dataset for index in indices})
                for domain in domains:
                    others = [value for value in domains if value != domain]
                    add("domain", domain,
                        {"category": category, "heldout_domain": domain, "inner_domains": others},
                        [index for index in indices if self.records[index].dataset != domain],
                        [index for index in indices if self.records[index].dataset == domain])
        self.available_factors = tuple(factor for factor in self.factors if self._candidates[factor])
        self.available_candidates = [candidate.description() for factor in self.available_factors
                                     for candidate in self._candidates[factor]]
        self.summary = {
            "requested_factors": list(self.factors), "available_factors": list(self.available_factors),
            "rgbnt201_cross_camera": rgbnt201_cross_camera,
            "candidate_counts": {factor: len(candidates) for factor, candidates in self._candidates.items()},
            "skipped_factors": {factor: "No feasible source-only candidate with enough identities/observations"
                                for factor in self.factors if not self._candidates[factor]},
            "rejected_candidates": rejected, "num_train_records": len(train_indices),
            "ignored_non_train": len(self.records) - len(train_indices),
            "batch_size": self.batch_size, "num_instances": self.num_instances,
            "identities_per_side": self.identities_per_side, "batches_per_epoch": self.batches_per_epoch,
        }
        if rgbnt201_cross_camera:
            # Report whether the strict cross-camera draw is actually reachable.
            cameras: dict[str, set] = defaultdict(set)
            for index in train_indices:
                record = self.records[index]
                if record.dataset == "rgbnt201":
                    cameras[record.identity_key].add(record.camera_id)
            limited = sorted(identity for identity, values in cameras.items()
                             if len(values) < self.num_instances)
            multi = sum(1 for values in cameras.values() if len(values) >= 2)
            self.summary["rgbnt201_identities"] = len(cameras)
            self.summary["rgbnt201_multi_camera_identities"] = multi
            self.summary["rgbnt201_multi_camera_weight"] = weight
            self.summary["rgbnt201_camera_limited_identities"] = len(limited)
            self.summary["rgbnt201_camera_limited_examples"] = limited[:5]
        if not self.available_candidates:
            raise ValueError("No feasible factor-held-out episode: need real train factors and >=2 observations per eligible identity")

    def _eligible(self, indices):
        grouped = defaultdict(list)
        observations = defaultdict(set)
        for index in indices:
            record = self.records[index]
            grouped[record.identity_key].append(index)
            observations[record.identity_key].add(_observation(record))
        return {identity: grouped[identity] for identity in sorted(grouped) if len(observations[identity]) >= 2}

    def __len__(self):
        return self.batches_per_epoch

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def _rng(self, tag: str) -> random.Random:
        digest = hashlib.blake2b(f"{self.seed}:{self.epoch}:{tag}".encode("utf-8"), digest_size=16).digest()
        return random.Random(int.from_bytes(digest, "big"))

    def _identity_rows(self, indices: list[int], rng: random.Random) -> list[int]:
        observations = defaultdict(list)
        for index in indices:
            observations[_observation(self.records[index])].append(index)
        all_observations = sorted(observations)
        available = list(all_observations)
        used_groups, used_modalities, used_cameras, selected = set(), set(), set(), []
        prefer_camera = self.rgbnt201_cross_camera and self.records[indices[0]].dataset == "rgbnt201"
        # RGBNT201 is a multi-view video dataset: consecutive frames of one camera
        # are near-duplicates, so a "different filename" positive can still be an
        # almost identical image and the triplet never leaves its easy regime.
        # Whenever the identity has enough viewpoints, every one of the K rows must
        # come from a different camera; otherwise the soft preference below applies.
        strict_cameras = (prefer_camera and
                          len({self.records[index].camera_id for index in indices}) >= self.num_instances)

        def priority(value):
            record = self.records[observations[value][0]]
            if not prefer_camera:
                return (_capture(record) not in used_groups,
                        record.modality not in used_modalities)
            return (record.camera_id not in used_cameras,
                    _capture(record) not in used_groups,
                    record.modality not in used_modalities)

        for _ in range(self.num_instances):
            if not available:
                available = list(all_observations)
            rng.shuffle(available)
            pool = available
            if strict_cameras:
                fresh = [value for value in available
                         if self.records[observations[value][0]].camera_id not in used_cameras]
                if fresh:
                    pool = fresh
            observation = max(pool, key=priority)
            available.remove(observation)
            index = rng.choice(observations[observation])
            selected.append(index)
            used_cameras.add(self.records[index].camera_id)
            used_groups.add(_capture(self.records[index]))
            used_modalities.add(self.records[index].modality)
        return selected

    @staticmethod
    def _draw_identities(population: list[str], count: int, weights: dict[str, float],
                         rng: random.Random) -> list[str]:
        """Sample ``count`` distinct identities, honouring per-identity weights.

        Efraimidis-Spirakis keys (``u ** (1/w)``, keep the largest) give an exact
        weighted draw without replacement. Without weights this is a plain
        ``rng.sample``, so unweighted candidates are unchanged.
        """
        if not weights:
            return rng.sample(population, count)
        keyed = [(rng.random() ** (1.0 / max(weights.get(identity, 1.0), 1e-9)), identity)
                 for identity in population]
        keyed.sort(key=lambda item: item[0], reverse=True)
        return [identity for _, identity in keyed[:count]]

    def sample_episode(self, step: int) -> dict[str, Any]:
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(self):
            raise ValueError("step must be an integer in this epoch's episode range")
        factors = list(self.available_factors)
        self._rng("factor_order").shuffle(factors)
        factor = factors[step % len(factors)]
        rng = self._rng(f"episode:{step}")
        candidate = rng.choice(self._candidates[factor])
        if candidate.shared:
            inner_identities = heldout_identities = self._draw_identities(
                list(candidate.shared), self.identities_per_side, candidate.weights, rng)
        else:
            inner_identities = self._draw_identities(
                sorted(candidate.inner), self.identities_per_side, candidate.weights, rng)
            heldout_identities = self._draw_identities(
                sorted(candidate.heldout), self.identities_per_side, candidate.weights, rng)

        def side(pool, identities):
            groups = [self._identity_rows(pool[identity], rng) for identity in identities]
            rng.shuffle(groups)
            return [index for group in groups for index in group]

        return {
            "inner_indices": side(candidate.inner, inner_identities),
            "heldout_indices": side(candidate.heldout, heldout_identities),
            "factor": candidate.factor, "heldout_value": candidate.heldout_value,
            "context": copy.deepcopy(candidate.context),
        }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for step in range(len(self)):
            yield self.sample_episode(step)


class EpisodeLoader:
    """Synchronous dataset adapter; the first version deliberately uses no workers."""

    def __init__(self, dataset, sampler: FactorHeldOutEpisodeSampler, *, collate_fn=None, num_workers=0):
        if num_workers != 0:
            raise ValueError("EpisodeLoader currently requires num_workers=0")
        if len(dataset) != len(sampler.records):
            raise ValueError("Episode dataset and sampler must use the same record ordering")
        if hasattr(dataset, "records") and list(dataset.records) != sampler.records:
            raise ValueError("Episode dataset and sampler records are not aligned")
        if collate_fn is None:
            from .torch_data import collate_unified_batch
            collate_fn = collate_unified_batch
        self.dataset, self.batch_sampler = dataset, sampler
        self.collate_fn, self.num_workers = collate_fn, 0

    def __len__(self):
        return len(self.batch_sampler)

    def set_epoch(self, epoch):
        self.batch_sampler.set_epoch(epoch)

    def __iter__(self):
        for episode in self.batch_sampler:
            yield {
                **episode,
                "inner": self.collate_fn([self.dataset[index] for index in episode["inner_indices"]]),
                "heldout": self.collate_fn([self.dataset[index] for index in episode["heldout_indices"]]),
            }

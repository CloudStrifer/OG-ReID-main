"""Torch input adapters for unified manifests, independent of the legacy loader.

One record is one real image observation. RGB/NIR/TIR observations stay separate
while their identity, modality and capture-group metadata remain available in the
batch. This module does not create episodic meta-train/meta-test splits.
"""

from __future__ import annotations

import math
import inspect
import random
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from .schema import ManifestCollection, SampleRecord, resolve_image


__all__ = [
    "UnifiedImageDataset",
    "ResizeNormalize",
    "CategoryBalancedIdentitySampler",
    "collate_unified_batch",
    "make_unified_dataloaders",
]


class ResizeNormalize:
    """Small Pillow/NumPy transform; ``image_size`` is (height, width).

    This is the step-one input convention, not CLIP preprocessing. Supplying a
    transform to the loader factory replaces it, including its normalization.
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        *,
        horizontal_flip_probability: float = 0.0,
    ) -> None:
        if len(image_size) != 2 or any(int(v) <= 0 for v in image_size):
            raise ValueError("image_size must contain positive (height, width).")
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be in [0, 1].")
        self.image_size = tuple(int(v) for v in image_size)
        self.horizontal_flip_probability = float(horizontal_flip_probability)

    def __call__(self, image: Image.Image, dataset: str | None = None) -> torch.Tensor:
        # ``dataset`` is accepted so the loader can pass dataset names to every
        # transform; this one applies the same geometry and normalization to all.
        if random.random() < self.horizontal_flip_probability:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        height, width = self.image_size
        image = image.resize((width, height), resample=Image.Resampling.BICUBIC)
        pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().sub_(0.5).div_(0.5)


def _accepts_dataset(transform) -> bool:
    """True when the transform can receive the source dataset name."""
    try:
        parameters = inspect.signature(transform).parameters
    except (TypeError, ValueError):
        return False
    return "dataset" in parameters


class UnifiedImageDataset(Dataset):
    """Read manifest observations and retain all protocol metadata.

    Identity/category/modality/domain integer labels come only from the supplied
    training maps. Unseen values receive -1; retrieval uses ``identity_keys``
    rather than these classification labels. A missing camera remains ``None``.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        dataset_roots: Mapping[str, str | Path],
        *,
        identity_to_label: Mapping[str, int] | None = None,
        category_to_label: Mapping[str, int] | None = None,
        modality_to_label: Mapping[str, int] | None = None,
        domain_to_label: Mapping[str, int] | None = None,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.records = list(records)
        self.dataset_roots = {name: Path(root) for name, root in dataset_roots.items()}
        self.identity_to_label = dict(identity_to_label or {})
        self.category_to_label = dict(category_to_label or {})
        self.modality_to_label = dict(modality_to_label or {})
        self.domain_to_label = dict(domain_to_label or {})
        self.transform = transform if transform is not None else ResizeNormalize()
        self.transform_accepts_dataset = _accepts_dataset(self.transform)
        missing_roots = sorted({record.dataset for record in self.records} - self.dataset_roots.keys())
        if missing_roots:
            raise ValueError(f"No dataset root for: {', '.join(missing_roots)}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        relative_path = Path(record.path)
        if relative_path.is_absolute():
            raise ValueError(f"Manifest image paths must be relative to dataset root: {record.path}")
        path = resolve_image(record, self.dataset_roots[record.dataset])
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, ValueError) as error:
            raise OSError(f"Cannot read {record.dataset} image {path}: {error}") from error

        if record.bbox is not None:
            x, y, width, height = (float(value) for value in record.bbox)
            if not all(math.isfinite(value) for value in (x, y, width, height)) or width <= 0 or height <= 0:
                raise ValueError(f"Invalid bounding box {record.bbox} for {path}")
            left, top = max(0.0, x), max(0.0, y)
            right, bottom = min(float(image.width), x + width), min(float(image.height), y + height)
            if right <= left or bottom <= top:
                raise ValueError(f"Bounding box does not intersect image: {record.bbox} for {path}")
            image = image.crop((left, top, right, bottom))

        # Only pass the source name when the transform can consume it, so custom
        # single-argument transforms keep working unchanged.
        tensor = (self.transform(image, record.dataset) if self.transform_accepts_dataset
                  else self.transform(image))
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
            raise TypeError("Image transforms must return a CHW torch.Tensor.")
        return {
            "images": tensor,
            "pids": self.identity_to_label.get(record.identity_key, -1),
            "category_ids": self.category_to_label.get(record.category, -1),
            "modality_ids": self.modality_to_label.get(record.modality, -1),
            "domain_ids": self.domain_to_label.get(record.dataset, -1),
            "records": record,
            "identity_keys": record.identity_key,
            "camera_ids": record.camera_id,
            "scene_ids": record.scene_id,
            "paths": str(path),
        }


def collate_unified_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack images/labels without inventing numeric camera or scene labels."""
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    result: dict[str, Any] = {"images": torch.stack([sample["images"] for sample in samples])}
    for field in ("pids", "category_ids", "modality_ids", "domain_ids"):
        result[field] = torch.tensor([sample[field] for sample in samples], dtype=torch.long)
    for field in ("records", "identity_keys", "camera_ids", "scene_ids", "paths"):
        result[field] = [sample[field] for sample in samples]
    return result


def _capture_group(record: SampleRecord) -> str:
    # Several real modalities of a capture, or augmented copies of an original,
    # should not outrank a genuinely different capture of the same identity.
    if record.group_id is not None:
        return f"group:{record.group_id}"
    if record.source_image_id is not None:
        return f"source:{record.source_image_id}"
    if record.sample_id is not None:
        return f"sample:{record.sample_id}"
    return f"path:{record.path}"


class CategoryBalancedIdentitySampler(Sampler[list[int]]):
    """Finite, reproducible category-balanced P-by-K training batch sampler.

    Each selected semantic category contributes at least two different identities;
    every selected identity contributes exactly K observations. Categories rotate
    through an epoch-shuffled queue, rather than letting large datasets dominate.
    Additional identity slots go to the least represented eligible categories.
    Within an identity, different capture groups are preferred, then different
    real modalities. Observations repeat only after its available rows run out.

    ``batch_size`` and ``batches_per_epoch`` are per rank. All ranks replay the
    same global batch stream and take their assigned sub-batches. Call set_epoch
    before every epoch; no distributed process group or hidden global RNG is used.
    A category with fewer than two identities is rejected explicitly, not silently
    dropped. The sampler does not implement factor-held-out meta-learning.
    """

    def __init__(
        self,
        train_records: Sequence[SampleRecord],
        batch_size: int = 64,
        num_instances: int = 4,
        *,
        seed: int = 1234,
        batches_per_epoch: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.records = list(train_records)
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)
        self.seed, self.epoch = int(seed), 0
        self.rank, self.world_size = int(rank), int(world_size)
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("world_size must be positive and rank must be in [0, world_size).")
        if self.num_instances < 2:
            raise ValueError("num_instances must be at least 2 for identity-positive pairs.")
        if self.batch_size <= 0 or self.batch_size % self.num_instances:
            raise ValueError("batch_size must be a positive multiple of num_instances.")
        self.identities_per_batch = self.batch_size // self.num_instances
        if self.identities_per_batch < 2:
            raise ValueError("A batch needs at least two identities.")
        if not self.records:
            raise ValueError("The training sampler requires non-empty train_records.")
        if any(record.split != "train" for record in self.records):
            raise ValueError("Only source train records may enter the training sampler.")

        by_identity: dict[str, list[int]] = defaultdict(list)
        by_category: dict[str, set[str]] = defaultdict(set)
        for index, record in enumerate(self.records):
            by_identity[record.identity_key].append(index)
            by_category[record.category].add(record.identity_key)
        self.identity_indices = dict(by_identity)
        self.category_identities = {category: sorted(identities) for category, identities in by_category.items()}
        self.categories = sorted(self.category_identities)
        too_small = [category for category in self.categories if len(self.category_identities[category]) < 2]
        if too_small:
            raise ValueError(f"Every training category needs >=2 identities; insufficient: {', '.join(too_small)}")
        self.categories_per_batch = min(len(self.categories), self.identities_per_batch // 2)
        capacities = sorted((len(ids) for ids in self.category_identities.values()), reverse=True)
        if sum(capacities[:self.categories_per_batch]) < self.identities_per_batch:
            raise ValueError("Cannot fill P identities while keeping >=2 identities per selected category; reduce batch_size.")
        if batches_per_epoch is not None and (int(batches_per_epoch) != batches_per_epoch or batches_per_epoch <= 0):
            raise ValueError("batches_per_epoch must be a positive integer.")
        self.batches_per_epoch = (
            int(batches_per_epoch) if batches_per_epoch is not None
            else max(1, math.ceil(len(self.records) / (self.batch_size * self.world_size)))
        )
        self.replacement_identity_keys = tuple(sorted(
            identity for identity, indices in self.identity_indices.items() if len(indices) < self.num_instances
        ))
        self.limited_group_identity_keys = tuple(sorted(
            identity for identity, indices in self.identity_indices.items()
            if len({_capture_group(self.records[index]) for index in indices}) < self.num_instances
        ))
        self.sampling_notes: list[str] = []
        if self.replacement_identity_keys:
            self.sampling_notes.append(
                f"{len(self.replacement_identity_keys)} identities have fewer than K observations and require replacement."
            )
        if self.limited_group_identity_keys:
            self.sampling_notes.append(
                f"{len(self.limited_group_identity_keys)} identities have fewer than K capture groups; some groups may repeat."
            )
        self.last_stats = {"repeated_observations": 0, "repeated_groups": 0}

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) != epoch or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer.")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def _allocate_categories(
        self, queue: deque[str], counts: dict[str, int], rng: random.Random
    ) -> dict[str, int]:
        selected = []
        for _ in range(self.categories_per_batch):
            category = queue.popleft()
            queue.append(category)
            selected.append(category)
        capacity = lambda category: len(self.category_identities[category])
        # This matters for tiny/debug manifests, especially an odd P. Capacity
        # constraints may prevent an otherwise perfectly even category schedule.
        while sum(capacity(category) for category in selected) < self.identities_per_batch:
            incoming = sorted((category for category in self.categories if category not in selected), key=capacity, reverse=True)
            outgoing = min(selected, key=capacity)
            if not incoming or capacity(incoming[0]) <= capacity(outgoing):
                raise RuntimeError("Insufficient identity capacity for this batch.")
            selected[selected.index(outgoing)] = incoming[0]
        allocations = {category: 2 for category in selected}
        remaining = self.identities_per_batch - 2 * len(selected)
        while remaining:
            eligible = [category for category in selected if allocations[category] < capacity(category)]
            rng.shuffle(eligible)
            chosen = min(eligible, key=lambda category: counts[category] + allocations[category])
            allocations[chosen] += 1
            remaining -= 1
        for category, count in allocations.items():
            counts[category] += count
        return allocations

    def _sample_identity(self, identity: str, rng: random.Random) -> tuple[list[int], int, int]:
        all_indices = self.identity_indices[identity]
        available = list(all_indices)
        chosen: list[int] = []
        groups: set[str] = set()
        modalities: set[str] = set()
        repeated_groups = 0
        for _ in range(self.num_instances):
            if not available:
                available = list(all_indices)
            rng.shuffle(available)
            index = max(available, key=lambda item: (
                _capture_group(self.records[item]) not in groups,
                self.records[item].modality not in modalities,
            ))
            available.remove(index)
            group = _capture_group(self.records[index])
            repeated_groups += int(group in groups)
            groups.add(group)
            modalities.add(self.records[index].modality)
            chosen.append(index)
        return chosen, len(chosen) - len(set(chosen)), repeated_groups

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        categories = list(self.categories)
        rng.shuffle(categories)
        queue = deque(categories)
        counts = {category: 0 for category in categories}
        self.last_stats = {"repeated_observations": 0, "repeated_groups": 0}
        for _ in range(self.batches_per_epoch):
            for current_rank in range(self.world_size):
                allocations = self._allocate_categories(queue, counts, rng)
                identity_groups = []
                repeated_observations = repeated_groups = 0
                for category, count in allocations.items():
                    for identity in rng.sample(self.category_identities[category], count):
                        indices, duplicates, group_duplicates = self._sample_identity(identity, rng)
                        identity_groups.append(indices)
                        repeated_observations += duplicates
                        repeated_groups += group_duplicates
                rng.shuffle(identity_groups)
                batch = [index for group in identity_groups for index in group]
                if current_rank == self.rank:
                    self.last_stats["repeated_observations"] += repeated_observations
                    self.last_stats["repeated_groups"] += repeated_groups
                    yield batch


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_unified_dataloaders(
    collection: ManifestCollection,
    *,
    batch_size: int = 64,
    num_instances: int = 4,
    image_size: tuple[int, int] = (256, 256),
    num_workers: int = 0,
    seed: int = 1234,
    batches_per_epoch: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    train_transform: Callable[[Image.Image], torch.Tensor] | None = None,
    test_transform: Callable[[Image.Image], torch.Tensor] | None = None,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """Build a joint source loader and independent, ordered test-task loaders.

    Task records default to explicit query/gallery splits. A task may override
    ``query_splits``/``gallery_splits`` and query/gallery modality lists, for
    example to register training images in a known-identity gallery. Query rows
    always precede gallery rows. Tests
    are not sharded: the caller should normally evaluate them on rank zero.
    No validation partition or meta-learning episode is created here.
    """
    if int(num_workers) != num_workers or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    common = {
        "dataset_roots": collection.dataset_roots,
        "identity_to_label": collection.identity_to_label,
        "category_to_label": collection.category_to_label,
        "modality_to_label": collection.modality_to_label,
        "domain_to_label": collection.domain_to_label,
    }
    train_transform = train_transform if train_transform is not None else ResizeNormalize(
        image_size, horizontal_flip_probability=0.5
    )
    test_transform = test_transform if test_transform is not None else ResizeNormalize(image_size)
    generator = torch.Generator().manual_seed(int(seed) + int(rank))
    loader_options = {
        "num_workers": int(num_workers),
        "collate_fn": collate_unified_batch,
        "pin_memory": pin_memory,
        "worker_init_fn": _seed_worker,
        "generator": generator,
    }
    train_records = collection.train_records
    sampler = None
    train_loader = None
    if train_records:
        sampler = CategoryBalancedIdentitySampler(
            train_records, batch_size, num_instances,
            seed=seed, batches_per_epoch=batches_per_epoch, rank=rank, world_size=world_size,
        )
        train_dataset = UnifiedImageDataset(train_records, transform=train_transform, **common)
        train_loader = DataLoader(train_dataset, batch_sampler=sampler, **loader_options)

    tests: dict[str, dict[str, Any]] = {}
    for bundle in collection.bundles:
        if bundle.pending:
            continue
        tasks = bundle.protocol.get("tasks", [])
        if not tasks:
            # A source-only bundle legitimately has nothing to evaluate yet.
            if not any(record.split == "query" for record in bundle.records):
                continue
            modalities = sorted({record.modality for record in bundle.records if record.split == "query"})
            tasks = [{"name": f"{modality}_to_{modality}", "query_modalities": [modality], "gallery_modalities": [modality]} for modality in modalities]
        dataset_tests = {}
        for task in tasks:
            task_name = str(task["name"])
            if task_name in dataset_tests:
                raise ValueError(f"Duplicate test task {bundle.name}:{task_name}")
            query_splits = set(task.get("query_splits", ["query"]))
            gallery_splits = set(task.get("gallery_splits", ["gallery"]))
            query_modalities = {str(value).casefold() for value in task.get("query_modalities", [])}
            gallery_modalities = {str(value).casefold() for value in task.get("gallery_modalities", [])}
            query = [record for record in bundle.records if record.split in query_splits and (not query_modalities or record.modality.casefold() in query_modalities)]
            gallery = [record for record in bundle.records if record.split in gallery_splits and (not gallery_modalities or record.modality.casefold() in gallery_modalities)]
            if not query or not gallery:
                raise ValueError(f"Task {bundle.name}:{task_name} has {len(query)} queries and {len(gallery)} gallery rows; check explicit split/modality settings.")
            records = query + gallery
            dataset = UnifiedImageDataset(records, transform=test_transform, **common)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, **loader_options)
            protocol = {**bundle.protocol, **task, "dataset": bundle.name, "task_name": task_name}
            dataset_tests[task_name] = {"loader": loader, "num_query": len(query), "records": records, "protocol": protocol}
        if dataset_tests:
            tests[bundle.name] = dataset_tests
    return {"train": train_loader, "tests": tests, "sampler": sampler, "collection": collection}

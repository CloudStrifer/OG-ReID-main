"""Partition deterministic global identity batches without changing their draw.

The existing samplers are constructed once per process with the *global* batch
size and the same seed/epoch. These adapters replay that same draw on each rank
and keep every identity's K observations together. No process group, padding,
extra replacement, or rank-dependent resampling is introduced here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
import copy
from typing import Any

from torch.utils.data import Sampler

from .episodes import FactorHeldOutEpisodeSampler
from .torch_data import CategoryBalancedIdentitySampler


__all__ = ["DistributedIdentityBatchSampler", "DistributedEpisodeSampler"]


def _rank_settings(rank: int, world_size: int) -> tuple[int, int]:
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < world_size:
        raise ValueError("rank must be an integer in [0, world_size)")
    return rank, world_size


def _local_identities(global_count: int, world_size: int, *, side: bool = False) -> int:
    name = "global identities per episode side" if side else "global identities per batch"
    if global_count % world_size:
        raise ValueError(f"{name} must be divisible by world_size; increase the global batch size")
    local_count = global_count // world_size
    if local_count < 2:
        raise ValueError(f"Each rank requires at least two identities{' per episode side' if side else ''}; "
                         "increase the global batch size or reduce world_size")
    return local_count


def _identity_blocks(indices: Sequence[int], records, num_instances: int) -> list[list[int]]:
    if len(indices) % num_instances:
        raise ValueError("Global sampler did not return complete identity K-blocks")
    blocks, seen = [], set()
    for offset in range(0, len(indices), num_instances):
        block = list(indices[offset:offset + num_instances])
        if any(not isinstance(index, int) or not 0 <= index < len(records) for index in block):
            raise ValueError("Global sampler returned an invalid record index")
        identities = {records[index].identity_key for index in block}
        if len(identities) != 1 or any(records[index].split != "train" for index in block):
            raise ValueError("Global sampler must return source-train identity K-blocks")
        identity = next(iter(identities))
        if identity in seen:
            raise ValueError("One identity cannot be split into multiple global K-blocks")
        seen.add(identity)
        blocks.append(block)
    return blocks


def _category_assignment(blocks, records, world_size, local_count):
    """Find equal bins in which represented categories retain >=2 identities.

    The ordinary sampler guarantees category pairs globally. Packing their
    identity counts, rather than slicing its shuffled block order, preserves
    those same-category negatives locally whenever such a partition exists.
    """
    grouped = defaultdict(list)
    for block in blocks:
        grouped[records[block[0]].category].append(block)
    groups = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    failed = set()

    def distributions(count, capacities, position=0, prefix=()):
        if position == world_size - 1:
            if (count == 0 or count >= 2) and count <= capacities[position]:
                yield prefix + (count,)
            return
        maximum = min(count, capacities[position])
        # Equal-capacity ranks are interchangeable for feasibility; deterministic
        # order and failed-state memoization keep the small P-by-K search finite.
        for amount in (0, *range(2, maximum + 1)):
            remaining = count - amount
            if remaining > sum(capacities[position + 1:]):
                continue
            yield from distributions(remaining, capacities, position + 1, prefix + (amount,))

    def assign(position, capacities):
        if position == len(groups):
            return [] if not any(capacities) else None
        state = (position, tuple(sorted(capacities)))
        if state in failed:
            return None
        count = len(groups[position][1])
        choices = list(distributions(count, capacities))
        choices.sort(key=lambda amounts: (
            sum((capacity - amount) ** 2 for capacity, amount in zip(capacities, amounts)),
            tuple(-amount for amount in amounts),
        ))
        for amounts in choices:
            remainder = tuple(capacity - amount for capacity, amount in zip(capacities, amounts))
            tail = assign(position + 1, remainder)
            if tail is not None:
                return [amounts, *tail]
        failed.add(state)
        return None

    allocations = assign(0, (local_count,) * world_size)
    if allocations is None:
        return None
    identity_ranks = {}
    for (_, category_blocks), amounts in zip(groups, allocations):
        offset = 0
        for rank, amount in enumerate(amounts):
            for block in category_blocks[offset:offset + amount]:
                identity_ranks[records[block[0]].identity_key] = rank
            offset += amount
    return identity_ranks


def _rows_for_rank(blocks, records, identity_ranks, rank):
    return [index for block in blocks if identity_ranks[records[block[0]].identity_key] == rank
            for index in block]


class DistributedIdentityBatchSampler(Sampler[list[int]]):
    """Shard one unsharded global P-by-K stream into equal local batches.

    ``sampler.batch_size`` is global; this adapter's ``batch_size`` is local.
    Every represented local category retains two identities for Cue negatives.
    An impossible category packing raises rather than silently skipping Cue or
    changing the global draw. With one rank, the original draw is returned as is.
    """

    def __init__(self, sampler: CategoryBalancedIdentitySampler, *, rank: int, world_size: int):
        if not isinstance(sampler, CategoryBalancedIdentitySampler):
            raise TypeError("sampler must be a CategoryBalancedIdentitySampler")
        self.rank, self.world_size = _rank_settings(rank, world_size)
        if sampler.rank != 0 or sampler.world_size != 1:
            raise ValueError("Construct the global sampler with rank=0, world_size=1 before wrapping")
        self.sampler = sampler
        self.records, self.num_instances = sampler.records, sampler.num_instances
        self.global_batch_size = sampler.batch_size
        self.global_identities_per_batch = sampler.identities_per_batch
        self.identities_per_batch = _local_identities(sampler.identities_per_batch, world_size)
        self.batch_size = self.identities_per_batch * self.num_instances
        self.sampling_notes = list(sampler.sampling_notes)
        if world_size > 1:
            self.sampling_notes.append(
                f"Global batch {self.global_batch_size} is partitioned across {world_size} ranks; "
                f"local batch {self.batch_size}, with intact identity K-blocks and category pairs."
            )
        self.summary = {
            "batch_size": self.batch_size, "global_batch_size": self.global_batch_size,
            "num_instances": self.num_instances, "identities_per_batch": self.identities_per_batch,
            "global_identities_per_batch": self.global_identities_per_batch,
            "batches_per_epoch": len(sampler), "rank": rank, "world_size": world_size,
            "candidate_scope": "global", "category_pairs_preserved": True,
        }

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def __len__(self):
        return len(self.sampler)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        for batch in self.sampler:
            if self.world_size == 1:
                yield batch
                continue
            if len(batch) != self.global_batch_size:
                raise ValueError("Global sampler returned a batch with an unexpected size")
            blocks = _identity_blocks(batch, self.records, self.num_instances)
            assigned = _category_assignment(blocks, self.records, self.world_size, self.identities_per_batch)
            if assigned is None:
                raise ValueError("Cannot partition this global batch into equal local batches while keeping "
                                 "at least two identities per represented category; change the global batch "
                                 "size/world_size rather than splitting category pairs")
            yield _rows_for_rank(blocks, self.records, assigned, self.rank)


class DistributedEpisodeSampler:
    """Partition the same global factor episode on all ranks.

    Factor, value, context, and candidate selection remain global and identical.
    Each local side needs >=2 intact identity K-blocks. Modality sides assign
    ranks by their common sorted identity set, even though the original sampler
    shuffles the two sides independently. Category/domain sides retain category
    pairs when feasible; otherwise the original same-side identity order is
    partitioned and Cue reports its existing missing-negative skips.
    """

    def __init__(self, sampler: FactorHeldOutEpisodeSampler, *, rank: int, world_size: int):
        if not isinstance(sampler, FactorHeldOutEpisodeSampler):
            raise TypeError("sampler must be a FactorHeldOutEpisodeSampler")
        self.rank, self.world_size = _rank_settings(rank, world_size)
        self.sampler = sampler
        self.records, self.num_instances = sampler.records, sampler.num_instances
        self.global_batch_size = sampler.batch_size
        self.global_identities_per_side = sampler.identities_per_side
        self.identities_per_side = _local_identities(sampler.identities_per_side, world_size, side=True)
        self.side_batch_size = self.identities_per_side * self.num_instances
        self.batch_size = 2 * self.side_batch_size
        self.summary = {
            **copy.deepcopy(sampler.summary), "batch_size": self.batch_size,
            "global_batch_size": self.global_batch_size, "identities_per_side": self.identities_per_side,
            "global_identities_per_side": self.global_identities_per_side,
            "rank": rank, "world_size": world_size, "candidate_scope": "global",
            "modality_identity_assignment": "shared_sorted_identities",
            "local_category_pair_policy": "preserve_when_feasible_otherwise_existing_Cue_skip",
        }
        self.sampling_notes = [
            f"Global episode batch {self.global_batch_size} is partitioned across {world_size} ranks; "
            f"each local side has {self.identities_per_side} identities x K={self.num_instances}."
        ]

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def __len__(self):
        return len(self.sampler)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def _side_assignment(self, blocks):
        assigned = _category_assignment(blocks, self.records, self.world_size, self.identities_per_side)
        if assigned is not None:
            return assigned
        return {self.records[block[0]].identity_key: position // self.identities_per_side
                for position, block in enumerate(blocks)}

    def sample_episode(self, step: int) -> dict[str, Any]:
        episode = self.sampler.sample_episode(step)
        if self.world_size == 1:
            return episode
        inner = _identity_blocks(episode["inner_indices"], self.records, self.num_instances)
        heldout = _identity_blocks(episode["heldout_indices"], self.records, self.num_instances)
        if any(len(side) != self.global_identities_per_side for side in (inner, heldout)):
            raise ValueError("Global sampler returned an episode with an unexpected side size")
        if episode["factor"] == "modality":
            inner_ids = {self.records[block[0]].identity_key for block in inner}
            heldout_ids = {self.records[block[0]].identity_key for block in heldout}
            if inner_ids != heldout_ids:
                raise ValueError("Modality episode sides must have the same global identities")
            assigned = {identity: position // self.identities_per_side
                        for position, identity in enumerate(sorted(inner_ids))}
            inner_assigned = heldout_assigned = assigned
        else:
            inner_assigned, heldout_assigned = self._side_assignment(inner), self._side_assignment(heldout)
        return {
            **episode,
            "inner_indices": _rows_for_rank(inner, self.records, inner_assigned, self.rank),
            "heldout_indices": _rows_for_rank(heldout, self.records, heldout_assigned, self.rank),
        }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for step in range(len(self)):
            yield self.sample_episode(step)

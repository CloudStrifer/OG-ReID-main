
import logging
logger = logging.getLogger(__name__)

import itertools
from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np
import math
import torch.distributed as dist
import torch
import pickle
import copy



def _get_global_gloo_group():
    if dist.get_backend() == "nccl":
        return dist.new_group(backend="gloo")
    else:
        return dist.group.WORLD

def _serialize_to_tensor(data, group):
    backend = dist.get_backend(group)
    assert backend in ["gloo", "nccl"]
    device = torch.device("cpu" if backend == "gloo" else "cuda")
    buffer = pickle.dumps(data)
    storage = torch.ByteStorage.from_buffer(buffer)
    tensor = torch.ByteTensor(storage).to(device=device)
    return tensor

def _pad_to_largest_tensor(tensor, group):
    world_size = dist.get_world_size(group=group)
    local_size = torch.tensor([tensor.numel()], dtype=torch.int64, device=tensor.device)
    size_list = [torch.zeros([1], dtype=torch.int64, device=tensor.device) for _ in range(world_size)]
    dist.all_gather(size_list, local_size, group=group)
    size_list = [int(size.item()) for size in size_list]
    max_size = max(size_list)
    if local_size != max_size:
        padding = torch.zeros((max_size - local_size,), dtype=torch.uint8, device=tensor.device)
        tensor = torch.cat((tensor, padding), dim=0)
    return size_list, tensor

def all_gather(data, group=None):
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return [data]
    if group is None:
        group = _get_global_gloo_group()
    if dist.get_world_size(group) == 1:
        return [data]
    tensor = _serialize_to_tensor(data, group)
    size_list, tensor = _pad_to_largest_tensor(tensor, group)
    max_size = max(size_list)
    tensor_list = [torch.empty((max_size,), dtype=torch.uint8, device=tensor.device) for _ in size_list]
    dist.all_gather(tensor_list, tensor, group=group)
    data_list = []
    for size, tensor in zip(size_list, tensor_list):
        buffer = tensor.cpu().numpy().tobytes()[:size]
        data_list.append(pickle.loads(buffer))
    return data_list

def shared_random_seed():
    ints = np.random.randint(2**31)
    if not dist.is_available() or not dist.is_initialized():
        return ints
    t = torch.tensor([ints], dtype=torch.int64, device="cuda" if dist.get_backend()=="nccl" else "cpu")
    outs = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(outs, t)
    return int(outs[0].item())

def _sample_k_from_pool(pool, k):
    if len(pool) >= k:
        pool = copy.deepcopy(pool)
        np.random.shuffle(pool)
        return pool[:k]
    else:
        extra = np.random.choice(pool, size=k, replace=True).tolist()
        return extra

def _safe_pop_instances(batch_idxs_dict, pid, num_instances, index_dic):
    """安全采样，如果样本不足就补齐"""
    if pid not in batch_idxs_dict or len(batch_idxs_dict[pid]) < num_instances:
        idxs = copy.deepcopy(index_dic[pid])
        if len(idxs) < num_instances:
            idxs = np.random.choice(idxs, size=num_instances, replace=True).tolist()
        np.random.shuffle(idxs)
        batch_idxs_dict[pid] = idxs
    avai_idx = batch_idxs_dict[pid]
    if len(avai_idx) < num_instances:
        extra = np.random.choice(index_dic[pid], size=num_instances - len(avai_idx), replace=True).tolist()
        avai_idx.extend(extra)
    res = [avai_idx.pop(0) for _ in range(num_instances)]
    return res


class RandomIdentitySamplerMetaBatch_DDP(Sampler):
    """
    EDPS MetaBatch sampler（DDP, drop-in replacement）:
    - per-rank batch size = mini_batch_size = P*K
    - species 内每次选 2 pid 配对，每 pid 取 K -> 2K block
    - meta split 按 pid-group(K张)，保证每半边每个 pid 都有 K>=2 张（triplet 安全）
    - [新增] meta_species_disjoint_prob 控制扰动强度（物种层面的 train/test 差异）
    - [新增] 统计 episode 证据：TV / overlap / unique species / fallback rate
    """
    def __init__(
        self,
        data_source,
        batch_size,
        num_instances,
        reset_pool_each_epoch: bool = True,
        meta_species_disjoint_prob: float = 0.5,
        enable_stats: bool = False,
        stats_every: int = 1,
        max_episodes_to_log: int = 50,
    ):
        assert dist.is_available() and dist.is_initialized(), "Need DDP initialized."
        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.mini_batch_size = self.batch_size // self.world_size  # per-rank
        assert self.mini_batch_size % self.num_instances == 0, \
            "每卡 batch 必须是 P×K：mini_batch_size % num_instances == 0"

        self.P = self.mini_batch_size // self.num_instances
        assert self.P % 2 == 0, f"P(={self.P}) 必须为偶数，否则无法均分 meta-train/test"

        self.reset_pool_each_epoch = bool(reset_pool_each_epoch)

        self.meta_species_disjoint_prob = float(meta_species_disjoint_prob)
        if self.meta_species_disjoint_prob < 0.0: self.meta_species_disjoint_prob = 0.0
        if self.meta_species_disjoint_prob > 1.0: self.meta_species_disjoint_prob = 1.0

        self.enable_stats = bool(enable_stats)
        self.stats_every = int(stats_every)
        self.max_episodes_to_log = int(max_episodes_to_log)
        self._iter_cnt = 0
        self.last_stats = None
        self._fallback_blocks = 0
        self._total_blocks = 0

        self.index_dic = defaultdict(list)
        self.pid2spe = {}
        self.spe2pids = defaultdict(list)

        for idx, sample in enumerate(self.data_source):
            pid = int(sample[1])
            spe = sample[4]
            self.index_dic[pid].append(idx)
            if pid not in self.pid2spe:
                self.pid2spe[pid] = spe
                self.spe2pids[spe].append(pid)

        self._orig_index_dic = {pid: lst[:] for pid, lst in self.index_dic.items()}
        self.eligible_spes = [s for s, pids in self.spe2pids.items() if len(set(pids)) >= 2]
        self.length = self.__len__()

    def __len__(self):
        total = 0
        for pid, idxs in self._orig_index_dic.items():
            n = len(idxs)
            if n < self.num_instances:
                n = self.num_instances
            total += n - n % self.num_instances

        global_block = self.world_size * self.mini_batch_size
        full_blocks = total // global_block
        return full_blocks * self.mini_batch_size

    @staticmethod
    def _tv_from_counts(a: dict, b: dict) -> float:
        all_s = set(a.keys()) | set(b.keys())
        if not all_s:
            return 0.0
        va = np.array([a.get(s, 0) for s in all_s], dtype=np.float64)
        vb = np.array([b.get(s, 0) for s in all_s], dtype=np.float64)
        if va.sum() > 0: va /= va.sum()
        if vb.sum() > 0: vb /= vb.sum()
        return float(0.5 * np.abs(va - vb).sum())

    def _episode_stats_from_pid_groups(self, train_groups, test_groups):
        def count_species(groups):
            d = defaultdict(int)
            for g in groups:
                for idx in g:
                    spe = self.data_source[int(idx)][4]
                    d[spe] += 1
            return d

        c_tr = count_species(train_groups)
        c_te = count_species(test_groups)
        tv = self._tv_from_counts(c_tr, c_te)

        S_tr = set(c_tr.keys())
        S_te = set(c_te.keys())
        inter = len(S_tr & S_te)
        union = len(S_tr | S_te)
        overlap = float(inter / union) if union > 0 else 0.0

        return {
            "TV": tv,
            "overlap_species": overlap,
            "S_tr": len(S_tr),
            "S_te": len(S_te),
            "P_tr": len(train_groups),
            "P_te": len(test_groups),
        }

    def __iter__(self):
        seed = shared_random_seed()
        np.random.seed(seed)
        rng = np.random.RandomState(seed)

        if len(self.eligible_spes) == 0:
            return iter([])

        if self.reset_pool_each_epoch:
            self.index_dic = {pid: lst[:] for pid, lst in self._orig_index_dic.items()}
            for pid in self.index_dic:
                rng.shuffle(self.index_dic[pid])

        per_rank_blocks = self.__len__() // self.mini_batch_size
        if per_rank_blocks <= 0:
            return iter([])

        self._fallback_blocks = 0
        self._total_blocks = 0

        final_global, stats_list = self._sample_list_fixed_blocks(rng, per_rank_blocks)

        global_block = self.world_size * self.mini_batch_size
        take = per_rank_blocks * global_block
        final_global = final_global[:take]

        final_rank = self._fetch_current_node_idxs(final_global, per_rank_blocks)
        self.length = len(final_rank)

        self._iter_cnt += 1
        if self.enable_stats and (self._iter_cnt % max(1, self.stats_every) == 0):
            self.last_stats = stats_list[:self.max_episodes_to_log]
            if self.rank == 0 and len(self.last_stats) > 0:
                tvs = [x["TV"] for x in self.last_stats]
                ovs = [x["overlap_species"] for x in self.last_stats]
                mean_tv = float(np.mean(tvs))
                mean_ov = float(np.mean(ovs))
                fb = self._fallback_blocks
                tb = max(1, self._total_blocks)
                print(f"[EDPS-Evidence] disjoint_prob={self.meta_species_disjoint_prob:.2f} "
                      f"mean_TV={mean_tv:.4f} mean_overlap={mean_ov:.3f} "
                      f"fallback_rate={fb/tb:.3f} blocks={tb}")

        return iter(final_rank)

    def _fetch_current_node_idxs(self, final_idxs, full_blocks: int):
        idxs = []
        for b in range(full_blocks):
            base = b * self.world_size * self.mini_batch_size
            st = base + self.rank * self.mini_batch_size
            ed = st + self.mini_batch_size
            idxs.extend(range(st, ed))
        arr = np.asarray(final_idxs, dtype=np.int64)
        return arr[np.asarray(idxs, dtype=np.int64)].tolist()

    def _take_k_from_pid(self, pid, k, rng):
        pool = self.index_dic[pid]
        if len(pool) >= k:
            out = pool[:k]
            del pool[:k]
            return out
        orig = self._orig_index_dic[pid]
        if len(orig) == 0:
            return []
        out = pool[:]
        need = k - len(out)
        extra = rng.choice(orig, size=need, replace=True).tolist()
        out.extend(extra)
        new_pool = orig[:]
        rng.shuffle(new_pool)
        self.index_dic[pid] = new_pool
        return out

    def _split_pid_groups_with_intensity(self, pid_groups, rng):
        """
        pid_groups: list of groups, each group is list[K] indices for one pid.
        return: train_groups, test_groups
        """
        P = self.P
        half_p = P // 2

        groups = pid_groups[:]
        rng.shuffle(groups)

        if rng.rand() > self.meta_species_disjoint_prob:
            train_groups = groups[:half_p]
            test_groups = groups[half_p:half_p + half_p]
            return train_groups, test_groups


        train_groups = []
        train_species = set()

        for g in groups:
            if len(train_groups) >= half_p:
                break
            spe = self.data_source[int(g[0])][4]
            train_groups.append(g)
            train_species.add(spe)

        remain = [g for g in groups if g not in train_groups]
        test_groups = []
        for g in remain:
            if len(test_groups) >= half_p:
                break
            spe = self.data_source[int(g[0])][4]
            if spe not in train_species:
                test_groups.append(g)
        if len(test_groups) < half_p:
            for g in remain:
                if len(test_groups) >= half_p:
                    break
                if g not in test_groups:
                    test_groups.append(g)

        test_groups = test_groups[:half_p]
        train_groups = train_groups[:half_p]
        return train_groups, test_groups

    def _build_one_rank_batch(self, rng):
        K = self.num_instances
        P = self.P
        avai_spes = self.eligible_spes[:]
        rng.shuffle(avai_spes)

        spe2pid_shuf = {}
        spe2pid_cursor = {}
        for s in avai_spes:
            pids = list(set(self.spe2pids[s]))
            rng.shuffle(pids)
            spe2pid_shuf[s] = pids
            spe2pid_cursor[s] = 0

        pid_groups = []

        while len(pid_groups) < P:
            chosen_s = None
            pid_pair = None

            for s in avai_spes:
                p_list = spe2pid_shuf[s]
                cur = spe2pid_cursor[s]
                cand = p_list[cur:cur+2]
                if len(cand) < 2:
                    rng.shuffle(p_list)
                    spe2pid_cursor[s] = 0
                    cand = p_list[:2]
                if len(cand) >= 2:
                    chosen_s = s
                    pid_pair = cand[:2]
                    spe2pid_cursor[s] += 2
                    break

            if chosen_s is None or pid_pair is None:
                return [], None

            for pid in pid_pair:
                idxs = self._take_k_from_pid(pid, K, rng)
                if len(idxs) < K:
                    return [], None
                pid_groups.append(idxs)
                if len(pid_groups) >= P:
                    break

        train_groups, test_groups = self._split_pid_groups_with_intensity(pid_groups, rng)

        out = []
        for g in train_groups:
            out.extend(g)
        for g in test_groups:
            out.extend(g)

        if len(out) != self.mini_batch_size:
            return [], None

        st = None
        if self.enable_stats:
            st = self._episode_stats_from_pid_groups(train_groups, test_groups)
        return out, st

    def _sample_list_fixed_blocks(self, rng, full_blocks: int):
        final = []
        stats_list = []
        for _b in range(full_blocks):
            world_batch = []
            for _r in range(self.world_size):
                self._total_blocks += 1
                b, st = self._build_one_rank_batch(rng)
                if len(b) != self.mini_batch_size:
                    self._fallback_blocks += 1
                    b = rng.choice(len(self.data_source), size=self.mini_batch_size, replace=True).tolist()
                    st = None
                world_batch.append(b)
                if st is not None:
                    stats_list.append(st)
            for r in range(self.world_size):
                final.extend(world_batch[r])
        return final, stats_list


def _shared_seed_fallback():
    seed = [int(np.random.randint(0, 2**31 - 1))]
    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(seed, src=0)
    return seed[0]


class SpeciesPKSampler_DDP(Sampler):
    """
    单物种 P×K 采样器（分布式，严格 PK），修正"跨物种串样"：
      * 用 (spe, pid) -> indices 取样，保证只从当前物种取样本
      * batch 内：P 个互异 pid，每个 pid 恰好 K 张；且 spe 唯一
    data_source: (img_path, pid_global, camid, viewid, speid, name, mark, spe_local_pid, ...)
                 └ speid 默认索引 4
    """
    def __init__(self, data_source, batch_size, num_instances, spe_index: int = 4,
                 debug: bool = False, debug_first_n: int = 2):
        assert dist.is_available() and dist.is_initialized(), "需要在已初始化的分布式环境中使用"
        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        self.K = int(num_instances)
        assert self.batch_size % self.world_size == 0, "batch_size 必须能被 world_size 整除"
        self.per_rank_bs = self.batch_size // self.world_size
        assert self.per_rank_bs % self.K == 0, "每卡 batch 必须是 P×K"
        self.P = self.per_rank_bs // self.K

        self.spe_index = spe_index
        self.debug = bool(debug)
        self.debug_first_n = int(debug_first_n)
        self._emitted = 0

        self.spe_pid_to_indices = defaultdict(list)
        self.spe_to_pids = defaultdict(set)

        for idx, rec in enumerate(self.data_source):
            pid = int(rec[1])
            spe = int(rec[self.spe_index])
            self.spe_pid_to_indices[(spe, pid)].append(idx)
            self.spe_to_pids[spe].add(pid)

        for s in list(self.spe_to_pids.keys()):
            self.spe_to_pids[s] = sorted(list(self.spe_to_pids[s]))
        self.spe_list = sorted(list(self.spe_to_pids.keys()))

        total_species_batches = sum(len(self.spe_to_pids[s]) // self.P for s in self.spe_list)
        self.num_batches_per_rank = max(1, total_species_batches // self.world_size)

        self._epoch = 0
        self.length = self.num_batches_per_rank * self.per_rank_bs

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return self.length

    def __iter__(self):
        base = _shared_seed_fallback() + self._epoch
        rng_global = np.random.RandomState(base)
        rng_local  = np.random.RandomState(base + self.rank)

        viable_species = [s for s in self.spe_list if len(self.spe_to_pids[s]) >= self.P]
        if len(viable_species) == 0:
            raise RuntimeError(f"[SpeciesPKSampler_DDP] 没有任何物种的 pid 数量 ≥ P={self.P}；请调小 (batch_size/world_size/K)。")

        rng_global.shuffle(viable_species)

        batches = []
        species_ptr = 0

        for _ in range(self.num_batches_per_rank):
            spe = int(viable_species[species_ptr % len(viable_species)])
            species_ptr += 1

            if self.debug:
                try:
                    gathered = [None for _ in range(self.world_size)]
                    dist.all_gather_object(gathered, spe)
                    assert len(set(gathered)) == 1, f"[PK-DDP] 同一 step 各 rank spe 不一致: {gathered}"
                except Exception:
                    pass

            pids_pool = self.spe_to_pids[spe]
            if len(pids_pool) > self.P:
                chosen_pids = rng_local.choice(pids_pool, size=self.P, replace=False).tolist()
            else:
                chosen_pids = list(pids_pool)

            indices = []
            for pid in chosen_pids:
                pool = self.spe_pid_to_indices[(spe, int(pid))]
                if len(pool) >= self.K:
                    pick = list(pool)
                    rng_local.shuffle(pick)
                    take = pick[:self.K]
                else:
                    take = rng_local.choice(pool, size=self.K, replace=True).tolist()
                indices += take

            assert len(indices) == self.per_rank_bs, f"[PK] 索引数错误: {len(indices)} vs {self.per_rank_bs}"

            spe_vals = [int(self.data_source[i][self.spe_index]) for i in indices]
            uniq_spe = set(spe_vals)
            assert len(uniq_spe) == 1 and spe in uniq_spe, f"[PK] batch 含多物种: {uniq_spe} (期望 {spe})"

            pids_in = [int(self.data_source[i][1]) for i in indices]
            uniq_p = sorted(list(set(pids_in)))
            assert len(uniq_p) == self.P, f"[PK] 互异 pid 数={len(uniq_p)} vs P={self.P}"

            cnt = {p: 0 for p in uniq_p}
            for p in pids_in: cnt[p] += 1
            bad = {p: c for p, c in cnt.items() if c != self.K}
            assert not bad, f"[PK] 以下 pid 次数!=K={self.K}: {bad}"

            if self.debug and self._emitted < self.debug_first_n:
                preview = ", ".join([f"{p}:{c}" for p, c in list(cnt.items())[:10]])
                logger.debug(f"[PK-DEBUG][rank{self.rank}] spe={spe} | P={self.P}, K={self.K} | pid_counts: {preview}")
                self._emitted += 1

            batches.append(indices)

        flat = [j for mb in batches for j in mb]
        self.length = len(flat)
        return iter(flat)


class RandomIdentitySampler_DDP(Sampler):
    def __init__(self, data_source, batch_size, num_instances,
                 enable_stats: bool = False,
                 stats_every: int = 1,
                 max_episodes_to_log: int = 50,
                 max_species_trials: int = 30,
                 allow_repeat_fill: bool = True):
        assert batch_size % dist.get_world_size() == 0, "batch_size must be divisible by world_size"
        assert num_instances >= 2, "K (=num_instances) must be >= 2 to satisfy P_spe>=2,K>=2"

        self.data_source = data_source
        self.batch_size = batch_size
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        self.num_instances = int(num_instances)
        self.mini_batch_size = self.batch_size // self.world_size
        self.num_pids_per_batch = self.mini_batch_size // self.num_instances

        self.enable_stats = bool(enable_stats)
        self.stats_every = int(stats_every)
        self.max_episodes_to_log = int(max_episodes_to_log)
        self._iter_cnt = 0
        self.last_stats = None

        self.max_species_trials = int(max_species_trials)
        self.allow_repeat_fill = bool(allow_repeat_fill)

        self.index_dic = defaultdict(list)
        self.pid2spe = dict()
        self.spe2pids = defaultdict(list)

        for index, sample in enumerate(self.data_source):
            _, pid, _, _, spe, *rest = sample
            self.index_dic[pid].append(index)
            if pid not in self.pid2spe:
                self.pid2spe[pid] = spe
                self.spe2pids[spe].append(pid)

        self._orig_index_dic = {pid: lst[:] for pid, lst in self.index_dic.items()}

        for pid in self.index_dic:
            np.random.shuffle(self.index_dic[pid])

        for s in self.spe2pids:
            pids = list(set(self.spe2pids[s]))
            np.random.shuffle(pids)
            self.spe2pids[s] = pids

        self.length = 0

    def _take_k_from_pid(self, pid, k):
        pool = self.index_dic[pid]
        if len(pool) >= k:
            out = pool[:k]
            del pool[:k]
            return out
        else:
            need = k - len(pool)
            base = pool[:]
            orig = self._orig_index_dic.get(pid, [])
            if len(orig) == 0:
                out = base
            else:
                extra = np.random.choice(orig, size=need, replace=True).tolist()
                out = base + extra

            self.index_dic[pid] = np.random.permutation(orig).tolist() if len(orig) > 0 else []
            return out

    def _sample_pid_pair_from_species(self, s, spe2pid_shuf, spe2pid_cursor, rng):
        p_list = spe2pid_shuf[s]
        cur = spe2pid_cursor[s]
        cand = p_list[cur:cur+2]
        if len(cand) < 2:
            rng.shuffle(p_list)
            spe2pid_cursor[s] = 0
            cand = p_list[:2]
        if len(cand) >= 2:
            spe2pid_cursor[s] += 2
            return cand[:2]
        return None

    def _build_one_rank_chunk(self, rng):
        chunk = []
        slots = self.mini_batch_size
        K = self.num_instances
        block = 2 * K

        eligible_spes = [s for s, pids in self.spe2pids.items() if len(pids) >= 2]
        if len(eligible_spes) == 0:
            return chunk
        rng.shuffle(eligible_spes)

        spe2pid_cursor = {s: 0 for s in eligible_spes}
        spe2pid_shuf = {}
        for s in eligible_spes:
            pids = self.spe2pids[s][:]
            rng.shuffle(pids)
            spe2pid_shuf[s] = pids

        used_spes = []

        while slots >= block:
            chosen_s = None
            pid_pair = None

            trials = min(self.max_species_trials, max(1, len(eligible_spes) * 2))
            for _ in range(trials):
                s = eligible_spes[rng.randint(0, len(eligible_spes))]
                pp = self._sample_pid_pair_from_species(s, spe2pid_shuf, spe2pid_cursor, rng)
                if pp is not None:
                    chosen_s = s
                    pid_pair = pp
                    break

            if (chosen_s is None or pid_pair is None) and self.allow_repeat_fill and len(used_spes) > 0:
                trials2 = min(self.max_species_trials, max(1, len(used_spes) * 2))
                for _ in range(trials2):
                    s = used_spes[rng.randint(0, len(used_spes))]
                    pp = self._sample_pid_pair_from_species(s, spe2pid_shuf, spe2pid_cursor, rng)
                    if pp is not None:
                        chosen_s = s
                        pid_pair = pp
                        break

            if chosen_s is None or pid_pair is None:
                break

            used_spes.append(chosen_s)

            for pid in pid_pair:
                idxs = self._take_k_from_pid(pid, K)
                chunk.extend(idxs)

            slots -= block

        return chunk

    def sample_list_with_tags(self):
        seed = shared_random_seed()
        rng = np.random.RandomState(seed)

        final_pairs = []
        while True:
            empty_ranks = 0
            world_chunks = []
            for r in range(self.world_size):
                chunk = self._build_one_rank_chunk(rng)
                if len(chunk) == 0:
                    empty_ranks += 1
                world_chunks.append((r, chunk))
            if empty_ranks == self.world_size:
                break
            for r, chunk in world_chunks:
                final_pairs.extend([(r, idx) for idx in chunk])
        return final_pairs

    @staticmethod
    def _tv_from_counts(a: dict, b: dict) -> float:
        all_s = set(a.keys()) | set(b.keys())
        if not all_s:
            return 0.0
        va = np.array([a.get(s, 0) for s in all_s], dtype=np.float64)
        vb = np.array([b.get(s, 0) for s in all_s], dtype=np.float64)
        if va.sum() > 0: va /= va.sum()
        if vb.sum() > 0: vb /= vb.sum()
        return float(0.5 * np.abs(va - vb).sum())

    def _episode_stats(self, episode_indices, rng):
        n = len(episode_indices)
        if n == 0:
            return None

        perm = np.array(episode_indices, dtype=np.int64)
        rng.shuffle(perm)
        half = n // 2
        idx_tr = perm[:half]
        idx_te = perm[half:half + half]

        def count_species(idxs):
            d = defaultdict(int)
            for idx in idxs:
                _, pid, _, _, spe, *rest = self.data_source[int(idx)]
                d[spe] += 1
            return d

        c_tr = count_species(idx_tr)
        c_te = count_species(idx_te)
        itv = self._tv_from_counts(c_tr, c_te)

        fill_ratio = n / float(self.mini_batch_size)
        return {
            "n": int(n),
            "fill_ratio": float(fill_ratio),
            "half": int(half),
            "I_TV": float(itv),
            "S_tr": int(len(c_tr)),
            "S_te": int(len(c_te)),
        }

    def __iter__(self):
        seed = shared_random_seed()
        np.random.seed(seed)

        final_pairs = self.sample_list_with_tags()
        if not final_pairs:
            self.length = 0
            return iter([])

        my_indices = [idx for (r, idx) in final_pairs if r == self.rank]
        self.length = len(my_indices)

        self._iter_cnt += 1
        if self.enable_stats and (self._iter_cnt % max(1, self.stats_every) == 0):
            rng = np.random.RandomState(seed + 12345 + self.rank)
            stats = []
            bs = self.mini_batch_size
            num_ep = 0
            for start in range(0, len(my_indices), bs):
                ep = my_indices[start:start + bs]
                st = self._episode_stats(ep, rng)
                if st is not None:
                    stats.append(st)
                    num_ep += 1
                if num_ep >= self.max_episodes_to_log:
                    break

            self.last_stats = stats
            if self.rank == 0 and len(stats) > 0:
                mean_itv = float(np.mean([x["I_TV"] for x in stats]))
                mean_fill = float(np.mean([x["fill_ratio"] for x in stats]))
                mean_n = float(np.mean([x["n"] for x in stats]))
                print(f"[EDPS-Stats] episodes={len(stats)} mean_I_TV={mean_itv:.4f} "
                      f"mean_fill={mean_fill:.3f} mean_n={mean_n:.1f} "
                      f"repeat_fill={self.allow_repeat_fill} trials={self.max_species_trials}")

        return iter(my_indices)

    def __len__(self):
        return self.length


class RandomIdentitySamplerMetaEpoch_DDP(Sampler):
    """Meta-Epoch 版本"""
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.world_size = dist.get_world_size()
        self.num_instances = num_instances
        self.mini_batch_size = self.batch_size // self.world_size
        self.num_pids_per_batch = self.mini_batch_size // self.num_instances
        self.index_dic = defaultdict(list)

        for index, (_, pid, *_) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        self.rank = dist.get_rank()

    def __iter__(self):
        seed = shared_random_seed()
        np.random.seed(seed)
        final_idxs = self.sample_list()
        length = int(math.ceil(len(final_idxs) * 1.0 / self.world_size))
        final_idxs = self.__fetch_current_node_idxs(final_idxs, length)
        return iter(final_idxs)

    def __fetch_current_node_idxs(self, final_idxs, length):
        total_num = len(final_idxs)
        block_num = length // self.mini_batch_size
        index_target = []
        for i in range(0, block_num * self.world_size, self.world_size):
            index = range(
                self.mini_batch_size * self.rank + self.mini_batch_size * i,
                min(
                    self.mini_batch_size * self.rank + self.mini_batch_size * (i + 1),
                    total_num,
                ),
            )
            index_target.extend(index)
        return list(np.array(final_idxs)[np.array(index_target)])

    def sample_list(self):
        avai_pids = copy.deepcopy(self.pids)
        batch_idxs_dict = {}
        batch_indices = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = np.random.choice(
                avai_pids, self.num_pids_per_batch, replace=False
            ).tolist()
            for pid in selected_pids:
                batch_indices.extend(
                    _safe_pop_instances(batch_idxs_dict, pid, self.num_instances, self.index_dic)
                )
                if len(batch_idxs_dict[pid]) < self.num_instances:
                    avai_pids.remove(pid)

        return batch_indices
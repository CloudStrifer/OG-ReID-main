
from collections import defaultdict
import copy
import random
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

def _extract_pid_from_item(item, index):
    """
    Robust helper to extract pid from a dataset item.
    Supports:
      - tuple/list with pid at index 1 (or len>=2)
      - tuple/list with pid anywhere? (we only assume pid at index 1 to be conservative)
      - dict with keys 'pid'/'label'/'target'
      - object with attribute 'pid' or 'label'
    Converts tensor/np types to Python int.
    """
    pid = None

    # tuple / list
    if isinstance(item, (tuple, list)):
        if len(item) >= 2:
            pid = item[1]
        else:
            raise ValueError(
                f"[RandomIdentitySampler] dataset item at index {index} is tuple/list but length < 2: {item}"
            )

    # dict
    elif isinstance(item, dict):
        # common keys
        for k in ("pid", "label", "target"):
            if k in item:
                pid = item[k]
                break
        if pid is None:
            raise ValueError(
                f"[RandomIdentitySampler] dataset item at index {index} is dict but has no 'pid'/'label'/'target' key: keys={list(item.keys())}"
            )

    # object with attribute
    else:
        if hasattr(item, "pid"):
            pid = getattr(item, "pid")
        elif hasattr(item, "label"):
            pid = getattr(item, "label")
        else:
            raise ValueError(
                f"[RandomIdentitySampler] Unsupported dataset item type {type(item)} at index {index}; cannot extract pid"
            )

    # convert tensor / numpy -> int
    if isinstance(pid, torch.Tensor):
        if pid.numel() != 1:
            raise ValueError(f"[RandomIdentitySampler] pid tensor has more than one element at index {index}")
        pid = int(pid.item())
    elif isinstance(pid, np.ndarray):
        if pid.size != 1:
            raise ValueError(f"[RandomIdentitySampler] pid ndarray has more than one element at index {index}")
        pid = int(pid.item())
    elif isinstance(pid, (list, tuple)):
        # Rare: if pid itself is a list/tuple, we cannot use it as dict key
        raise ValueError(f"[RandomIdentitySampler] pid at index {index} is a list/tuple (unsupported): {pid}")
    else:
        # assume scalar int-like (numpy scalar or python int)
        try:
            pid = int(pid)
        except Exception:
            raise ValueError(f"[RandomIdentitySampler] pid at index {index} is of unsupported type: {type(pid)}")

    return pid


class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.

    Args:
    - data_source (list-like): dataset; each element can be:
         - tuple/list where pid is at position 1 (common)
         - dict with key 'pid' or 'label' or 'target'
         - object with attribute 'pid' or 'label'
    - batch_size (int): total batch size (N*K)
    - num_instances (int): number of instances per identity (K)
    """

    def __init__(self, data_source, batch_size, num_instances):
        super().__init__(data_source)
        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)
        assert self.batch_size % self.num_instances == 0, "batch_size must be divisible by num_instances"
        self.num_pids_per_batch = self.batch_size // self.num_instances

        self.index_dic = defaultdict(list)  # pid -> list of indices

        # robustly build index_dic
        for index, item in enumerate(self.data_source):
            pid = _extract_pid_from_item(item, index)
            self.index_dic[pid].append(index)

        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch (same logic as original)
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                # sample with replacement to have at least num_instances
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

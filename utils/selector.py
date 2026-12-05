# ===== utils_selector.py =====
import re, logging
from typing import List

def select_update_param_names(
    model,
    num_last_blocks: int = 1,
    prefer_keywords: List[str] = None,
    include_within_blocks: bool = True,
    include_bn: bool = True,
    verbose: bool = False,
) -> List[str]:
    """
    选择在 inner-loop 中参与 '快速更新/适配' 的参数名子集。
      - 通过多种常见模式定位 transformer blocks 的索引，取最后 num_last_blocks 个 block；
      - 额外包含 prefer_keywords（如 classifier/neck/bnneck/head/fc/proj/mlp 等）；
      - include_bn=True 会自动把包含 'bn'/'norm' 的权重/偏置一起纳入；
      - 若未匹配到 block，回退到参数表尾部的一段参数。
    """
    logger = logging.getLogger("OGReID.Selector")
    if prefer_keywords is None:
        prefer_keywords = ["classifier", "bottleneck", "bnneck", "neck", "head", "fc", "proj", "mlp", "mvp_gen", "pt_fuser"]

    name_list = [n for n, _ in model.named_parameters()]
    block_patterns = [
        r"(?:image_encoder\.blocks|image_encoder\.layers|image_encoder\.block)[\._\-]?(\d+)",
        r"(?:visual\.transformer\.blocks|visual\.blocks|visual\.layers)[\._\-]?(\d+)",
        r"(?:encoder\.layers|encoder\.blocks|backbone\.blocks|backbone\.layers)[\._\-]?(\d+)",
        r"(?:blocks|layers|layer|block)[\._\-]?(\d+)",
    ]


    found = {}
    found_indices = set()
    for pat_str in block_patterns:
        pat = re.compile(pat_str)
        found.clear()
        found_indices.clear()
        for name in name_list:
            m = pat.search(name)
            if m:
                try:
                    idx = int(m.group(1))
                    found[name] = idx
                    found_indices.add(idx)
                except Exception:
                    pass
        if found_indices:
            break

    selected = set()

    if found_indices:
        max_idx = max(found_indices)
        threshold = max_idx - (num_last_blocks - 1)

        indices_chosen = [i for i in sorted(found_indices) if i >= threshold]
        for n in name_list:
            for i in indices_chosen:
                token = f".{i}."
                if token in n:
                    selected.add(n)
                    break
    else:

        tail = max(1, num_last_blocks * 20)
        for n in name_list[-tail:]:
            selected.add(n)


    kws = list(prefer_keywords)
    if include_bn:
        kws = kws + ["bn", "norm"]

    for kw in set(kws):
        kw_low = kw.lower()
        for n in name_list:
            if kw_low in n.lower():
                selected.add(n)

    selected_list = sorted(selected)

    if verbose:
        logger.info(f"[selector] total={len(name_list)} selected={len(selected_list)}")
        if found_indices:
            logger.info(f"[selector] found block idx={sorted(found_indices)} (keep last {num_last_blocks})")
        for nm in selected_list[:100]:
            logger.info(f"[selector] + {nm}")
        if len(selected_list) > 100:
            logger.info(f"[selector] ... and {len(selected_list)-100} more")
    return selected_list


# ===== inner_update.py =====
import contextlib
import torch

def build_name_maps(model):
    name_to_param = {}
    for name, p in model.named_parameters():
        name_to_param[name] = p
    return name_to_param

@contextlib.contextmanager
def patched_params(model, names_with_grad, param_list, strict=True):
    """
    仅对 names_with_grad 对应的参数做 p.data 替换；退出时恢复。
    """
    backup = {}
    name_to_param = dict(model.named_parameters())
    try:
        for i, name in enumerate(names_with_grad):
            if name not in name_to_param:
                if strict:
                    raise KeyError(f"Parameter {name} not found in model.")
                else:
                    continue
            p = name_to_param[name]
            backup[name] = p.data.clone()
            p.data.copy_(param_list[i].data)
        yield
    finally:
        for name, data in backup.items():
            name_to_param[name].data.copy_(data)
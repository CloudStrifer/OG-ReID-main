"""Functional first-order local adaptation for source-only held-out tasks.

Episode factor selection and memory exclusion are the caller's responsibility.
This objective never calls an optimizer, updates memory, or modifies parameters
and buffers in the original model. Held-out supervision is batch Triplet/Cue only.
"""

from collections.abc import Mapping
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from loss.idpel_loss import compute_cue_loss, _finite, _temperature


_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _nonnegative(name, value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def _batch(batch, device, name):
    if not isinstance(batch, Mapping) or not isinstance(batch.get("images"), torch.Tensor):
        raise ValueError(f"{name} must be a dictionary batch with images.")
    images = batch["images"]
    if images.ndim < 2 or images.shape[0] < 1 or not images.is_floating_point():
        raise ValueError(f"{name} images must have a nonempty floating-point batch dimension.")
    count = images.shape[0]
    records = batch.get("records")
    if records is None or len(records) != count:
        raise ValueError(f"{name} needs one source-training record per observation.")
    for record in records:
        split = record.get("split") if isinstance(record, Mapping) else getattr(record, "split", None)
        if split != "train":
            raise ValueError(f"{name} only accepts source train records, never query/gallery.")
    moved = {**batch, "images": images.to(device)}
    for field in ("pids", "category_ids"):
        value = batch.get(field)
        if not isinstance(value, torch.Tensor) or value.shape != (count,) or value.dtype not in _INTEGER_DTYPES:
            raise ValueError(f"{name}.{field} must be a B-element integer tensor.")
        if bool((value < 0).any()):
            raise ValueError(f"{name}.{field} cannot contain negative training labels.")
        moved[field] = value.to(device=device, dtype=torch.long)
    _finite(f"{name} images", moved["images"])
    return moved


def _triplet(output, pids, margin):
    embedding = output.get("embedding")
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2 or embedding.shape[0] != pids.numel() or embedding.shape[1] < 1:
        raise ValueError("Held-out output needs a B-by-D retrieval embedding.")
    _finite("held-out embedding", embedding)
    context = torch.autocast(embedding.device.type, enabled=False) if embedding.device.type in {"cpu", "cuda"} else nullcontext()
    with context:
        features = embedding.float()
        distances = torch.cdist(features, features, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        _finite("held-out distances", distances)
        same = pids[:, None].eq(pids[None, :])
        positive = same & ~torch.eye(len(pids), device=pids.device, dtype=torch.bool)
        negative = ~same
        valid = positive.any(dim=1) & negative.any(dim=1)
        if bool(valid.any()):
            hardest_positive = distances.masked_fill(~positive, -torch.inf).max(dim=1).values[valid]
            hardest_negative = distances.masked_fill(~negative, torch.inf).min(dim=1).values[valid]
            loss = F.relu(hardest_positive - hardest_negative + margin).mean()
        else:
            loss = features[0, 0] * 0.0
    return loss, int(valid.sum())


class FMEGObjective:
    """First-order MAML approximation adapting only local/score/fusion weights.

    Temporary weights retain an identity derivative to their original parameters:
    p' = p - alpha * stop_gradient(dL_inner/dp). Thus an outer gradient with
    respect to p equals that with respect to p', with no inner Hessian term.
    Backbone/classifier parameters remain original objects in the functional map;
    they may receive ordinary base/outer gradients but are never inner-adapted.
    """

    def __init__(self, inner_lr=0.001, meta_weight=1.0, heldout_cue_weight=1.0,
                 inner_loop=True, triplet_margin=0.3, matching_temperature=0.1,
                 target_temperature=0.1, weight_temperature=1.0):
        self.inner_lr = _nonnegative("inner_lr", inner_lr)
        self.meta_weight = _nonnegative("meta_weight", meta_weight)
        self.heldout_cue_weight = _nonnegative("heldout_cue_weight", heldout_cue_weight)
        self.triplet_margin = _nonnegative("triplet_margin", triplet_margin)
        if not isinstance(inner_loop, bool):
            raise ValueError("inner_loop must be boolean.")
        self.inner_loop = inner_loop
        self.temperatures = {
            "matching_temperature": _temperature("matching_temperature", matching_temperature),
            "target_temperature": _temperature("target_temperature", target_temperature),
            "weight_temperature": _temperature("weight_temperature", weight_temperature),
        }

    def __call__(self, model, inner_batch, heldout_batch, *, base_loss_fn, epoch):
        if not torch.is_grad_enabled():
            raise RuntimeError("FMEG training requires autograd to be enabled.")
        if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            raise ValueError("Functional FMEG currently requires the unwrapped single-device model.")
        parameters = dict(model.named_parameters())
        if not parameters:
            raise ValueError("FMEG requires a model with parameters.")
        device = next(iter(parameters.values())).device
        inner_batch = _batch(inner_batch, device, "inner_batch")
        heldout_batch = _batch(heldout_batch, device, "heldout_batch")
        # Cloning buffers for both forwards also protects unusual backbones with
        # running statistics; no full model copy or state restoration is needed.
        inner_buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
        inner_output = torch.func.functional_call(model, (parameters, inner_buffers), (inner_batch["images"],), strict=True)
        base = base_loss_fn(inner_output, inner_batch, epoch)
        if not isinstance(base, Mapping) or not isinstance(base.get("loss"), torch.Tensor) or base["loss"].ndim != 0:
            raise ValueError("base_loss_fn must return a scalar Tensor under 'loss'.")
        _finite("FMEG base loss", base["loss"])
        temporary = dict(parameters)
        adaptable = [(name, parameter) for name, parameter in parameters.items()
                     if parameter.requires_grad and not name.startswith(("backbone.", "classifier."))]
        adapted_names, maximum_change = [], 0.0
        if self.inner_loop and adaptable and base["loss"].requires_grad:
            gradients = torch.autograd.grad(base["loss"], [parameter for _, parameter in adaptable],
                                            create_graph=False, retain_graph=True, allow_unused=True)
            for (name, parameter), gradient in zip(adaptable, gradients):
                if gradient is None:
                    continue
                _finite(f"inner gradient for {name}", gradient)
                temporary[name] = parameter - self.inner_lr * gradient.detach()
                _finite(f"temporary parameter {name}", temporary[name])
                adapted_names.append(name)
                maximum_change = max(maximum_change, float((temporary[name].detach() - parameter.detach()).abs().max()))
        heldout_buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
        heldout_output = torch.func.functional_call(model, (temporary, heldout_buffers), (heldout_batch["images"],), strict=True)
        triplet, valid_triplets = _triplet(heldout_output, heldout_batch["pids"], self.triplet_margin)
        cue_loss, cue_valid = heldout_output["embedding"].float()[0, 0] * 0.0, 0
        if self.heldout_cue_weight > 0:
            cue = compute_cue_loss(heldout_output["parts"], heldout_output["reliability_logits"],
                                   heldout_batch["pids"], heldout_batch["category_ids"],
                                   heldout_output["global_features"], records=heldout_batch["records"],
                                   **self.temperatures)
            cue_loss, cue_valid = cue["cue_loss"], cue["valid_anchors"]
        meta_loss = triplet + self.heldout_cue_weight * cue_loss
        total = base["loss"] + self.meta_weight * meta_loss
        _finite("FMEG meta loss", meta_loss)
        _finite("FMEG total loss", total)
        return dict(loss=total, base_loss=base["loss"], meta_loss=meta_loss,
                    heldout_triplet_loss=triplet, heldout_cue_loss=cue_loss,
                    heldout_valid_triplets=valid_triplets, heldout_cue_valid_anchors=cue_valid,
                    inner_output=inner_output, heldout_output=heldout_output, base_metrics=base,
                    adapted_parameter_names=adapted_names, adaptation_max_change=maximum_change,
                    temporary_parameters=temporary)

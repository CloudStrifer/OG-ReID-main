"""Train-only structured-memory supervision and post-optimizer updates."""
from __future__ import annotations

import math

import torch

from loss.cmsem_loss import compute_memory_contrastive_loss, compute_memory_cue_loss
from loss.idpel_loss import compute_cue_loss
from processor.idpel import IDPELLossCallback


def _nonnegative_integer(name, value):
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _training_records_only(batch):
    for record in batch.get("records") or ():
        split = record.get("split") if isinstance(record, dict) else record.split
        if split != "train":
            raise ValueError("CMSEM only accepts source training records; query/gallery cannot supervise memory")


def _batch_metadata(memory, batch, device, batch_size):
    labels = {}
    for name in ("pids", "category_ids", "modality_ids"):
        value = batch.get(name)
        if (not isinstance(value, torch.Tensor) or value.shape != (batch_size,) or
                value.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError(f"CMSEM {name} must contain one integer training label per image")
        labels[name] = value.to(device=device, dtype=torch.long)
    pids, categories, modalities = (labels[name] for name in ("pids", "category_ids", "modality_ids"))
    if bool(((pids < 0) | (pids >= memory.num_identities)).any()):
        raise ValueError("CMSEM identity labels are outside the source training memory")
    if bool(((modalities < 0) | (modalities >= memory.num_modalities)).any()):
        raise ValueError("CMSEM modality labels are outside the source training memory")
    if not torch.equal(categories, memory.identity_categories[pids]):
        raise ValueError("CMSEM category labels do not match the registered training identities")
    if bool((memory.pair_lookup[pids, modalities] < 0).any()):
        raise ValueError("CMSEM batch contains an unregistered identity-modality pair")
    return pids, categories


class CMSEMLossCallback(IDPELLossCallback):
    """Use old prototypes first, then update only after a successful step.

    Cue is selected independently for each image: memory when legal, otherwise
    batch. Each valid image contributes exactly once. The memory has its own
    warmup, and remains completely empty before that warmup ends.
    """

    def __init__(self, memory, *, memory_weight=1.0, memory_warmup_epochs=5,
                 hard_negatives=4, cross_category_negatives=2, memory_temperature=0.07,
                 **idpel_options):
        super().__init__(**idpel_options)
        self.memory = memory
        self.memory_weight = float(memory_weight)
        if not math.isfinite(self.memory_weight) or self.memory_weight < 0:
            raise ValueError("memory_weight must be finite and nonnegative")
        self.memory_warmup_epochs = _nonnegative_integer("memory_warmup_epochs", memory_warmup_epochs)
        self.hard_negatives = _nonnegative_integer("hard_negatives", hard_negatives)
        self.cross_category_negatives = _nonnegative_integer("cross_category_negatives", cross_category_negatives)
        self.memory_temperature = float(memory_temperature)
        if (not math.isfinite(self.memory_temperature) or self.memory_temperature <= 0 or
                self.memory_temperature > torch.finfo(torch.float32).max or
                torch.tensor(self.memory_temperature, dtype=torch.float32).item() == 0):
            raise ValueError("memory_temperature must be finite and positive in float32")

    def __call__(self, output, batch, epoch, *, excluded_identities=None, excluded_modalities=None):
        _training_records_only(batch)
        parts = output["parts"]
        batch_size = parts.shape[0]
        pids, categories = _batch_metadata(self.memory, batch, parts.device, batch_size)
        zero = output["embedding"].float()[0, 0] * 0.0
        cue_zero = output["reliability_logits"].float()[0, 0] * 0.0
        memory_active = epoch > self.memory_warmup_epochs
        cue_active = self.reliability_enabled and self.cue_weight > 0 and epoch > self.cue_warmup_epochs
        cue_loss, mem_loss = cue_zero, zero
        valid_cue = memory_cue_count = batch_cue_count = valid_parts = valid_mem = 0
        if cue_active:
            batch_cue = compute_cue_loss(parts, output["reliability_logits"], pids, categories,
                output["global_features"], records=batch.get("records"), **self.temperatures)
            if memory_active:
                memory_cue = compute_memory_cue_loss(parts, output["reliability_logits"],
                    pids, categories, output["embedding"], self.memory,
                    hard_negatives=self.hard_negatives, excluded_identities=excluded_identities,
                    excluded_modalities=excluded_modalities, **self.temperatures)
                memory_mask = memory_cue["valid_mask"]
                fallback_mask = ~memory_mask & batch_cue["valid_mask"]
                selected = torch.where(memory_mask, memory_cue["per_anchor_loss"], batch_cue["per_anchor_loss"])
                valid = memory_mask | fallback_mask
                memory_cue_count = int(memory_mask.sum())
            else:
                fallback_mask = batch_cue["valid_mask"]
                valid, selected = fallback_mask, batch_cue["per_anchor_loss"]
            batch_cue_count = int(fallback_mask.sum())
            valid_cue = int(valid.sum())
            valid_parts = valid_cue * parts.shape[1]
            if valid_cue:
                cue_loss = selected[valid].mean()
        if memory_active and self.memory_weight > 0:
            mem = compute_memory_contrastive_loss(output["embedding"], pids, categories, self.memory,
                hard_negatives=self.hard_negatives, cross_category_negatives=self.cross_category_negatives,
                temperature=self.memory_temperature, excluded_identities=excluded_identities,
                excluded_modalities=excluded_modalities)
            mem_loss, valid_mem = mem["mem_loss"], mem["valid_anchors"]
        return dict(loss=self.cue_weight * cue_loss + self.memory_weight * mem_loss,
            cue_loss=cue_loss, cue_active=float(cue_active), cue_valid_anchors=valid_cue,
            cue_valid_parts=valid_parts, cue_skipped_anchors=batch_size - valid_cue if cue_active else 0,
            cue_memory_valid_anchors=memory_cue_count, cue_batch_valid_anchors=batch_cue_count,
            mem_loss=mem_loss, mem_active=float(memory_active and self.memory_weight > 0),
            mem_valid_anchors=valid_mem,
            mem_skipped_anchors=batch_size - valid_mem if memory_active and self.memory_weight > 0 else 0,
            memory_active=float(memory_active))

    @torch.no_grad()
    def after_optimizer_step(self, output, batch, epoch, *, step_succeeded):
        if not step_succeeded or epoch <= self.memory_warmup_epochs:
            return None
        _training_records_only(batch)
        device = output["embedding"].device
        return self.memory.update(output["embedding"].detach(), output["parts"].detach(),
            batch["pids"].to(device), batch["modality_ids"].to(device),
            category_ids=batch["category_ids"].to(device))


def memory_summary(memory):
    return dict(identities=memory.num_identities, real_identity_modality_pairs=len(memory.modality_pairs),
                feature_dim=memory.feature_dim, num_parts=memory.num_parts,
                global_valid=int(memory.global_valid.sum()), modality_valid=int(memory.modality_valid.sum()),
                part_valid=int(memory.part_valid.sum()), update_steps=int(memory.update_steps),
                global_observations=int(memory.global_counts.sum()), momentum=memory.momentum)


def make_memory(collection, feature_dim, options, device="cpu"):
    """Use only train records, including the actual observed identity/modality pairs."""
    from model.cmsem import StructuredEvidenceMemory
    count = len(collection.identity_to_label)
    categories, domains, pairs = [-1] * count, [-1] * count, set()
    for record in collection.train_records:
        pid = collection.identity_to_label[record.identity_key]
        category = collection.category_to_label[record.category]
        domain = collection.domain_to_label[record.dataset]
        if categories[pid] not in (-1, category) or domains[pid] not in (-1, domain):
            raise ValueError("A training identity has inconsistent category/domain metadata")
        categories[pid], domains[pid] = category, domain
        pairs.add((pid, collection.modality_to_label[record.modality]))
    return StructuredEvidenceMemory(count, feature_dim, categories, sorted(pairs),
        num_modalities=len(collection.modality_to_label), num_parts=6,
        momentum=options["momentum"], identity_domains=domains).to(device)

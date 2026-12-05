"""Batch-only IDPEL supervision; no memory or test labels are consulted."""
from __future__ import annotations

import math

import torch

from loss.idpel_loss import compute_cue_loss


class IDPELLossCallback:
    """Add Cue after identity warmup (epoch numbering starts at one).

    Fusion and the local queries still receive ID/Triplet gradients during
    warmup. Only Cue supervision/mining is delayed. The v1 Cue mining policy
    excludes observations sharing the same original image/capture group.
    """

    def __init__(self, cue_weight=1.0, cue_warmup_epochs=5,
                 matching_temperature=0.1, target_temperature=0.1,
                 weight_temperature=1.0, reliability_enabled=True):
        self.cue_weight = float(cue_weight)
        if not math.isfinite(self.cue_weight) or self.cue_weight < 0:
            raise ValueError("cue_weight must be finite and nonnegative")
        if (isinstance(cue_warmup_epochs, bool) or
                int(cue_warmup_epochs) != cue_warmup_epochs or cue_warmup_epochs < 0):
            raise ValueError("cue_warmup_epochs must be a nonnegative integer")
        self.cue_warmup_epochs = int(cue_warmup_epochs)
        self.reliability_enabled = bool(reliability_enabled)
        self.temperatures = dict(matching_temperature=float(matching_temperature),
                                 target_temperature=float(target_temperature),
                                 weight_temperature=float(weight_temperature))
        if any(not math.isfinite(t) or t <= 0 for t in self.temperatures.values()):
            raise ValueError("Cue temperatures must be finite and positive")

    def __call__(self, output, batch, epoch):
        batch_size = len(batch["pids"])
        active = (self.reliability_enabled and self.cue_weight > 0 and
                  epoch > self.cue_warmup_epochs)
        if not active:
            zero = output["reliability_logits"].float().sum() * 0.0
            return dict(loss=zero, cue_loss=zero, cue_valid_anchors=0,
                        cue_valid_parts=0, cue_skipped_anchors=0, cue_active=0.0)
        cue = compute_cue_loss(output["parts"], output["reliability_logits"],
            batch["pids"], batch["category_ids"].to(output["parts"].device),
            output["global_features"], records=batch.get("records"), **self.temperatures)
        return dict(loss=self.cue_weight * cue["cue_loss"], cue_loss=cue["cue_loss"],
                    cue_valid_anchors=cue["valid_anchors"], cue_valid_parts=cue["valid_parts"],
                    cue_skipped_anchors=batch_size - cue["valid_anchors"], cue_active=1.0)

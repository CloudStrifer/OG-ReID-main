"""A shared global ReID baseline with one consistent retrieval embedding."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class GlobalReIDBaseline(nn.Module):
    """One classifier on the projection-before global visual feature.

    The classifier consumes the raw backbone global feature. Retrieval and
    triplet learning use its L2-normalized form, in both train and eval modes.
    There are no species heads, added CLS tokens, or training-only embeddings.
    Backbone freezing is controlled by the caller through requires_grad_().
    """

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        feature_dim = getattr(backbone, "embed_dim", None)
        if not isinstance(feature_dim, int) or feature_dim < 1:
            raise ValueError("The backbone must expose a positive embed_dim")
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        outputs = self.backbone(images)
        features = outputs["global"]
        if features.ndim != 2 or features.shape[-1] != self.feature_dim:
            raise ValueError("The backbone global output must have shape [batch, embed_dim]")
        return {
            "embedding": F.normalize(features, p=2, dim=-1),
            "features": features,
            "logits": self.classifier(features),
            "patches": outputs["patches"],
            "grid_size": outputs["grid_size"],
        }

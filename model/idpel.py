"""Identity-discriminative part evidence extraction and global/part fusion.

Six learnable queries have a soft spatial prior: top/middle/bottom horizontal
stripes followed by left/middle/right vertical stripes. Every query can attend
to every real patch. This module contains no identity labels, memory, or episodes;
the training loop supplies identity-relation supervision to its returned weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _grid_size(grid_size: Sequence[int]) -> tuple[int, int]:
    if not isinstance(grid_size, (tuple, list, torch.Size)) or len(grid_size) != 2:
        raise ValueError("grid_size must be a (height, width) pair of positive integers")
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1 for value in grid_size):
        raise ValueError("grid_size must contain positive integers")
    return int(grid_size[0]), int(grid_size[1])


def _finite_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    if value > torch.finfo(torch.float32).max:
        raise ValueError(f"{name} must be representable as a finite float32 value")
    float32_value = torch.tensor(value, dtype=torch.float32).item()
    if value > 0 and float32_value == 0:
        raise ValueError(f"{name} must remain positive when represented as float32")
    if name == "region_bias_strength" and value > torch.finfo(torch.float32).max / 4:
        # Normalized distance to a stripe is <=2/3; (3*distance)^2 is <=4.
        raise ValueError("region_bias_strength is too large for finite float32 spatial biases")
    return value


def soft_region_bias(
    grid_size: Sequence[int],
    strength: float = 2.0,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return finite [6, H*W] logits biases in row-major patch order.

    Coordinates use patch centers in [0,1]. A stripe spans exactly one third
    of the height or width, even when the patch grid is not divisible by three.
    Bias is zero inside a stripe and -strength*(3*distance_to_stripe)^2 outside.
    This is a soft preference, never an attention mask or crop.
    """
    height, width = _grid_size(grid_size)
    strength = _finite_positive(strength, "region_bias_strength", allow_zero=True)
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    lower = torch.arange(3, device=device, dtype=torch.float32).unsqueeze(1) / 3.0
    upper = lower + 1.0 / 3.0

    def stripe_bias(coordinates: torch.Tensor) -> torch.Tensor:
        coordinates = coordinates.reshape(1, -1)
        distance = F.relu(lower - coordinates) + F.relu(coordinates - upper)
        return -strength * (3.0 * distance).square()

    return torch.cat((stripe_bias(yy), stripe_bias(xx)), dim=0)


class AdditiveCrossAttention(nn.Module):
    """Multi-head cross attention with explicit, differentiable logits biases.

    Attention probabilities are returned in float32 as [B, heads, Q, K].
    Bias shapes [Q,K], [B,Q,K], and broadcastable [B,heads,Q,K] are supported.
    No mask, attention dropout, or train/eval branch is introduced.
    """

    def __init__(self, feature_dim: int, num_heads: int) -> None:
        super().__init__()
        if (not isinstance(feature_dim, int) or isinstance(feature_dim, bool) or feature_dim < 1
                or not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads < 1
                or feature_dim % num_heads):
            raise ValueError("feature_dim and num_heads must be positive integers with feature_dim divisible by num_heads")
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        *, logit_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if any(tensor.ndim != 3 for tensor in (query, key, value)):
            raise ValueError("Cross-attention inputs must be [batch, tokens, feature_dim]")
        batch_size, query_count, dimension = query.shape
        key_count = key.shape[1]
        if (key.shape != value.shape or key.shape[0] != batch_size
                or key.shape[2] != dimension or dimension != self.feature_dim
                or query_count < 1 or key_count < 1):
            raise ValueError("Cross-attention query/key/value dimensions do not match")

        def split_heads(tensor: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
            return projection(tensor).reshape(batch_size, tensor.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(query, self.q_proj)
        k = split_heads(key, self.k_proj)
        v = split_heads(value, self.v_proj)
        # Casting only the matmul result is too late under fp16 autocast: QK
        # may already have overflowed. Keep this small logits path in float32.
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) * self.scale
        if logit_bias is not None:
            if logit_bias.ndim == 2 and tuple(logit_bias.shape) == (query_count, key_count):
                bias = logit_bias[None, None, :, :]
            elif logit_bias.ndim == 3 and tuple(logit_bias.shape) == (batch_size, query_count, key_count):
                bias = logit_bias[:, None, :, :]
            elif (logit_bias.ndim == 4 and logit_bias.shape[0] in (1, batch_size)
                  and logit_bias.shape[1] in (1, self.num_heads)
                  and tuple(logit_bias.shape[2:]) == (query_count, key_count)):
                bias = logit_bias
            else:
                raise ValueError("Cross-attention logit_bias shape does not match [B, heads, Q, K]")
            scores = scores + bias.to(device=scores.device, dtype=scores.dtype)
        attention = scores.softmax(dim=-1)
        attended = (attention.to(v.dtype) @ v).transpose(1, 2).reshape(batch_size, query_count, dimension)
        return self.out_proj(attended), attention


class IDPELReID(nn.Module):
    """Six local candidates, learned reliability, and a single ReID descriptor.

    Raw backbone patches receive a LayerNorm before Part-to-Patch attention;
    its outputs receive another LayerNorm to form ``parts``. Global-to-Part
    attention has separate LayerNorms for the global query and local key/values.
    The reliability MLP consumes [part; raw_global], not attention heatmaps.
    Final features are LayerNorm(W_f[raw_global; attended_parts]); classifier
    consumes these features, while retrieval/triplet use their L2 normalization.

    Forward accepts only images. Training and inference share all feature paths.
    ``part_attention`` is head-averaged [B,6,N]; ``fusion_attention`` retains
    heads [B,heads,1,6]. Neither is detached, so diagnostics can inspect gradients.
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        *,
        num_heads: int = 8,
        reliability_enabled: bool = True,
        weight_temperature: float = 1.0,
        region_bias_strength: float = 2.0,
        reliability_hidden_dim: int | None = None,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        feature_dim = getattr(backbone, "embed_dim", None)
        if not isinstance(feature_dim, int) or isinstance(feature_dim, bool) or feature_dim < 1:
            raise ValueError("The backbone must expose a positive integer embed_dim")
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(reliability_enabled, bool):
            raise ValueError("reliability_enabled must be a boolean")
        if reliability_hidden_dim is None:
            reliability_hidden_dim = max(32, feature_dim // 2)
        if (not isinstance(reliability_hidden_dim, int) or isinstance(reliability_hidden_dim, bool)
                or reliability_hidden_dim < 1):
            raise ValueError("reliability_hidden_dim must be a positive integer")
        weight_temperature = _finite_positive(weight_temperature, "weight_temperature")
        region_bias_strength = _finite_positive(region_bias_strength, "region_bias_strength", allow_zero=True)
        epsilon = _finite_positive(epsilon, "epsilon")
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.num_parts = 6
        self.reliability_enabled = reliability_enabled
        self.weight_temperature = weight_temperature
        self.region_bias_strength = region_bias_strength
        self.epsilon = epsilon
        self.config = {
            "num_heads": num_heads, "reliability_enabled": reliability_enabled,
            "weight_temperature": weight_temperature, "region_bias_strength": region_bias_strength,
            "reliability_hidden_dim": reliability_hidden_dim, "epsilon": epsilon,
        }
        self.part_queries = nn.Parameter(torch.empty(1, self.num_parts, feature_dim))
        nn.init.normal_(self.part_queries, std=0.02)
        self.part_query_norm = nn.LayerNorm(feature_dim)
        self.patch_norm = nn.LayerNorm(feature_dim)
        self.part_attention_layer = AdditiveCrossAttention(feature_dim, num_heads)
        self.part_output_norm = nn.LayerNorm(feature_dim)
        self.reliability_head = nn.Sequential(
            nn.Linear(2 * feature_dim, reliability_hidden_dim),
            nn.GELU(),
            nn.Linear(reliability_hidden_dim, 1),
        )
        if not reliability_enabled:
            self.reliability_head.requires_grad_(False)
        self.fusion_query_norm = nn.LayerNorm(feature_dim)
        self.fusion_part_norm = nn.LayerNorm(feature_dim)
        self.fusion_attention_layer = AdditiveCrossAttention(feature_dim, num_heads)
        self.fusion_projection = nn.Linear(2 * feature_dim, feature_dim)
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def _backbone_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        outputs = self.backbone(images)
        if not isinstance(outputs, Mapping) or not {"global", "patches", "grid_size"}.issubset(outputs):
            raise ValueError("The backbone must return global, patches, and grid_size")
        global_features, patches = outputs["global"], outputs["patches"]
        if not isinstance(global_features, torch.Tensor) or not isinstance(patches, torch.Tensor):
            raise ValueError("Backbone global/patches outputs must be tensors")
        if global_features.ndim != 2 or patches.ndim != 3:
            raise ValueError("Backbone outputs must be global [B,D] and patches [B,N,D]")
        if (global_features.shape[0] < 1 or patches.shape[0] != global_features.shape[0]
                or global_features.shape[1] != self.feature_dim or patches.shape[2] != self.feature_dim):
            raise ValueError("Backbone global/patches batch or feature dimensions do not match")
        if (not global_features.is_floating_point() or not patches.is_floating_point()
                or global_features.device != patches.device or global_features.dtype != patches.dtype):
            raise ValueError("Backbone global/patches must share a floating-point dtype and device")
        grid_size = _grid_size(outputs["grid_size"])
        if patches.shape[1] != grid_size[0] * grid_size[1]:
            raise ValueError("Patch count must equal grid height * width; do not include CLS or padded tokens")
        for key in ("padding_mask", "patch_padding_mask"):
            padding_mask = outputs.get(key)
            if padding_mask is not None:
                if (not isinstance(padding_mask, torch.Tensor) or padding_mask.dtype != torch.bool
                        or tuple(padding_mask.shape) != tuple(patches.shape[:2])):
                    raise ValueError(f"{key} must be a boolean [B,N] tensor")
                if padding_mask.any().item():
                    raise ValueError("Padded patch tokens are not supported; supply an unpadded rectangular grid")
        return global_features, patches, grid_size

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        global_features, patches, grid_size = self._backbone_features(images)
        batch_size = global_features.shape[0]
        queries = self.part_query_norm(self.part_queries.expand(batch_size, -1, -1))
        normalized_patches = self.patch_norm(patches)
        region_bias = soft_region_bias(grid_size, self.region_bias_strength, device=patches.device)
        local_features, part_attention = self.part_attention_layer(
            queries, normalized_patches, normalized_patches, logit_bias=region_bias,
        )
        parts = self.part_output_norm(local_features)
        if self.reliability_enabled:
            repeated_global = global_features.unsqueeze(1).expand(-1, self.num_parts, -1)
            reliability_logits = self.reliability_head(torch.cat((parts, repeated_global), dim=-1)).squeeze(-1).float()
            centered_logits = reliability_logits - reliability_logits.max(dim=-1, keepdim=True).values
            reliability_weights = (centered_logits / self.weight_temperature).softmax(dim=-1)
            reliability_bias = (reliability_weights + self.epsilon).log().unsqueeze(1)
        else:
            reliability_logits = torch.zeros(batch_size, self.num_parts, device=parts.device, dtype=torch.float32)
            reliability_weights = torch.full_like(reliability_logits, 1.0 / self.num_parts)
            reliability_bias = None
        normalized_parts = self.fusion_part_norm(parts)
        attended_parts, fusion_attention = self.fusion_attention_layer(
            self.fusion_query_norm(global_features).unsqueeze(1),
            normalized_parts, normalized_parts, logit_bias=reliability_bias,
        )
        features = self.feature_norm(self.fusion_projection(torch.cat((global_features, attended_parts[:, 0]), dim=-1)))
        return {
            "embedding": F.normalize(features, p=2, dim=-1),
            "features": features,
            "logits": self.classifier(features),
            "patches": patches,
            "grid_size": grid_size,
            "parts": parts,
            "reliability_logits": reliability_logits,
            "reliability_weights": reliability_weights,
            "part_attention": part_attention.mean(dim=1),
            "fusion_attention": fusion_attention,
            "global_features": global_features,
        }

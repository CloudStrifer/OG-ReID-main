"""Pure-Torch, torchvision-format ImageNet ViT-B/16 visual encoder.

Supported pretrained format: ViT_B_16_Weights.IMAGENET1K_V1, native 224px,
https://github.com/pytorch/vision/blob/main/torchvision/models/vision_transformer.py
The implementation preserves its visual key layout and forward mathematics;
no torchvision/timm import or network download is performed. Classification
heads are validated and discarded. Rectangular inputs interpolate patch positions.

This is a backbone/pretraining variant comparison with CLIP: GELU, LayerNorm
epsilon, patch-convolution bias, pre-transformer normalization and recommended
input normalization differ, so it does not isolate pretraining provenance alone.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


_FORMAT = "torchvision_vit_b_16_imagenet1k_v1"
_OFFICIAL_HASH_PREFIX = "c867db91"
_LEGACY_MLP = re.compile(r"^(encoder\.layers\.encoder_layer_\d+\.mlp\.)linear_([12])\.(weight|bias)$")
_CLASSIFIER_KEYS = {"heads.head.weight", "heads.head.bias"}


def _unwrap_checkpoint(checkpoint):
    for _ in range(3):
        if not isinstance(checkpoint, Mapping):
            raise TypeError("ImageNet checkpoint must contain a tensor state_dict")
        nested = next((checkpoint[key] for key in ("state_dict", "model")
                       if key in checkpoint and isinstance(checkpoint[key], Mapping)), None)
        if nested is None:
            break
        checkpoint = nested
    if not isinstance(checkpoint, Mapping) or not checkpoint:
        raise TypeError("ImageNet checkpoint must contain a nonempty state_dict")
    return checkpoint


def _visual_state(checkpoint, width):
    normalized, renamed = {}, []
    for source_key, value in _unwrap_checkpoint(checkpoint).items():
        if not isinstance(source_key, str):
            raise TypeError("ImageNet state_dict keys must be strings")
        key = source_key.removeprefix("module.")
        legacy = _LEGACY_MLP.fullmatch(key)
        if legacy is not None:
            key = f"{legacy[1]}{0 if legacy[2] == '1' else 3}.{legacy[3]}"
            renamed.append({"source": source_key, "target": key})
        if key in normalized:
            raise ValueError(f"Duplicate ImageNet key after prefix/legacy conversion: {key}")
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError(f"ImageNet state {source_key} must be a floating-point tensor")
        if not torch.isfinite(value).all().item() or not torch.isfinite(value.float()).all().item():
            raise ValueError(f"ImageNet state {source_key} is not finite in float32")
        normalized[key] = value
    classifier = set(normalized) & _CLASSIFIER_KEYS
    if classifier and classifier != _CLASSIFIER_KEYS:
        raise RuntimeError("ImageNet classifier must provide both heads.head.weight and heads.head.bias")
    if classifier:
        expected = {"heads.head.weight": (1000, width), "heads.head.bias": (1000,)}
        for key, shape in expected.items():
            if tuple(normalized[key].shape) != shape:
                raise RuntimeError(f"Expected the torchvision 1000-class {key} {shape}, got {tuple(normalized[key].shape)}")
    return {key: value for key, value in normalized.items() if key not in _CLASSIFIER_KEYS}, sorted(classifier), renamed


class _EncoderBlock(nn.Module):
    def __init__(self, width, heads, mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=attention_dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, width), nn.Dropout(dropout),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.normal_(layer.bias, std=1e-6)

    def forward(self, tokens):
        normalized = self.ln_1(tokens)
        residual = tokens + self.dropout(self.self_attention(normalized, normalized, normalized, need_weights=False)[0])
        return residual + self.mlp(self.ln_2(residual))


class _Encoder(nn.Module):
    def __init__(self, token_count, width, layers, heads, mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.empty(1, token_count, width))
        nn.init.normal_(self.pos_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.Sequential(OrderedDict(
            (f"encoder_layer_{index}", _EncoderBlock(width, heads, mlp_dim, dropout, attention_dropout))
            for index in range(layers)
        ))
        self.ln = nn.LayerNorm(width, eps=1e-6)

    def forward(self, tokens, positions):
        return self.ln(self.layers(self.dropout(tokens + positions)))


class ImageNetVisionBackbone(nn.Module):
    """Single-CLS torchvision ViT features with no ImageNet classifier attached."""

    def __init__(
        self, input_resolution: int = 224, patch_size: int = 16, width: int = 768,
        layers: int = 12, heads: int = 12, mlp_dim: int = 3072,
        dropout: float = 0.0, attention_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dimensions = (input_resolution, patch_size, width, layers, heads, mlp_dim)
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in dimensions):
            raise ValueError("ImageNet ViT architecture dimensions must be positive integers")
        if input_resolution % patch_size or width % heads:
            raise ValueError("input_resolution must divide by patch_size, and width by heads")
        for name, value in (("dropout", dropout), ("attention_dropout", attention_dropout)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0,1)")
        self.config = {
            "input_resolution": input_resolution, "patch_size": patch_size, "width": width,
            "layers": layers, "heads": heads, "mlp_dim": mlp_dim,
            "dropout": float(dropout), "attention_dropout": float(attention_dropout),
        }
        self.input_resolution, self.patch_size, self.embed_dim = input_resolution, patch_size, width
        side = input_resolution // patch_size
        self.native_grid_size = (side, side)
        self.conv_proj = nn.Conv2d(3, width, patch_size, stride=patch_size, bias=True)
        nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / (3 * patch_size * patch_size)))
        nn.init.zeros_(self.conv_proj.bias)
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.encoder = _Encoder(side * side + 1, width, layers, heads, mlp_dim, dropout, attention_dropout)
        self.load_report: dict[str, Any] = {}

    @property
    def conv1(self):
        """Training-snapshot compatibility without registering duplicate keys."""
        return self.conv_proj

    def load_visual_state_dict(self, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
        visual, ignored, renamed = _visual_state(checkpoint, self.embed_dim)
        expected = self.state_dict()
        missing, unexpected = sorted(set(expected) - set(visual)), sorted(set(visual) - set(expected))
        mismatches = [
            {"key": key, "expected": list(expected[key].shape), "actual": list(visual[key].shape)}
            for key in sorted(set(expected) & set(visual)) if expected[key].shape != visual[key].shape
        ]
        if missing or unexpected or mismatches:
            raise RuntimeError(f"Incompatible ImageNet visual checkpoint: missing={missing}, unexpected={unexpected}, shape_mismatches={mismatches}")
        loaded_numel = sum(value.numel() for value in visual.values())
        expected_numel = sum(value.numel() for value in expected.values())
        self.load_state_dict(visual, strict=True)
        report = {
            "visual_keys_loaded": len(visual), "visual_keys_expected": len(expected),
            "visual_numel_loaded": loaded_numel, "visual_numel_expected": expected_numel,
            "key_coverage": len(visual) / len(expected), "numel_coverage": loaded_numel / expected_numel,
            "missing_keys": missing, "unexpected_keys": unexpected, "shape_mismatches": mismatches,
            "ignored_classifier_keys": ignored, "ignored_classifier_key_count": len(ignored),
            "ignored_nonvisual_keys": ignored, "ignored_nonvisual_key_count": len(ignored),
            "renamed_legacy_mlp_keys": renamed, "weight_format": _FORMAT,
        }
        self.load_report = report
        return report

    @classmethod
    def from_pretrained(cls, path: str | Path):
        """Strictly load local torchvision ImageNet-1K V1 ViT-B/16 weights.

        A missing file is an error, never a request to download or initialize a
        random control. Shape/format compatibility alone cannot prove provenance;
        the report separately records the official filename's SHA256-prefix match.
        """
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Local ImageNet pretrained weights are pending/missing: {path}")
        checkpoint = _unwrap_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
        visual, _, _ = _visual_state(checkpoint, 768)
        for key, shape in {
            "conv_proj.weight": (768, 3, 16, 16), "conv_proj.bias": (768,),
            "class_token": (1, 1, 768), "encoder.pos_embedding": (1, 197, 768),
        }.items():
            actual = tuple(visual[key].shape) if key in visual else None
            if actual != shape:
                raise RuntimeError(f"Expected torchvision ImageNet ViT-B/16 {key} {shape}, got {actual}")
        model = cls().cpu().float()
        report = model.load_visual_state_dict(checkpoint)
        model.eval()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        checksum = digest.hexdigest()
        report.update({
            "path": str(path), "file_size_bytes": path.stat().st_size, "sha256": checksum,
            "source_format": "torchvision_state_dict", "architecture": "torchvision ImageNet ViT-B/16",
            "config": dict(model.config), "dtype": "float32", "device": "cpu",
            "official_weight_name": "ViT_B_16_Weights.IMAGENET1K_V1",
            "official_sha256_prefix": _OFFICIAL_HASH_PREFIX,
            "official_sha256_prefix_matches": checksum.startswith(_OFFICIAL_HASH_PREFIX),
            "recommended_normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "architecture_details": {"activation": "GELU", "layer_norm_eps": 1e-6,
                                     "patch_conv_bias": True, "pre_transformer_layernorm": False,
                                     "clip_projection": False},
            "comparison_scope": "backbone_and_pretraining_variant; not a pretraining-only causal comparison",
            "reference_source": "https://github.com/pytorch/vision/blob/main/torchvision/models/vision_transformer.py",
        })
        model.load_report = report
        return model, report

    def _positions(self, grid_size, tokens):
        positions = self.encoder.pos_embedding
        if grid_size == self.native_grid_size:
            return positions.to(device=tokens.device, dtype=tokens.dtype)
        height, width = self.native_grid_size
        patch_positions = positions[:, 1:].reshape(1, height, width, self.embed_dim).permute(0, 3, 1, 2)
        patch_positions = F.interpolate(patch_positions.float(), size=grid_size, mode="bicubic", align_corners=False)
        patch_positions = patch_positions.permute(0, 2, 3, 1).reshape(1, -1, self.embed_dim)
        positions = torch.cat((positions[:, :1], patch_positions.to(positions.dtype)), dim=1)
        return positions.to(device=tokens.device, dtype=tokens.dtype)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("ImageNet ViT images must have shape [B,3,H,W]")
        height, width = images.shape[-2:]
        if (height < self.patch_size or width < self.patch_size
                or height % self.patch_size or width % self.patch_size):
            raise ValueError("ImageNet ViT height and width must be positive multiples of patch_size")
        if not images.is_floating_point():
            raise TypeError("ImageNet ViT inputs must be preprocessed floating-point tensors")
        patches = self.conv_proj(images.to(dtype=self.conv_proj.weight.dtype))
        grid_size = (patches.shape[-2], patches.shape[-1])
        tokens = patches.flatten(2).transpose(1, 2)
        # Preserve torchvision's dtype promotion under autocast: the learned
        # class token remains FP32 when the patch convolution is autocast.
        tokens = torch.cat((self.class_token.expand(tokens.shape[0], -1, -1), tokens), dim=1)
        tokens = self.encoder(tokens, self._positions(grid_size, tokens))
        return {"global": tokens[:, 0], "patches": tokens[:, 1:], "grid_size": grid_size}

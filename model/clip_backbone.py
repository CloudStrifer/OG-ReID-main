"""OpenAI CLIP visual ViT with explicit global and patch-token outputs.

The visual layers follow https://github.com/openai/CLIP/blob/main/clip/model.py
(source blob 232b7792eb97440642547bd462cf128df9243933), copyright OpenAI,
MIT licensed; see licenses/CLIP-LICENSE.txt.  Changes add strict local loading,
rectangular positional interpolation, and tokens for downstream ReID modules.
This module never downloads weights; the returned backbone contains no text encoder.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm(nn.LayerNorm):
    """Use float32 LayerNorm arithmetic, as in the original CLIP model."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return super().forward(x.float()).to(dtype)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.ln_1(x)
        x = x + self.attn(normalized, normalized, normalized, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int) -> None:
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[
            ResidualAttentionBlock(width, heads) for _ in range(layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resblocks(x)


def _read_local_checkpoint(path: Path) -> tuple[Mapping[str, Any], str]:
    """Extract tensors from a local OpenAI JIT archive or a safe state dict."""
    try:
        scripted = torch.jit.load(str(path), map_location="cpu").eval()
    except (RuntimeError, ValueError):
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        source_format = "state_dict"
    else:
        # Execute no JIT graph: original archives contain CUDA/device constants.
        checkpoint = scripted.state_dict()
        source_format = "torchscript"
    for _ in range(3):
        if not isinstance(checkpoint, Mapping):
            raise TypeError("CLIP checkpoint must contain a tensor state_dict")
        nested = next((checkpoint[key] for key in ("state_dict", "model")
                       if key in checkpoint and isinstance(checkpoint[key], Mapping)), None)
        if nested is None:
            break
        checkpoint = nested
    if not isinstance(checkpoint, Mapping) or not checkpoint:
        raise TypeError("CLIP checkpoint must contain a nonempty state_dict")
    return checkpoint, source_format


def _visual_state(checkpoint: Mapping[str, Any]) -> tuple[dict[str, torch.Tensor], list[str]]:
    normalized = {}
    for key, value in checkpoint.items():
        if not isinstance(key, str):
            raise TypeError("CLIP state_dict keys must be strings")
        key = key.removeprefix("module.")
        if key in normalized:
            raise ValueError(f"Duplicate checkpoint key after removing module prefix: {key}")
        normalized[key] = value
    has_visual_prefix = any(key.startswith("visual.") for key in normalized)
    if has_visual_prefix:
        selected = {key.removeprefix("visual."): value for key, value in normalized.items()
                    if key.startswith("visual.")}
        ignored = sorted(key for key in normalized if not key.startswith("visual."))
    else:
        # A visual-only state dict already has the native visual-layer names.
        selected = normalized
        ignored = []
    non_tensors = sorted(key for key, value in selected.items() if not isinstance(value, torch.Tensor))
    if non_tensors:
        raise TypeError(f"Visual state_dict has non-tensor entries: {non_tensors}")
    return selected, ignored


class ClipVisionBackbone(nn.Module):
    """CLIP visual encoder; defaults exactly describe OpenAI ViT-B/16.

    ``global`` is ln_post(CLS), before CLIP's learned 768-to-512 projection.
    ``patches`` applies the same ln_post to each contextualized patch token;
    this extension does not feed patches back into the canonical CLS path.
    ``projected`` matches the original visual encoder's unnormalized output.
    Images must already have the requested normalization and spatial size.
    """

    def __init__(
        self,
        input_resolution: int = 224,
        patch_size: int = 16,
        width: int = 768,
        layers: int = 12,
        heads: int = 12,
        output_dim: int = 512,
    ) -> None:
        super().__init__()
        values = (input_resolution, patch_size, width, layers, heads, output_dim)
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in values):
            raise ValueError("All CLIP architecture dimensions must be positive integers")
        if input_resolution % patch_size or width % heads:
            raise ValueError("input_resolution must divide by patch_size, and width by heads")
        self.config = {
            "input_resolution": input_resolution, "patch_size": patch_size,
            "width": width, "layers": layers, "heads": heads, "output_dim": output_dim,
        }
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.embed_dim = width
        self.output_dim = output_dim
        side = input_resolution // patch_size
        self.native_grid_size = (side, side)
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(side * side + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
        self.load_report: dict[str, Any] = {}

    @classmethod
    def from_pretrained(cls, path: str | Path) -> tuple[ClipVisionBackbone, dict[str, Any]]:
        """Load every OpenAI ViT-B/16 visual tensor strictly, on CPU float32.

        Full CLIP JIT/state dictionaries and visual-only state dictionaries are
        accepted. Text tensors from a full CLIP checkpoint are counted as ignored;
        missing, extra, or differently shaped visual tensors are hard failures.
        No executable training checkpoint pickle fallback is used.
        """
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Local CLIP checkpoint does not exist: {path}")
        checkpoint, source_format = _read_local_checkpoint(path)
        visual, ignored = _visual_state(checkpoint)
        del checkpoint
        # Reject another CLIP architecture before allocating a full ViT-B/16.
        for key, shape in {
            "conv1.weight": (768, 3, 16, 16),
            "class_embedding": (768,),
            "positional_embedding": (197, 768),
            "proj": (768, 512),
        }.items():
            actual = tuple(visual[key].shape) if key in visual else None
            if actual != shape:
                raise RuntimeError(f"Expected OpenAI CLIP ViT-B/16 {key} {shape}, got {actual}")
        model = cls().cpu().float()
        report = model.load_visual_state_dict(visual)
        model.eval()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        report.update({
            "path": str(path), "file_size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(), "source_format": source_format,
            "architecture": "OpenAI CLIP ViT-B/16", "config": dict(model.config),
            "dtype": "float32", "device": "cpu",
            "ignored_nonvisual_key_count": len(ignored), "ignored_nonvisual_keys": ignored,
        })
        model.load_report = report
        return model, report

    def load_visual_state_dict(self, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
        """Strict visual loading for this architecture, without file I/O.

        This also supports small test architectures. Validation happens before
        copying any parameter, so a partial or mismatched checkpoint cannot
        silently leave a partly pretrained encoder behind.
        """
        visual, ignored = _visual_state(checkpoint)
        expected = self.state_dict()
        missing = sorted(set(expected) - set(visual))
        unexpected = sorted(set(visual) - set(expected))
        mismatches = [
            {"key": key, "expected": list(expected[key].shape), "actual": list(visual[key].shape)}
            for key in sorted(set(expected) & set(visual))
            if expected[key].shape != visual[key].shape
        ]
        if missing or unexpected or mismatches:
            raise RuntimeError(
                f"Incompatible CLIP visual checkpoint: missing={missing}, unexpected={unexpected}, "
                f"shape_mismatches={mismatches}"
            )
        loaded_numel = sum(value.numel() for value in visual.values())
        expected_numel = sum(value.numel() for value in expected.values())
        self.load_state_dict(visual, strict=True)
        report = {
            "visual_keys_loaded": len(visual), "visual_keys_expected": len(expected),
            "visual_numel_loaded": loaded_numel, "visual_numel_expected": expected_numel,
            "key_coverage": len(visual) / len(expected),
            "numel_coverage": loaded_numel / expected_numel,
            "missing_keys": missing, "unexpected_keys": unexpected,
            "shape_mismatches": mismatches,
            "ignored_nonvisual_key_count": len(ignored), "ignored_nonvisual_keys": ignored,
        }
        self.load_report = report
        return report

    def _position_embedding(self, grid_size: tuple[int, int], x: torch.Tensor) -> torch.Tensor:
        if grid_size == self.native_grid_size:
            return self.positional_embedding.to(device=x.device, dtype=x.dtype)
        grid_h, grid_w = self.native_grid_size
        spatial = self.positional_embedding[1:].reshape(grid_h, grid_w, self.embed_dim)
        spatial = spatial.permute(2, 0, 1).unsqueeze(0)
        spatial = F.interpolate(spatial.float(), size=grid_size, mode="bicubic", align_corners=False)
        spatial = spatial.squeeze(0).permute(1, 2, 0).reshape(-1, self.embed_dim)
        positions = torch.cat((self.positional_embedding[:1], spatial.to(self.positional_embedding.dtype)), dim=0)
        return positions.to(device=x.device, dtype=x.dtype)

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("CLIP images must have shape [batch, 3, height, width]")
        height, width = images.shape[-2:]
        if height < self.patch_size or width < self.patch_size:
            raise ValueError("CLIP image dimensions must be at least one patch")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("CLIP image height and width must be multiples of patch_size")
        if not images.is_floating_point():
            raise TypeError("CLIP inputs must be preprocessed floating-point tensors")
        x = self.conv1(images.to(dtype=self.conv1.weight.dtype))
        grid_size = (x.shape[-2], x.shape[-1])
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, self.embed_dim, dtype=x.dtype, device=x.device,
        )
        x = torch.cat((cls, x), dim=1)
        x = self.ln_pre(x + self._position_embedding(grid_size, x))
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        global_feature = self.ln_post(x[:, 0, :])
        patch_features = self.ln_post(x[:, 1:, :])
        return {
            "global": global_feature, "patches": patch_features,
            "grid_size": grid_size, "projected": global_feature @ self.proj,
        }

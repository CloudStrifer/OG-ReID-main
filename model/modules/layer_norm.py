
import logging
logger = logging.getLogger(__name__)

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoILayerNorm(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        kernel_size: int = 3,
        stride: int = 1,
        padding: str = "same",
        cls_type: str = "cls",
        kernel_grad: bool = False,
        shape: list = [16, 16],
        hidden_dim: int = 768,
        device: str = "cuda",
    ):
        super(RoILayerNorm, self).__init__()
        self.eps = eps

        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride

        if not kernel_grad:
            self.register_buffer(
                "kernel",
                torch.ones(
                    (hidden_dim, 1, kernel_size, kernel_size),
                    requires_grad=False,
                    device=device,
                ),
            )
        else:
            self.kernel = nn.Parameter(
                torch.ones((hidden_dim, 1, kernel_size, kernel_size), device=device)
            )

        num_times = F.conv2d(
            torch.ones([1, hidden_dim] + shape, device=device),
            self.kernel,
            stride=self.stride,
            padding=self.padding,
            groups=hidden_dim,
        )  # [1, 1, H, W]
        self.register_buffer("num_times", num_times.detach())

        self.cls_type = cls_type

        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features, device=device))
            self.bias = nn.Parameter(torch.zeros(num_features, device=device))
        else:
            self.register_buffer(
                "weight", torch.ones(num_features, requires_grad=False, device=device)
            )
            self.register_buffer(
                "bias", torch.zeros(num_features, requires_grad=False, device=device)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 3, f"[RoILayerNorm] Not Supported tensor dim [{x.dim()}]!"
        tokens = x[:, 1:]
        batch_size, seq_len, hidden_dim = tokens.shape
        H = W = int(math.sqrt(seq_len))

        imgs = (
            tokens.permute(0, 2, 1).reshape(batch_size, hidden_dim, H, W).contiguous()
        )
        imgs_conv = F.conv2d(
            imgs,
            self.kernel,
            stride=self.stride,
            padding=self.padding,
            groups=hidden_dim,
        )  # [B, C, H, W]

        imgs = torch.divide(imgs_conv, self.num_times)  # [B, C, H, W]
        tokens = imgs.reshape(batch_size, hidden_dim, seq_len).permute(0, 2, 1)
        x_metric = torch.cat(
            [
                x[:, :1] if self.cls_type == "cls" else x.mean(dim=1, keepdim=True),
                tokens,
            ],
            dim=1,
        )
        mean = x_metric.mean(dim=-1, keepdim=True)
        var = x_metric.var(dim=-1, keepdim=True, unbiased=False)

        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        out = self.weight * x_norm + self.bias
        return out


class SplitLayerNorm(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        groups: int = 12,
        device: str = "cuda",
    ):
        super(SplitLayerNorm, self).__init__()
        features_block = num_features // groups
        self.features_split = [
            (
                features_block
                if i == groups - 1
                else num_features - (groups - 1) * features_block
            )
            for i in range(groups)
        ]
        self.layer_norms = nn.ModuleList(
            [
                nn.LayerNorm(
                    normalized_shape=hidden_dim,
                    eps=eps,
                    elementwise_affine=affine,
                    device=device,
                )
                for hidden_dim in self.features_split
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_split = torch.split(x, self.features_split, dim=-1)
        x_split = [norm(x_part) for norm, x_part in zip(self.layer_norms, x_split)]
        out = torch.cat(x_split, dim=-1)
        return out


def replace_submodules_roi(
    module: nn.Module, source: nn.Module, target: nn.Module, **kwargs
):
    def load_common_params(module_b, module_c):
        for name, param in module_b.named_parameters():
            if name in ["weight", "bias"]:
                if hasattr(module_c, name):
                    c_param = getattr(module_c, name)
                    if c_param.shape == param.shape:
                        with torch.no_grad():
                            c_param.copy_(param)
                    else:
                        print(
                            f"Warning: shape mismatch for '{name}' in {module_b} and {module_c}"
                        )
                else:
                    logger.info(f"Warning: '{name}' not found in module_c")

    for name, child in module.named_children():
        if isinstance(child, source):
            new_module = target(**kwargs)
            load_common_params(child, new_module)
            setattr(module, name, new_module)
        else:
            replace_submodules_roi(child, source, target, **kwargs)


def replace_submodules_split(
    module: nn.Module, source: nn.Module, target: nn.Module, **kwargs
):
    for name, child in module.named_children():
        if isinstance(child, source):
            new_module = target(**kwargs)
            features_split = new_module.features_split
            weight = child.weight.data.split(features_split, dim=-1)
            bias = child.bias.data.split(features_split, dim=-1)
            for i, norm in enumerate(new_module.layer_norms):
                norm.weight.data.copy_(weight[i])
                norm.bias.data.copy_(bias[i])
            setattr(module, name, new_module)
        else:
            replace_submodules_split(child, source, target, **kwargs)


if __name__ == "__main__":
    roi_norm = SplitLayerNorm(768, groups=12).to("cuda")
    layer_norm = nn.LayerNorm(768).to("cuda")
    x = torch.randn([16, 257, 768]).to("cuda")
    out1 = roi_norm(x)
    out2 = layer_norm(x)

    diff2 = out1 - out2
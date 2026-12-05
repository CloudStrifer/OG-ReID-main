""" Vision Transformer (ViT) in PyTorch

A PyTorch implement of Vision Transformers as described in
'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale' - https://arxiv.org/abs/2010.11929

The official jax code is released and available at https://github.com/google-research/vision_transformer

Status/TODO:
* Models updated to be compatible with official impl. Args added to support backward compat for old PyTorch weights.
* Weights ported from official jax impl for 384x384 base and small models, 16x16 and 32x32 patches.
* Trained (supervised on ImageNet-1k) my custom 'small' patch model to 77.9, 'base' to 79.4 top-1 with this code.
* Hopefully find time and GPUs for SSL or unsupervised pretraining on OpenImages w/ ImageNet fine-tune in future.

Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert

Hacked together by / Copyright 2020 Ross Wightman
"""
import logging
logger = logging.getLogger(__name__)



import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import Meta_bin_gate_ver2

from .common import ResidualAttentionBlock, HybridEmbed, PatchEmbed_overlap


class TransReID(nn.Module):
    """Transformer-based Object Re-Identification"""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        stride_size=16,
        in_chans=3,
        num_classes=1000,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        camera=0,
        view=0,
        drop_path_rate=0.0,
        hybrid_backbone=None,
        norm_layer=nn.LayerNorm,
        local_feature=False,
        sie_xishu=1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = (
            embed_dim  # num_features for consistency with other models
        )
        self.local_feature = local_feature
        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone,
                img_size=img_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            self.patch_embed = PatchEmbed_overlap(
                img_size=img_size,
                patch_size=patch_size,
                stride_size=stride_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )

        num_patches = self.patch_embed.num_patches

        # ===== NEW (Dual-CLS) =========================================

        self.cls_token_g = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token_s = nn.Parameter(torch.zeros(1, 1, embed_dim))  # species-specific
        self.pos_embed_2cls = nn.Parameter(torch.zeros(1, num_patches + 2, embed_dim))
        # =================================================================

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cam_num = camera
        self.view_num = view
        self.sie_xishu = sie_xishu
        # Initialize SIE Embedding
        if camera > 1 and view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera * view, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=0.02)
            print(
                "camera number is : {} and viewpoint number is : {}".format(
                    camera, view
                )
            )
            logger.info("using SIE_Lambda is : {}".format(sie_xishu))
        elif camera > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=0.02)
            logger.debug("camera number is : {}".format(camera))
            logger.info("using SIE_Lambda is : {}".format(sie_xishu))
        elif view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(view, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=0.02)
            logger.debug("viewpoint number is : {}".format(view))
            logger.info("using SIE_Lambda is : {}".format(sie_xishu))

        logger.info("using drop_out rate is : {}".format(drop_rate))
        logger.info("using attn_drop_out rate is : {}".format(attn_drop_rate))
        logger.info("using drop_path rate is : {}".format(drop_path_rate))

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depth)
        ]  # stochastic depth decay rule

        self.blocks = nn.Sequential(
            *[
                ResidualAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        self.norm = norm_layer(embed_dim)

        # Classifier head
        self.fc = (
            nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        )
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.pos_embed, std=0.02)

        # ===== NEW (Dual-CLS init) ====================================
        trunc_normal_(self.cls_token_g, std=0.02)
        trunc_normal_(self.cls_token_s, std=0.02)
        trunc_normal_(self.pos_embed_2cls, std=0.02)
        # ===============================================================

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        # ===== NEW (Dual-CLS) =====
        return {"pos_embed", "cls_token", "cls_token_g", "cls_token_s", "pos_embed_2cls"}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=""):
        self.num_classes = num_classes
        self.fc = (
            nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        )

    def forward_main(self, x, domains=None, **kwargs):
        """
        kwargs:
            dual_cls: bool 开启双CLS
        """
        dual_cls: bool = bool(kwargs.get("dual_cls", True))

        B = x.shape[0]
        x = self.patch_embed(x)

        if not dual_cls:

            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            x = x + self.pos_embed
        else:
            # ===== NEW (Dual-CLS) =====
            cls_g = self.cls_token_g.expand(B, -1, -1)                # [B,1,C]
            cls_s = self.cls_token_s.expand(B, -1, -1)                # [B,1,C]

            x = torch.cat((cls_g, cls_s, x), dim=1)                   # [B,2+N,C]
            x = x + self.pos_embed_2cls

        x = self.pos_drop(x)

        x = self.blocks(x)
        if not isinstance(self.norm, Meta_bin_gate_ver2):
            x = self.norm(x)
        else:
            x = (
                self.norm(
                    x.permute(0, 2, 1).unsqueeze(-1),
                    opt={
                        "param_update": False,
                        "type_running_stats": "general",
                        "each_domain": False,
                        "domains": domains,
                    },
                )
                .squeeze(-1)
                .permute(0, 2, 1)
            )
        return x

    def forward_recover(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        img = x

        x = x + self.pos_embed

        x = self.pos_drop(x)

        x = self.blocks[:-1](x)
        last_features = x
        x = self.blocks[-1](x)
        x = self.norm(x)

        return x, last_features, img[:, 1:]

    def forward_crossidentity_cls(self, x, img_type: str = "img_wo_pos"):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)

        if img_type == "img_wo_pos":
            img = x[:, 1:]

        x = x + self.pos_embed

        if img_type == "img_pos":
            img = x[:, 1:]

        x = self.pos_drop(x)
        x = self.blocks(x)

        if img_type == "deep_feature":
            img = x[:, 1:]

        x = self.norm(x)

        return x, img

    def forward_crossidentity_features(self, x, layer: int = 0):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        x = self.pos_drop(x)
        for i, blk in enumerate(self.blocks):
            if i == layer:
                img = x[:, 1:]
            x = blk(x)
        if layer == len(self.blocks):
            img = x[:, 1:]
        x = self.norm(x)

        return x, img

    def forward_nested(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        x = self.pos_drop(x)

        nested_features = []
        for i, blk in enumerate(self.blocks):
            if i >= len(self.blocks) // 2:
                x = x + nested_features.pop()
            x = blk(x)
            if i < len(self.blocks) // 2:
                nested_features.append(x)
        x = self.norm(x)

        return x

    def forward_domainaugmentation(
        self, x, domain_token: torch.Tensor = None
    ):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed

        domain_tokens = domain_token.expand(B, -1, -1)
        x = torch.cat((x, domain_tokens), dim=1)

        x = self.pos_drop(x)

        x = self.blocks(x)
        x = self.norm(x)

        return x

    def forward_multifeature(self, x, layer: int = 9):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        x = self.pos_drop(x)

        img_tokens = self.blocks[:layer](x)
        x = self.blocks[layer:](img_tokens)

        x = self.norm(x)

        return x, img_tokens

    def forward_domainprompt(self, x, domain_prompts, *args, **kwargs):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed
        x = torch.cat([x, domain_prompts], dim=1)

        x = self.pos_drop(x)

        x = self.blocks(x)
        x = self.norm(x)

        return x

    def forward(self, forward_type: str = "main", *args, **kwargs):
        if forward_type == "main":
            return self.forward_main(*args, **kwargs)
        elif forward_type == "recover":
            return self.forward_recover(*args, **kwargs)
        elif forward_type == "crossidentity_cls":
            return self.forward_crossidentity_cls(*args, **kwargs)
        elif forward_type == "crossidentity_features":
            return self.forward_crossidentity_features(*args, **kwargs)
        elif forward_type == "nested":
            return self.forward_nested(*args, **kwargs)
        elif forward_type == "domainaugmentation":
            return self.forward_domainaugmentation(*args, **kwargs)
        elif forward_type == "multifeature":
            return self.forward_multifeature(*args, **kwargs)
        elif forward_type == "domain_prompt":
            return self.forward_domainprompt(*args, **kwargs)
        else:
            raise ValueError(f"[TransReID] Not Support [{forward_type}]!")

    def load_param(self, model_path):
        param_dict = torch.load(model_path, map_location="cpu")
        if "model" in param_dict: param_dict = param_dict["model"]
        if "state_dict" in param_dict: param_dict = param_dict["state_dict"]

        for k, v in param_dict.items():
            if (
                "head" in k or "dist" in k or "part_token" in k or
                ("part" in k and "_pos" in k) or "cls_pos" in k
            ):
                logger.debug(f"[Skip] {k}")
                continue

            if "patch_embed.proj.weight" in k and len(v.shape) < 4:
                O, I, H, W = self.patch_embed.proj.weight.shape
                v = v.reshape(O, -1, H, W)

            if k == "pos_embed":

                old_single = v
                if old_single.shape != self.pos_embed.shape:
                    if "distilled" in model_path:
                        logger.debug("distill need to choose right cls token in the pth")
                        old_single = torch.cat([old_single[:, 0:1], old_single[:, 2:]], dim=1)
                    old_single = resize_pos_embed(
                        old_single, self.pos_embed, self.patch_embed.num_y, self.patch_embed.num_x
                    )

                try:
                    self.state_dict()[k].copy_(old_single)
                except Exception as e:
                    logger.info("===========================ERROR=========================")
                    print(f"shape/key mismatch in k: {k} "
                        f"param_dict {tuple(old_single.shape)} vs model {tuple(self.state_dict()[k].shape)}")


                if hasattr(self, "pos_embed_2cls"):
                    new_dual = self.pos_embed_2cls.data.clone()
                    if new_dual.shape[1] != old_single.shape[1] + 1:

                        print("[migrate] WARNING: pos length mismatch: "
                            f"old_single={old_single.shape}, pos_2cls={new_dual.shape}. "
                            "Attempting safe copy.")

                        N_old = old_single.shape[1] - 1
                        N_new = new_dual.shape[1] - 2
                        M = min(N_old, N_new)
                        new_dual.zero_()
                        new_dual[:, 0] = old_single[:, 0]     # CLS_G
                        new_dual[:, 1] = old_single[:, 0]     # CLS_S
                        if M > 0:
                            new_dual[:, 2:2+M] = old_single[:, 1:1+M]
                    else:

                        new_dual[:, 0] = old_single[:, 0]
                        new_dual[:, 1] = old_single[:, 0]
                        new_dual[:, 2:] = old_single[:, 1:]
                    self.pos_embed_2cls.data.copy_(new_dual)

                    diff = (self.pos_embed_2cls[:, 2:] - self.pos_embed[:, 1:]).abs().mean().item()
                    logger.debug(f"[migrate] dual pos ready. mean|new[:,2:]-single[:,1:]|={diff:.6e}")
                continue


            try:
                self.state_dict()[k].copy_(v)
            except Exception as e:
                logger.info("===========================ERROR=========================")
                print(f"shape/key mismatch in k: {k} "
                    f"param_dict {tuple(v.shape)} vs model {tuple(self.state_dict()[k].shape)}")


def resize_pos_embed(posemb, posemb_new, hight, width):
    """
    Robustly resize position embeddings.

    - posemb:      torch.Tensor, shape [1, N_old, C_old]  (or [N_old, C_old])
    - posemb_new:  torch.Tensor, shape [1, N_new, C_new]  (used to get target sizes)
    - hight, width: target grid size (note: original code used 'hight' spelling)
    Returns: resized posemb with shape same as posemb_new: [1, N_new, C_new]

    Heuristics:
      * try to find a prefix length p_old such that (N_old - p_old) == hight*width
      * else try to find a p_old where (N_old - p_old) is a perfect square
      * else fallback: assume first token(s) are prefix (at least 1), use rounding
    Channel mismatch:
      * if C_old != C_new -> truncate extra dims or pad zeros (safe default)
      * if you prefer a learnable projection, replace pad/truncation with a linear layer mapping
    """
    # normalize shape to [1, N_old, C_old]
    if posemb.dim() == 2:
        posemb = posemb.unsqueeze(0)
    if posemb_new.dim() == 2:
        posemb_new = posemb_new.unsqueeze(0)

    device = posemb.device
    dtype = posemb.dtype

    N_old = posemb.shape[1]
    C_old = posemb.shape[2]
    N_new = posemb_new.shape[1]
    C_new = posemb_new.shape[2]

    target_grid = int(hight) * int(width)
    # defensive logs
    logger.debug(f"[resize_pos_embed] old: (N={N_old}, C={C_old}), new: (N={N_new}, C={C_new}), target_grid={target_grid}")

    # 1) Try to locate prefix length p_old such that N_old - p_old == target_grid
    p_old = None
    for p in range(0, min(50, N_old)):  # assume prefix isn't huge; search small range first
        if N_old - p == target_grid:
            p_old = p
            gs_old = int(round(math.sqrt(N_old - p_old))) if (N_old - p_old) > 0 else 0
            reason = "matched target_grid exactly"
            break

    # 2) If not found, try to find p such that remaining tokens form a perfect square
    if p_old is None:
        for p in range(0, min(200, N_old)):
            m = N_old - p
            if m > 0:
                s = int(math.isqrt(m))
                if s * s == m:
                    p_old = p
                    gs_old = s
                    reason = "found perfect square remainder"
                    break

    # 3) Fallback: assume first token is prefix (cls) and compute gs_old from N_old - 1
    if p_old is None:
        # try the common case: 1 cls token
        if N_old - 1 > 0:
            p_old = 1
            gs_old = int(round(math.sqrt(max(1, N_old - p_old))))
            reason = "fallback assume cls token only"
        else:
            raise RuntimeError(f"[resize_pos_embed] Cannot deduce grid size from N_old={N_old}.")

    logger.debug(f"[resize_pos_embed] chosen prefix p_old={p_old}, gs_old={gs_old} (reason: {reason})")

    # split prefix tokens (maybe multiple, e.g. cls + part tokens) and grid tokens
    prefix = posemb[:, :p_old, :] if p_old > 0 else posemb.new_zeros((1, 0, C_old))
    grid = posemb[:, p_old:, :]  # shape [1, M_old, C_old], where M_old == gs_old*gs_old (ideally)

    # sanity check M_old
    M_old = grid.shape[1]
    if gs_old * gs_old != M_old:
        # recalc gs_old more conservatively
        gs_guess = int(round(math.sqrt(M_old)))
        if gs_guess * gs_guess == M_old:
            gs_old = gs_guess
            logger.debug(f"[resize_pos_embed] adjusted gs_old -> {gs_old} from M_old={M_old}")
        else:
            # still mismatch: warn but continue using gs_guess
            logger.info(f"[resize_pos_embed] WARNING: M_old={M_old} is not a perfect square, using gs_guess={gs_guess}")
            gs_old = gs_guess

    # reshape grid -> [1, C_old, gs_old, gs_old]
    try:
        grid = grid.reshape(1, gs_old, gs_old, C_old).permute(0, 3, 1, 2)  # [1, C_old, H, W]
    except Exception as e:
        # provide detailed diagnostic
        raise RuntimeError(
            "[resize_pos_embed] reshape failed. debug: "
            f"grid.shape={grid.shape}, gs_old={gs_old}, C_old={C_old}. "
            "This usually means the detected grid size is wrong or tokens are interleaved."
        ) from e

    # interpolate spatially
    grid_resized = F.interpolate(grid, size=(hight, width), mode="bilinear", align_corners=False)
    # back to [1, H*W, C_old]
    grid_resized = grid_resized.permute(0, 2, 3, 1).reshape(1, hight * width, C_old)

    # --------- handle prefix tokens count mismatch (p_new vs p_old) ----------
    p_new = N_new - (hight * width)
    if p_new < 0:
        raise RuntimeError(f"[resize_pos_embed] computed p_new={p_new} < 0; N_new={N_new}, hight*width={hight*width}")

    # adapt channels for prefix and grid to C_new
    def adapt_channels(x, C_target):
        """x: [1, L, C_old] -> [1, L, C_target] by truncation or zero-pad"""
        L = x.shape[1]
        if x.shape[2] == C_target:
            return x
        elif x.shape[2] > C_target:
            # truncate
            return x[:, :, :C_target].contiguous()
        else:
            # pad zeros
            pad = x.new_zeros((1, L, C_target - x.shape[2]))
            return torch.cat([x, pad], dim=2)

    # make prefix_out of shape [1, p_new, C_new]
    if p_new == p_old:
        prefix_out = adapt_channels(prefix, C_new)
    elif p_new < p_old:
        # fewer prefix in new: keep first p_new tokens (could choose different policy)
        prefix_out = prefix[:, :p_new, :]
        prefix_out = adapt_channels(prefix_out, C_new)
    else:
        # more prefix tokens needed: copy/expand existing prefix tokens or pad
        if p_old > 0:
            # repeat existing tokens to fill (simple heuristic)
            repeats = (p_new + p_old - 1) // p_old
            prefix_big = prefix.repeat(1, repeats, 1)[:, :p_new, :]
            prefix_out = adapt_channels(prefix_big, C_new)
        else:
            # no prefix in old: create zeros, but better to copy avg of grid tokens
            avg_token = grid_resized.mean(dim=1, keepdim=True)  # [1,1,C_old]
            prefix_big = avg_token.repeat(1, p_new, 1)
            prefix_out = adapt_channels(prefix_big, C_new)

    # adapt grid channels to C_new
    grid_out = adapt_channels(grid_resized, C_new)

    # final concat
    posemb_out = torch.cat([prefix_out, grid_out], dim=1)  # [1, p_new + h*w, C_new]
    # final sanity check
    if posemb_out.shape[1] != N_new or posemb_out.shape[2] != C_new:
        # give helpful debug output
        raise RuntimeError(
            "[resize_pos_embed] final shape mismatch: "
            f"got {posemb_out.shape}, expected ({1},{N_new},{C_new}). "
            "Check prefix/grid detection logic and embedding channel adaptation."
        )

    logger.debug(f"[resize_pos_embed] done -> produced shape {posemb_out.shape}")
    return posemb_out
    

def vit_base_patch16_224_TransReID(
    cfg,
    **kwargs,
):
    model = TransReID(
        img_size=cfg.INPUT.SIZE_TRAIN,
        patch_size=16,
        stride_size=cfg.MODEL.STRIDE_SIZE,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        camera=0,
        view=0,
        drop_path_rate=cfg.MODEL.DROP_PATH,
        drop_rate=cfg.MODEL.DROP_OUT,
        attn_drop_rate=cfg.MODEL.ATT_DROP_RATE,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        sie_xishu=cfg.MODEL.SIE_COE,
        local_feature=False,
        **kwargs,
    )

    return model


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        print(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
        )

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    # type: (torch.Tensor, float, float, float, float) -> torch.Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)
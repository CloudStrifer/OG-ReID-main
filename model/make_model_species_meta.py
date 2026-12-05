
import logging
logger = logging.getLogger(__name__)

# coding: utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit import vit_base_patch16_224_TransReID


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("Conv") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


def batch_norm(num_features, dist_train: bool = True, *args, **kwargs):
    if dist_train:
        return nn.SyncBatchNorm(num_features, *args, **kwargs)
    else:
        return nn.BatchNorm1d(num_features, *args, **kwargs)


def instance_norm(num_features, dist_train: bool = True, *args, **kwargs):
    return nn.InstanceNorm1d(num_features, affine=True, *args, **kwargs)


__factory_T_type = {
    "vit_base_patch16_224_TransReID": vit_base_patch16_224_TransReID,
}


class build_transformer(nn.Module):
 
    def __init__(self, num_classes, species_num, sub_class, speid2globalids, cfg, factory):
        super().__init__()
        model_path = cfg.MODEL.PRETRAIN_PATH
        pretrain_choice = cfg.MODEL.PRETRAIN_CHOICE
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.in_planes = 768
        self.num_instance = cfg.DATALOADER.NUM_INSTANCE


        self.species_num = int(species_num)
        self.speid2num_classes = sub_class
        self.dual_cls = bool(getattr(cfg.CHANGE.METHODS, "DUAL_CLS", True))

        logger.info(f"using Transformer_type: {cfg.MODEL.TRANSFORMER_TYPE} as a backbone")
        self.image_encoder = factory[cfg.MODEL.TRANSFORMER_TYPE](cfg)
        if hasattr(self.image_encoder, "embed_dim"):
            self.in_planes = self.image_encoder.embed_dim
        if hasattr(self.image_encoder, "fpn_size"):
            self.in_planes = self.image_encoder.fpn_size
        if pretrain_choice == "imagenet":
            self.image_encoder.load_param(model_path)
            logger.info(f"Loading pretrained ImageNet model......from {model_path}")

        self.num_classes = int(num_classes)
        self.ID_LOSS_TYPE = cfg.MODEL.ID_LOSS_TYPE

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        norm_type = globals()[cfg.CHANGE.METHODS.NORM_TYPE]

        self.bottleneck = norm_type(self.in_planes, cfg.MODEL.DIST_TRAIN)
        if cfg.CHANGE.METHODS.NORM_TYPE != "instance_norm":
            self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.enable_species_head = True  
        self.per_species_bn = bool(getattr(cfg.CHANGE.METHODS, "PER_SPECIES_BN", True))
        self.shared_bn_after_species = bool(getattr(cfg.CHANGE.METHODS, "SHARED_BN", True))

        self.species_bn = nn.ModuleDict()
        if self.per_species_bn:
            for sid in range(self.species_num):
                ln = nn.LayerNorm(self.in_planes, elementwise_affine=True)
                if hasattr(ln, "bias"):
                    ln.bias.requires_grad_(False)
                ln.apply(weights_init_kaiming)
                self.species_bn[str(sid)] = ln


        self.species_classifier = nn.ModuleDict()
        for sid in range(self.species_num):
            cls_num = self._num_cls_for(sid)
            head = nn.Linear(self.in_planes, int(cls_num), bias=False)
            head.apply(weights_init_classifier)
            self.species_classifier[str(sid)] = head


        self.local_heads = self.species_classifier

        self.bottleneck_s = nn.LayerNorm(self.in_planes, elementwise_affine=True)
        self.bottleneck_s.bias.requires_grad_(False)
        self.bottleneck_s.apply(weights_init_kaiming)


    def _num_cls_for(self, sid: int) -> int:
        sid = int(sid)
        if isinstance(self.speid2num_classes, dict):
            if sid not in self.speid2num_classes:
                raise KeyError(f"[species head] 未找到 spe_id={sid} 的类别数")
            return int(self.speid2num_classes[sid])
        elif isinstance(self.speid2num_classes, (list, tuple)):
            assert 0 <= sid < len(self.speid2num_classes), \
                f"spe_id={sid} 超出范围[0,{len(self.speid2num_classes)-1}]"
            return int(self.speid2num_classes[sid])
        else:
            raise TypeError("speid2num_classes 必须是 dict 或 list/tuple")


    def backbone(self, x: torch.Tensor, spe_label: torch.Tensor = None) -> torch.Tensor:
        """
        返回给 local head 的 embedding（默认使用 CLS_S + LN）。
        spe_label 仅用于需要 domains 的 backbone（如 prompt）；LN 无需通信，支持二阶。
        """
        feats = self.image_encoder(forward_type="main", x=x,
                                   domains=spe_label, dual_cls=self.dual_cls)

        if self.dual_cls and feats.size(1) >= 2:
            spe_feat = feats[:, 1]
        else:
            spe_feat = feats[:, 0]
        z_s = self.bottleneck_s(spe_feat)
        return z_s  # [B, D]

    # ======== BNNeck ========
    def _apply_bnneck(self, feat, spe_label):
        assert feat.dim() == 2
        B, D = feat.shape
        out = torch.empty_like(feat)
        uniq = torch.unique(spe_label.detach())
        for sid_t in uniq:
            sid = int(sid_t)
            idx = (spe_label == sid).nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            x = feat.index_select(0, idx)
            bn = None
            if hasattr(self, "species_bn") and (str(sid) in self.species_bn):
                bn = self.species_bn[str(sid)]
            elif hasattr(self, "bottleneck_s"):
                bn = self.bottleneck_s

            if bn is None or isinstance(bn, nn.Identity):
                y = x
            elif isinstance(bn, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                rm = bn.running_mean
                rv = bn.running_var
                w  = bn.weight
                b  = bn.bias
                eps = bn.eps
                if self.training and x.size(0) < 2:
                    y = F.batch_norm(x, rm, rv, w, b, training=False, eps=eps)
                else:
                    y = F.batch_norm(x, rm, rv, w, b, training=self.training, eps=eps)
            else:
                y = bn(x)
            out.index_copy_(0, idx, y)
        return out

    def forward_main_species(
        self, x, label=None, spe_label=None,
        STRICT_SINGLE_SPECIES=False, enable_species=False, **kwargs
    ):
        """
        main + species 联合前向。
        """
        extra_info = {}
        domains = spe_label if self.enable_species_head else None
        features = self.image_encoder(forward_type="main", x=x, domains=domains, dual_cls=self.dual_cls)


        if self.dual_cls and features.size(1) >= 2:
            global_feat = features[:, 0]   # CLS_G
            spe_feat    = features[:, 1]   # CLS_S
        else:
            global_feat = features[:, 0]
            spe_feat    = global_feat

        z_g = self.bottleneck(global_feat)
        if self.per_species_bn:
            z_s = self._apply_bnneck(spe_feat, spe_label)
        else:
            z_s = self.bottleneck_s(spe_feat)
        extra_info["z_g"] = z_g
        extra_info["z_s"] = z_s
        cls_score = self.classifier(z_g)
        score_spe = None
        if self.training:
            if self.enable_species_head and enable_species:
                if STRICT_SINGLE_SPECIES:
                    uniq = torch.unique(spe_label.detach())
                    assert uniq.numel() == 1, "STRICT_SINGLE_SPECIES=True 但 batch 含多物种"
                    sid  = int(uniq.item())
                    head = self.species_classifier[str(sid)]
                    score_spe = head(z_s)
                    extra_info.update({"sid": sid, "spe_head": str(sid)})
                else:
                    uniq = torch.unique(spe_label.detach()).tolist()
                    B = z_s.size(0)
                    max_C = max(self._num_cls_for(int(s)) for s in uniq)
                    score_spe, spe_logits = None, {}
                    for sid_t in uniq:
                        sid = int(sid_t)
                        idx = (spe_label == sid).nonzero(as_tuple=False).view(-1)
                        if idx.numel() == 0:
                            continue
                        head = self.species_classifier[str(sid)]
                        logits = head(z_s.index_select(0, idx))
                        C_sid = logits.size(1)
                        if score_spe is None:
                            very_neg = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
                            score_spe = torch.full((B, max_C), fill_value=very_neg, dtype=logits.dtype, device=logits.device)
                        if C_sid < max_C:
                            pad = torch.full((idx.numel(), max_C - C_sid), fill_value=torch.tensor(-1e9, dtype=score_spe.dtype, device=score_spe.device), dtype=score_spe.dtype, device=score_spe.device)
                            merged = torch.cat([logits, pad], dim=1)
                        else:
                            merged = logits
                        score_spe.index_copy_(0, idx, merged)
                        spe_logits[sid] = {"logits": logits, "index": idx, "num_classes": C_sid}
                    if score_spe is None:
                        score_spe = torch.zeros((B, 1), dtype=z_s.dtype, device=z_s.device)
                    extra_info["spe_logits"] = spe_logits
                    extra_info["mixed_species"] = True
                    extra_info["spe_max_C_in_batch"] = max_C

            return (cls_score, score_spe, global_feat, extra_info) if self.enable_species_head \
                    else (cls_score, global_feat, extra_info)
        else:

            with torch.no_grad():
                c1 = F.cosine_similarity(global_feat, spe_feat, dim=1).mean().item()
                c2 = F.cosine_similarity(z_g, z_s, dim=1).mean().item()
                l2 = (z_g - z_s).norm(p=2, dim=1).mean().item()
            logger.debug(f"[DBG] cos(pre)={c1:.4f} cos(post)={c2:.4f} l2(post)={l2:.4f} per_species_bn={self.per_species_bn}")


            z_g = self.bottleneck(spe_feat)
            return z_g, z_s



    def forward(self, forward_type: str = "main", *args, **kwargs):
        if forward_type == "species":
            return self.forward_main_species(*args, **kwargs)

    def load_param(self, trained_path):
        logger.info(f"[Load] Loading pretrained model from {trained_path}")
        param_dict = torch.load(trained_path, map_location="cpu")


        if isinstance(param_dict, dict):
            if "state_dict" in param_dict:
                param_dict = param_dict["state_dict"]
            elif "model" in param_dict:
                param_dict = param_dict["model"]


        param_dict = {k: v for k, v in param_dict.items() if isinstance(v, torch.Tensor)}

        model_state = self.state_dict()
        loaded_keys, skipped_keys = 0, []

        for k, v in param_dict.items():
            key = k.replace("module.", "")
            if key in model_state and model_state[key].shape == v.shape:
                model_state[key].copy_(v)
                loaded_keys += 1
            else:
                skipped_keys.append(k)

        logger.info(f"✅ Loaded {loaded_keys} parameters from checkpoint.")
        if skipped_keys:
            logger.error(f"⚠️  Skipped {len(skipped_keys)} parameters (shape mismatch or not found).")
            for k in skipped_keys[:10]:
                logger.debug(f"   - {k}")
            if len(skipped_keys) > 10:
                logger.debug(f"   ... 共 {len(skipped_keys)} 项被跳过")


    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path, map_location="cpu")
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        logger.info("Loading pretrained model for finetuning from {}".format(model_path))



def make_model(cfg, num_class, species_num, sub_class, speid2globalids=None):
    model = build_transformer(num_class, species_num, sub_class, speid2globalids, cfg, __factory_T_type)
    logger.debug("===========building transformer===========")
    return model
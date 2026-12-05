from math import isnan
import torch
import torch.nn.functional as F

from loss import triplet_loss


def get_loss(
    cfg,
    score,
    feat,
    target_spes,
    target_pids,
    target_marks,
    id_loss,
    tri_loss,
    kl_loss,
    l1_loss,
    smoothl1_loss,
    mse_loss,
    dis_loss,
    soft_id_loss,
    contra_loss,
    extra_info,
    epoch,
    num_domains,
    device,
):
    def get_loss_func(loss_type: str):
        if loss_type == "KLDivLoss":
            return kl_loss
        elif loss_type == "L1Loss":
            return l1_loss
        elif loss_type == "SmoothL1Loss":
            return smoothl1_loss
        elif loss_type == "MSELoss":
            return mse_loss
        else:
            raise ValueError(f"[Get Loss] Not Supported Loss Type [{loss_type}]!")

    def get_kl_loss(feature, target, temperature):
        return kl_loss(
            F.log_softmax(feature / temperature, dim=-1),
            F.softmax(target / temperature, dim=-1).clamp(1e-8),
        ) * max(1.0, (temperature**2))

    batch_size = target_pids.size(0)

    TOTAL_LOSS = torch.tensor(0, dtype=torch.float32, device=device)
    EXTRA_LOSS = torch.tensor(0, dtype=torch.float32, device=device)

    ID_LOSS = id_loss(score, target_pids)
    TRI_LOSS = tri_loss(feat, target_pids, marks=target_marks)[0]

    RECOVER_LOSS = 0
    if cfg.CHANGE.METHODS.RECOVER_PROXY:
        if cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE == "KLDivLoss":
            RECOVER_LOSS = kl_loss(
                F.log_softmax(
                    extra_info["recover_features"]
                    / cfg.CHANGE.WEIGHT.RECOVER_TEMPERATURE,
                    dim=-1,
                ),
                F.softmax(
                    extra_info["img_features"] / cfg.CHANGE.WEIGHT.RECOVER_TEMPERATURE,
                    dim=-1,
                ),
            ).mean(dim=-1) * (cfg.CHANGE.WEIGHT.RECOVER_TEMPERATURE**2)
        elif cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE in ["L1Loss", "MSELoss", "SmoothL1Loss"]:
            RECOVER_LOSS = get_loss_func(cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE)(
                extra_info["recover_features"], extra_info["img_features"]
            ).mean(dim=-1)
        else:
            raise ValueError(
                f"[Loss Computation] Not Supported Recover Loss Type [{cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE}]"
            )
        if cfg.CHANGE.METHODS.RECOVER_WEIGHT:
            RECOVER_LOSS = RECOVER_LOSS * extra_info["recover_weight"]
        if cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE == "KLDivLoss":
            RECOVER_LOSS = RECOVER_LOSS.sum(dim=-1).mean()
        elif cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE in ["L1Loss", "MSELoss", "SmoothL1Loss"]:
            RECOVER_LOSS = RECOVER_LOSS.mean()
        else:
            raise ValueError(
                f"[Loss Computation] Not Supported Recover Loss Type [{cfg.CHANGE.LOSS.RECOVER_LOSS_TYPE}]"
            )

        EXTRA_LOSS = EXTRA_LOSS + RECOVER_LOSS * cfg.CHANGE.WEIGHT.RECOVER_LOSS_WEIGHT

    CROSS_IDENTITY_LOSS = 0
    if (
        cfg.CHANGE.METHODS.CROSS_IDENTITY_CLS
        or cfg.CHANGE.METHODS.CROSS_IDENTITY_FEATURES
    ):
        CROSS_IDENTITY_ID_LOSS = 0
        CROSS_IDENTITY_TRIPLET_LOSS = 0
        if cfg.CHANGE.LOSS.CROSS_IDENTITY_ID_TRIPLET:
            CROSS_IDENTITY_ID_LOSS = CROSS_IDENTITY_ID_LOSS + id_loss(
                extra_info["cls_score_cross_identity"],
                target_pids.unsqueeze(1)
                .repeat(1, cfg.DATALOADER.NUM_INSTANCE)
                .flatten(),
            )

            CROSS_IDENTITY_TRIPLET_LOSS = (
                CROSS_IDENTITY_TRIPLET_LOSS
                + tri_loss(
                    extra_info["global_feature_cross_identity"],
                    target_pids.unsqueeze(1)
                    .repeat(1, cfg.DATALOADER.NUM_INSTANCE)
                    .flatten(),
                )[0]
            )

        align_loss_type = cfg.CHANGE.LOSS.CROSS_IDENTITY_LOSS_TYPE.split("_")
        cross_features = extra_info["global_feature_cross_identity"].reshape(
            target_pids.size(0), cfg.DATALOADER.NUM_INSTANCE, -1
        )
        CROSS_IDENTITY_KL_LOSS = 0
        if align_loss_type[0] == "KLDivLoss":
            CROSS_IDENTITY_KL_LOSS = CROSS_IDENTITY_KL_LOSS + (
                get_kl_loss(
                    cross_features[:, 0],
                    cross_features[:, 1],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 1],
                    cross_features[:, 0],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 0],
                    cross_features[:, 2],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 2],
                    cross_features[:, 0],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 0],
                    cross_features[:, 3],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 3],
                    cross_features[:, 0],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 1],
                    cross_features[:, 2],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 2],
                    cross_features[:, 1],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 1],
                    cross_features[:, 3],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 3],
                    cross_features[:, 1],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 2],
                    cross_features[:, 3],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
                + get_kl_loss(
                    cross_features[:, 3],
                    cross_features[:, 2],
                    cfg.CHANGE.WEIGHT.CROSS_IDENTITY_TEMPERATURE,
                )
            )
            if cfg.CHANGE.LOSS.CROSS_IDENTITY_MEAN:
                CROSS_IDENTITY_KL_LOSS = CROSS_IDENTITY_KL_LOSS.mean()
            else:
                CROSS_IDENTITY_KL_LOSS = CROSS_IDENTITY_KL_LOSS.sum(dim=-1).mean()

        CROSS_IDENTITY_NORM_LOSS = 0
        if align_loss_type[-1] in ["L1Loss", "MSELoss", "SoomthL1Loss"]:
            CROSS_IDENTITY_NORM_LOSS = CROSS_IDENTITY_NORM_LOSS + (
                get_loss_func(align_loss_type[-1])(
                    cross_features[:, 0], cross_features[:, 1]
                )
                + get_loss_func(align_loss_type[-1])(
                    cross_features[:, 0], cross_features[:, 2]
                )
                + get_loss_func(align_loss_type[-1])(
                    cross_features[:, 0], cross_features[:, 3]
                )
                + get_loss_func(align_loss_type[-1])(
                    cross_features[:, 1], cross_features[:, 2]
                )
                + get_loss_func(align_loss_type[-1])(
                    cross_features[:, 1], cross_features[:, 3]
                )
                + get_loss_func(align_loss_type[-1])(
                    cross_features[:, 2], cross_features[:, 3]
                )
            )
            CROSS_IDENTITY_NORM_LOSS = CROSS_IDENTITY_NORM_LOSS.mean()

        CROSS_IDENTITY_LOSS = (
            (CROSS_IDENTITY_ID_LOSS + CROSS_IDENTITY_TRIPLET_LOSS)
            * cfg.CHANGE.WEIGHT.CROSS_IDENTITY_ID_TRIPLET_WEIGHT
            + CROSS_IDENTITY_KL_LOSS
            * cfg.CHANGE.WEIGHT.CROSS_IDENTITY_ALIGN_LOSS_WEIGHT
            + CROSS_IDENTITY_NORM_LOSS
            * cfg.CHANGE.WEIGHT.CROSS_IDENTITY_ALIGN_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + CROSS_IDENTITY_LOSS

    DOMAIN_AUGMENTATION_LOSS = 0
    if cfg.CHANGE.METHODS.DOMAIN_AUGMENTATION:
        DOMAIN_AUGMENTATION_ID_LOSS = (
            id_loss(
                extra_info["cls_score_cls_feat"],
                target_pids,
            )
            + id_loss(
                extra_info["cls_score_domain_variant_feat"],
                target_pids.unsqueeze(1).repeat(1, num_domains).flatten(),
            )
        ) / 2

        DOMAIN_AUGMENTATION_DOM_LOSS = (
            id_loss(
                extra_info["dom_score_cls_feat"],
                target_spes,
            )
            + id_loss(
                extra_info["dom_score_domain_feat"],
                target_spes,
            )
            + id_loss(
                extra_info["dom_score_domain_feats"],
                torch.arange(0, num_domains, dtype=torch.int64, device=device),
            )
            + id_loss(
                extra_info["dom_score_domain_variant_feat"],
                torch.arange(0, num_domains, dtype=torch.int64, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .flatten(),
            )
        ) / 4

        DOMAIN_AUGMENTATION_TRI_LOSS = (
            tri_loss(
                extra_info["cls_feature"],
                target_pids,
                marks=target_marks,
            )[0]
            + tri_loss(
                extra_info["domain_variant_feature"],
                target_pids.unsqueeze(1).repeat(1, num_domains).flatten(),
                marks=target_marks.unsqueeze(1).repeat(1, num_domains).flatten(),
            )[0]
        ) / 2

        DOMAIN_AUGMENTATION_PERTURBATION_ID_LOSS = 0
        DOMAIN_AUGMENTATION_PERTURBATION_TRI_LOSS = 0
        if cfg.CHANGE.METHODS.DOMAIN_AUGMENTATION_PERTURBATION:
            num_perturbation = cfg.CHANGE.METHODS.DOMAIN_AUGMENTATION_PERTURBATION_NUM
            DOMAIN_AUGMENTATION_PERTURBATION_ID_LOSS = (
                DOMAIN_AUGMENTATION_PERTURBATION_ID_LOSS
                + id_loss(
                    extra_info["cls_score_domain_perturbation_feat"],
                    target_pids.unsqueeze(1).repeat(1, num_perturbation).flatten(),
                )
            )

            DOMAIN_AUGMENTATION_PERTURBATION_TRI_LOSS = (
                DOMAIN_AUGMENTATION_PERTURBATION_TRI_LOSS
                + tri_loss(
                    extra_info["domain_perturbation_feature"],
                    target_pids.unsqueeze(1).repeat(1, num_perturbation).flatten(),
                    marks=target_marks.unsqueeze(1)
                    .repeat(1, num_perturbation)
                    .flatten(),
                )[0]
            )

        align_loss_type = cfg.CHANGE.LOSS.DOMAIN_AUGMENTATION_LOSS_TYPE.split("_")

        DOMAIN_AUGMENTATION_KL_LOSS = 0
        if align_loss_type[0] == "KLDivLoss":
            DOMAIN_AUGMENTATION_KL_LOSS = (
                DOMAIN_AUGMENTATION_KL_LOSS
                + get_kl_loss(
                    extra_info["domain_token"],
                    extra_info["domain_tokens"][target_spes],
                    cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_TEMPERATURE,
                )
                + get_kl_loss(
                    extra_info["domain_feature"],
                    extra_info["domain_features"][target_spes],
                    cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_TEMPERATURE,
                )
            )
            DOMAIN_AUGMENTATION_KL_LOSS = DOMAIN_AUGMENTATION_KL_LOSS.sum(dim=-1).mean()

        DOMAIN_AUGMENTATION_NORM_LOSS = 0
        if align_loss_type[-1] in ["L1Loss", "MSELoss", "SoomthL1Loss"]:
            DOMAIN_AUGMENTATION_NORM_LOSS = (
                DOMAIN_AUGMENTATION_NORM_LOSS
                + get_loss_func(align_loss_type[-1])(
                    extra_info["domain_token"],
                    extra_info["domain_tokens"][target_spes],
                )
                + get_loss_func(align_loss_type[-1])(
                    extra_info["domain_feature"],
                    extra_info["domain_features"][target_spes],
                )
            )
            DOMAIN_AUGMENTATION_NORM_LOSS = DOMAIN_AUGMENTATION_NORM_LOSS.mean()

        DOMAIN_AUGMENTATION_LOSS = (
            DOMAIN_AUGMENTATION_LOSS
            + DOMAIN_AUGMENTATION_ID_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_ID_LOSS_WEIGHT
            + DOMAIN_AUGMENTATION_DOM_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_DOM_ID_LOSS_WEIGHT
            + DOMAIN_AUGMENTATION_TRI_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_TRIPLET_LOSS_WEIGHT
            + DOMAIN_AUGMENTATION_KL_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_ALIGN_LOSS_WEIGHT
            + DOMAIN_AUGMENTATION_NORM_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_ALIGN_LOSS_WEIGHT
            + (
                DOMAIN_AUGMENTATION_PERTURBATION_ID_LOSS
                + DOMAIN_AUGMENTATION_PERTURBATION_TRI_LOSS
            )
            * cfg.CHANGE.WEIGHT.DOMAIN_AUGMENTATION_PERTURBATION_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + DOMAIN_AUGMENTATION_LOSS

    MULTI_FEATURE_LOSS = 0
    if cfg.CHANGE.METHODS.MULTI_FEATURE:
        num_features = cfg.CHANGE.METHODS.MULTI_FEATURE_NUM_FEATURES
        MULTI_FEATURE_ID_LOSS = (
            sum(
                [
                    id_loss(extra_info["cls_score_local_features"][i], target_pids)
                    for i in range(num_features)
                ]
            )
            / num_features
        )
        MULTI_FEATURE_LOCAL_ID_LOSS = (
            id_loss(
                extra_info["score_local_cls"],
                torch.arange(num_features, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .flatten(),
            )
            + id_loss(
                extra_info["score_local_features"],
                torch.arange(num_features, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .flatten(),
            )
        ) / 2

        MULTI_FEATURE_TRI_LOSS = (
            sum(
                [
                    tri_loss(
                        extra_info["local_feature"][i],
                        target_pids,
                    )[0]
                    for i in range(num_features)
                ]
            )
            / num_features
        )

        MULTI_FEATURE_DIST_ID_LOSS = (
            sum(
                [
                    id_loss(extra_info["cls_dist_score"][i], target_pids)
                    for i in range(num_features)
                ]
            )
        ) / num_features

        MULTI_FEATURE_KL_LOSS = (
            get_kl_loss(
                feat,
                extra_info["local_feature"].mean(dim=0),
                cfg.CHANGE.WEIGHT.MULTI_FEATURE_TEMPERATURE,
            )
            .sum(-1)
            .mean()
        )

        MULTI_FEATURE_NORM_LOSS = get_loss_func("MSELoss")(
            feat,
            extra_info["local_feature"].mean(dim=0),
        ).mean()

        MULTI_FEATURE_LOSS = (
            MULTI_FEATURE_LOSS
            + MULTI_FEATURE_ID_LOSS * cfg.CHANGE.WEIGHT.MULTI_FEATURE_ID_LOSS_WEIGHT
            + MULTI_FEATURE_LOCAL_ID_LOSS
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_LOCAL_ID_LOSS_WEIGHT
            + MULTI_FEATURE_DIST_ID_LOSS
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_DIST_ID_LOSS_WEIGHT
            + MULTI_FEATURE_TRI_LOSS
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_TRIPLET_LOSS_WEIGHT
            + (MULTI_FEATURE_KL_LOSS + MULTI_FEATURE_NORM_LOSS)
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_ALIGN_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + MULTI_FEATURE_LOSS

    DOMAIN_PROMPT_LOSS = 0
    if cfg.CHANGE.METHODS.DOMAIN_PROMPT:
        seq_len = cfg.CHANGE.METHODS.DOMAIN_PROMPT_SEQ_LEN
        DOMAIN_PROMPT_ID_LOSS = id_loss(extra_info["cls_score_domain"], target_pids)
        DOMAIN_PROMPT_TRI_LOSS = (
            tri_loss(extra_info["cls_feature"], target_pids)[0]
            + tri_loss(extra_info["feature_domain"], target_pids)[0]
        )

        DOMAIN_PROMPT_ADAPTE_ID_LOSS = (
            sum(
                [
                    id_loss(extra_info["domain_wei"][:, i], target_spes)
                    for i in range(seq_len)
                ]
            )
            / seq_len
        )

        DOMAIN_PROMPT_LOSS = (
            DOMAIN_PROMPT_ID_LOSS * cfg.CHANGE.WEIGHT.DOMAIN_PROMPT_ID_LOSS_WEIGHT
            + DOMAIN_PROMPT_TRI_LOSS * cfg.CHANGE.WEIGHT.DOMAIN_PROMPT_TRI_LOSS_WEIGHT
            + DOMAIN_PROMPT_ADAPTE_ID_LOSS
            * cfg.CHANGE.WEIGHT.DOMAIN_PROMPT_ADAPTE_ID_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + DOMAIN_PROMPT_LOSS

    MDCM_LOSS = 0
    if cfg.CHANGE.METHODS.MDCM:
        MDCM_ID_LOSS = sum(
            soft_id_loss(extra_info["multi_scores"][:, i], target_pids)
            for i in range(extra_info["multi_scores"].size(1))
        ) / extra_info["multi_scores"].size(1)
        MDCM_TRIPLET_LOSS = sum(
            tri_loss(extra_info["multi_features"][i], target_pids)[0]
            for i in range(len(extra_info["multi_features"]))
        ) / len(extra_info["multi_features"])

        MDCM_CONTRASTIVE_LOSS = contra_loss(
            extra_info["multi_features"][-2:], target_pids
        )

        MDCM_LOSS = (
            MDCM_ID_LOSS * cfg.CHANGE.WEIGHT.MDCM_ID_LOSS_WEIGHT
            + MDCM_TRIPLET_LOSS * cfg.CHANGE.WEIGHT.MDCM_TRIPLET_LOSS_WEIGHT
            + MDCM_CONTRASTIVE_LOSS * cfg.CHANGE.WEIGHT.MDCM_CONTRASTIVE_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + MDCM_LOSS

    CGL_LOSS = 0
    if cfg.CHANGE.METHODS.CGL:
        CGL_ID_LOSS = (
            id_loss(extra_info["comb_outs"], target_pids)
            * cfg.CHANGE.WEIGHT.CGL_LAMBDA_C
            + id_loss(extra_info["layer1"].mean(1), target_pids)
            * cfg.CHANGE.WEIGHT.CGL_LAMBDA_B
            + id_loss(extra_info["layer2"].mean(1), target_pids)
            * cfg.CHANGE.WEIGHT.CGL_LAMBDA_B
            + id_loss(extra_info["layer3"].mean(1), target_pids)
            * cfg.CHANGE.WEIGHT.CGL_LAMBDA_B
            + id_loss(extra_info["layer4"].mean(1), target_pids)
            * cfg.CHANGE.WEIGHT.CGL_LAMBDA_B
        )
        CGL_LOSS = CGL_ID_LOSS
        EXTRA_LOSS = CGL_LOSS * cfg.CHANGE.WEIGHT.CGL_LOSS_WEIGHT

    TOTAL_LOSS = (
        ID_LOSS * cfg.MODEL.ID_LOSS_WEIGHT
        + TRI_LOSS * cfg.MODEL.TRIPLET_LOSS_WEIGHT
        + EXTRA_LOSS
    )
    return (
        TOTAL_LOSS,
        ID_LOSS,
        TRI_LOSS,
        RECOVER_LOSS,
        CROSS_IDENTITY_LOSS,
        DOMAIN_AUGMENTATION_LOSS,
        DOMAIN_PROMPT_LOSS,
        MDCM_LOSS,
        CGL_LOSS,
    )


def get_loss_simple(
    cfg,
    score,
    feat,
    target_spes,
    target_pids,
    target_marks,
    id_loss,
    tri_loss,
    kl_loss,
    l1_loss,
    smoothl1_loss,
    mse_loss,
    dis_loss,
    extra_info,
    epoch,
    num_domains,
    device,
):
    def get_loss_func(loss_type: str):
        if loss_type == "KLDivLoss":
            return kl_loss
        elif loss_type == "L1Loss":
            return l1_loss
        elif loss_type == "SmoothL1Loss":
            return smoothl1_loss
        elif loss_type == "MSELoss":
            return mse_loss
        else:
            raise ValueError(f"[Get Loss] Not Supported Loss Type [{loss_type}]!")

    def get_kl_loss(feature, target, temperature):
        return kl_loss(
            F.log_softmax(feature / temperature, dim=-1),
            F.softmax(target / temperature, dim=-1).clamp(1e-8),
        ) * max(1.0, (temperature**2))

    batch_size = target_pids.size(0)

    TOTAL_LOSS = torch.tensor(0, dtype=torch.float32, device=device)
    EXTRA_LOSS = torch.tensor(0, dtype=torch.float32, device=device)

    ID_LOSS = id_loss(score, target_pids)

    MULTI_FEATURE_LOSS = 0
    if cfg.CHANGE.METHODS.MULTI_FEATURE:
        num_features = cfg.CHANGE.METHODS.MULTI_FEATURE_NUM_FEATURES
        MULTI_FEATURE_ID_LOSS = (
            sum(
                [
                    id_loss(extra_info["cls_score_local_features"][i], target_pids)
                    for i in range(num_features)
                ]
            )
            / num_features
        )
        MULTI_FEATURE_LOCAL_ID_LOSS = (
            id_loss(
                extra_info["score_local_cls"],
                torch.arange(num_features, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .flatten(),
            )
            + id_loss(
                extra_info["score_local_features"],
                torch.arange(num_features, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .flatten(),
            )
        ) / 2

        MULTI_FEATURE_KL_LOSS = (
            get_kl_loss(
                feat,
                extra_info["local_feature"].mean(dim=0),
                cfg.CHANGE.WEIGHT.MULTI_FEATURE_TEMPERATURE,
            )
            .sum(dim=-1)
            .mean()
        )

        MULTI_FEATURE_NORM_LOSS = get_loss_func("MSELoss")(
            feat,
            extra_info["local_feature"].mean(dim=0),
        ).mean()

        MULTI_FEATURE_LOSS = (
            MULTI_FEATURE_LOSS
            + MULTI_FEATURE_ID_LOSS * cfg.CHANGE.WEIGHT.MULTI_FEATURE_ID_LOSS_WEIGHT
            + MULTI_FEATURE_LOCAL_ID_LOSS
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_LOCAL_ID_LOSS_WEIGHT
            + (MULTI_FEATURE_KL_LOSS + MULTI_FEATURE_NORM_LOSS)
            * cfg.CHANGE.WEIGHT.MULTI_FEATURE_ALIGN_LOSS_WEIGHT
        )

        EXTRA_LOSS = EXTRA_LOSS + MULTI_FEATURE_LOSS

    TOTAL_LOSS = (
        ID_LOSS * cfg.MODEL.ID_LOSS_WEIGHT
        + EXTRA_LOSS
    )
    return (
        TOTAL_LOSS,
        ID_LOSS,
    )

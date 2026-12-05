import torch
import numpy as np
import os
from utils.reranking import re_ranking
import csv


# ============================================================
# Euclidean Distance
# ============================================================

def euclidean_distance(
    qf,
    gf,
    batch_size=256,
    use_half=False,
):
    """
    Memory-efficient Euclidean distance computation.

    Query features are processed in batches. The distance matrix
    is stored directly on CPU instead of allocating the complete
    matrix on GPU.

    Args:
        qf:
            torch.Tensor, shape [num_query, feat_dim]

        gf:
            torch.Tensor, shape [num_gallery, feat_dim]

        batch_size:
            Number of query features processed per batch.

        use_half:
            Whether to use float16 for distance computation.

    Returns:
        dist_mat:
            np.ndarray, shape [num_query, num_gallery]
    """

    if not isinstance(qf, torch.Tensor):
        qf = torch.as_tensor(qf)

    if not isinstance(gf, torch.Tensor):
        gf = torch.as_tensor(gf)

    # Make sure features are contiguous
    qf = qf.contiguous()
    gf = gf.contiguous()

    if use_half:
        qf = qf.half()
        gf = gf.half()
    else:
        qf = qf.float()
        gf = gf.float()

    m = qf.size(0)
    n = gf.size(0)

    # --------------------------------------------------------
    # Important:
    #
    # DO NOT create:
    #
    #     torch.zeros((m, n), device='cuda')
    #
    # because this can easily consume several GB of GPU memory.
    #
    # Instead, allocate the final result on CPU.
    # --------------------------------------------------------

    dist_mat = np.empty(
        (m, n),
        dtype=np.float32,
    )

    device = qf.device

    try:

        for i in range(0, m, batch_size):

            end = min(
                i + batch_size,
                m,
            )

            q_batch = qf[i:end]

            with torch.no_grad():

                dist_batch = torch.cdist(
                    q_batch,
                    gf,
                    p=2,
                )

            # Immediately move this batch to CPU.
            dist_mat[i:end] = (
                dist_batch
                .float()
                .cpu()
                .numpy()
            )

            # Release GPU temporary tensor.
            del dist_batch
            del q_batch

            if (
                device.type == "cuda"
                and (i // batch_size) % 8 == 0
            ):
                torch.cuda.empty_cache()

        return dist_mat

    except RuntimeError as e:

        error_msg = str(e).lower()

        if (
            "out of memory" in error_msg
            or "cuda error" in error_msg
        ):

            print(
                "[Warning] CUDA OOM during "
                "Euclidean distance computation."
            )

            print(
                "[Warning] Falling back to CPU "
                "batch-wise distance computation..."
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Move features to CPU.
            qf_cpu = qf.float().cpu()
            gf_cpu = gf.float().cpu()

            dist_mat = np.empty(
                (m, n),
                dtype=np.float32,
            )

            for i in range(
                0,
                m,
                batch_size,
            ):

                end = min(
                    i + batch_size,
                    m,
                )

                q_batch = qf_cpu[i:end]

                with torch.no_grad():

                    dist_batch = torch.cdist(
                        q_batch,
                        gf_cpu,
                        p=2,
                    )

                dist_mat[i:end] = (
                    dist_batch
                    .numpy()
                )

                del dist_batch
                del q_batch

            del qf_cpu
            del gf_cpu

            return dist_mat

        raise


# ============================================================
# Cosine Similarity
# ============================================================

def cosine_similarity(qf, gf):
    """
    Compute cosine distance between query and gallery features.

    This function is kept compatible with the original API.
    """

    epsilon = 0.00001

    qf = qf.float()
    gf = gf.float()

    # Normalize features first.
    qf = torch.nn.functional.normalize(
        qf,
        dim=1,
        p=2,
    )

    gf = torch.nn.functional.normalize(
        gf,
        dim=1,
        p=2,
    )

    # Cosine similarity.
    dist_mat = qf.mm(
        gf.t()
    )

    dist_mat = dist_mat.cpu().numpy()

    # Numerical stability.
    dist_mat = np.clip(
        dist_mat,
        -1 + epsilon,
        1 - epsilon,
    )

    # Convert similarity to angular distance.
    dist_mat = np.arccos(
        dist_mat
    )

    return dist_mat


# ============================================================
# Market1501 Evaluation
# ============================================================

def eval_func(
    distmat,
    q_pids,
    g_pids,
    q_camids,
    g_camids,
    max_rank=50,
):
    """
    Evaluation with Market1501 metric.

    Key:
        For each query identity, gallery images from the
        same camera view are discarded.

    Memory-efficient implementation:
        Instead of

            np.argsort(distmat, axis=1)

        which creates a huge [num_query, num_gallery]
        int64 index matrix, this implementation sorts
        one query at a time.

    Args:
        distmat:
            np.ndarray,
            shape [num_query, num_gallery]

        q_pids:
            Query person IDs.

        g_pids:
            Gallery person IDs.

        q_camids:
            Query camera IDs.

        g_camids:
            Gallery camera IDs.

        max_rank:
            Maximum CMC rank.

    Returns:
        all_cmc
        mAP
        mINP
        num_valid_q
    """

    num_q, num_g = distmat.shape

    if num_g < max_rank:

        max_rank = num_g

        print(
            "Note: number of gallery samples is "
            "quite small, got {}".format(num_g)
        )

    all_cmc = []
    all_AP = []
    all_INP = []

    num_valid_q = 0.0

    # ========================================================
    # IMPORTANT:
    #
    # Do NOT use:
    #
    #     indices = np.argsort(distmat, axis=1)
    #
    # For MSMT17 this can create several GB of int64
    # indices.
    #
    # Instead, sort one query at a time.
    # ========================================================

    for q_idx in range(num_q):

        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # ----------------------------------------------------
        # Sort only the current query.
        # Memory:
        #
        #     O(num_gallery)
        #
        # instead of:
        #
        #     O(num_query * num_gallery)
        # ----------------------------------------------------

        order = np.argsort(
            distmat[q_idx]
        )

        remove = (
            (g_pids[order] == q_pid)
            &
            (g_camids[order] == q_camid)
        )

        keep = np.invert(remove)

        matches = (
            g_pids[order] == q_pid
        ).astype(
            np.int32
        )

        raw_cmc = matches[keep]

        if not np.any(raw_cmc):
            continue

        # ----------------------------------------------------
        # CMC
        # ----------------------------------------------------

        cmc = raw_cmc.cumsum()

        pos_idx = np.where(
            raw_cmc == 1
        )

        max_pos_idx = np.max(
            pos_idx
        )

        # ----------------------------------------------------
        # INP
        # ----------------------------------------------------

        inp = (
            cmc[max_pos_idx]
            /
            (max_pos_idx + 1.0)
        )

        all_INP.append(
            inp
        )

        cmc[cmc > 1] = 1

        all_cmc.append(
            cmc[:max_rank]
        )

        num_valid_q += 1.0

        # ----------------------------------------------------
        # AP
        # ----------------------------------------------------

        num_rel = raw_cmc.sum()

        tmp_cmc = raw_cmc.cumsum()

        y = (
            np.arange(
                1,
                tmp_cmc.shape[0] + 1,
            )
            * 1.0
        )

        tmp_cmc = (
            tmp_cmc / y
        )

        tmp_cmc = (
            np.asarray(tmp_cmc)
            *
            raw_cmc
        )

        AP = (
            tmp_cmc.sum()
            /
            num_rel
        )

        all_AP.append(
            AP
        )

    assert (
        num_valid_q > 0
    ), (
        "Error: all query identities "
        "do not appear in gallery"
    )

    # ========================================================
    # Aggregate results
    # ========================================================

    all_cmc = np.asarray(
        all_cmc,
        dtype=np.float32,
    )

    all_cmc = (
        all_cmc.sum(0)
        /
        num_valid_q
    )

    mAP = np.mean(
        all_AP
    )

    mINP = np.mean(
        all_INP
    )

    return (
        all_cmc,
        mAP,
        mINP,
        num_valid_q,
    )


# ============================================================
# R1_mAP Evaluation
# ============================================================

class R1_mAP_eval:

    def __init__(
        self,
        num_query,
        max_rank=50,
        feat_norm=True,
        reranking=False,
    ):

        super(
            R1_mAP_eval,
            self
        ).__init__()

        self.num_query = num_query
        self.max_rank = max_rank
        self.feat_norm = feat_norm
        self.reranking = reranking

        self.reset()

    # --------------------------------------------------------
    # Reset
    # --------------------------------------------------------

    def reset(self):

        self.feats = []
        self.pids = []
        self.camids = []

    # --------------------------------------------------------
    # Update
    # --------------------------------------------------------

    def update(
        self,
        output,
    ):
        """
        Called once for each batch.

        Features are moved to CPU immediately to prevent
        unnecessary GPU memory accumulation.
        """

        feat, pid, camid = output

        # Detach first to make sure no computation graph
        # is accidentally retained.
        if isinstance(feat, torch.Tensor):

            feat = (
                feat
                .detach()
                .cpu()
            )

        else:

            feat = torch.as_tensor(
                feat
            )

        self.feats.append(
            feat
        )

        self.pids.extend(
            np.asarray(
                pid
            )
        )

        self.camids.extend(
            np.asarray(
                camid
            )
        )

    # --------------------------------------------------------
    # Compute
    # --------------------------------------------------------

    def compute(self):

        # ====================================================
        # Collect all features
        # ====================================================

        feats = torch.cat(
            self.feats,
            dim=0,
        )

        # ====================================================
        # Feature normalization
        # ====================================================

        if self.feat_norm:

            feats = (
                torch.nn.functional.normalize(
                    feats,
                    dim=1,
                    p=2,
                )
            )

        # ====================================================
        # Split query / gallery
        # ====================================================

        qf = feats[
            :self.num_query
        ]

        q_pids = np.asarray(
            self.pids
        )[
            :self.num_query
        ]

        q_camids = np.asarray(
            self.camids
        )[
            :self.num_query
        ]

        gf = feats[
            self.num_query:
        ]

        g_pids = np.asarray(
            self.pids
        )[
            self.num_query:
        ]

        g_camids = np.asarray(
            self.camids
        )[
            self.num_query:
        ]

        # ====================================================
        # Basic validation
        # ====================================================

        if qf.size(0) == 0:

            raise RuntimeError(
                "No query features found."
            )

        if gf.size(0) == 0:

            raise RuntimeError(
                "No gallery features found."
            )

        # ====================================================
        # Memory-efficient evaluation
        # ====================================================
        #
        # IMPORTANT:
        #
        # The original code used:
        #
        #   q_num * g_num <= 960000000
        #
        # This is unsafe.
        #
        # For MSMT17:
        #
        #   11,659 × 82,161
        #   ≈ 957 million
        #
        # This passes the threshold and creates a huge
        # distance matrix.
        #
        # We therefore ALWAYS process queries in small batches.
        # ====================================================

        query_batch_size = 256
        distance_batch_size = 256

        cmc = np.zeros(
            self.max_rank,
            dtype=np.float64,
        )

        mAP = 0.0
        mINP = 0.0

        total_valid_q = 0.0

        num_query = qf.shape[0]

        # ====================================================
        # Query batches
        # ====================================================

        for batch_start in range(
            0,
            num_query,
            query_batch_size,
        ):

            batch_end = min(
                batch_start + query_batch_size,
                num_query,
            )

            qf_batch = qf[
                batch_start:batch_end
            ]

            q_pids_batch = q_pids[
                batch_start:batch_end
            ]

            q_camids_batch = q_camids[
                batch_start:batch_end
            ]

            # =================================================
            # Distance computation
            # =================================================

            if self.reranking:

                distmat_batch = re_ranking(
                    qf_batch,
                    gf,
                    k1=50,
                    k2=15,
                    lambda_value=0.3,
                )

            else:

                distmat_batch = (
                    euclidean_distance(
                        qf_batch,
                        gf,
                        batch_size=distance_batch_size,
                        use_half=False,
                    )
                )

            # =================================================
            # Evaluate current query batch
            # =================================================

            (
                cmc_batch,
                mAP_batch,
                mINP_batch,
                num_valid_q_batch,
            ) = eval_func(
                distmat_batch,
                q_pids_batch,
                g_pids,
                q_camids_batch,
                g_camids,
                max_rank=self.max_rank,
            )

            # =================================================
            # Weighted aggregation
            # =================================================

            if num_valid_q_batch > 0:

                previous_valid_q = (
                    total_valid_q
                )

                total_valid_q += (
                    num_valid_q_batch
                )

                cmc = (
                    cmc
                    * previous_valid_q
                    +
                    cmc_batch
                    * num_valid_q_batch
                ) / total_valid_q

                mAP = (
                    mAP
                    * previous_valid_q
                    +
                    mAP_batch
                    * num_valid_q_batch
                ) / total_valid_q

                mINP = (
                    mINP
                    * previous_valid_q
                    +
                    mINP_batch
                    * num_valid_q_batch
                ) / total_valid_q

            # =================================================
            # Release batch memory
            # =================================================

            del distmat_batch
            del qf_batch
            del q_pids_batch
            del q_camids_batch

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

        # ====================================================
        # Final validation
        # ====================================================

        assert (
            total_valid_q > 0
        ), (
            "Error: all query identities "
            "do not appear in gallery"
        )

        # ====================================================
        # IMPORTANT:
        #
        # We intentionally do NOT return the complete
        # distance matrix.
        #
        # Keeping:
        #
        #   [num_query, num_gallery]
        #
        # would defeat the memory optimization.
        #
        # The existing caller can safely use:
        #
        #   cmc, mAP, mINP, *_ = evaluator.compute()
        #
        # ====================================================

        distmat = None

        return (
            cmc,
            mAP,
            mINP,
            distmat,
            self.pids,
            self.camids,
            qf,
            gf,
        )
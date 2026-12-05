import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_distance_loss(features: torch.Tensor):
    """_summary_

    Args:
        features (torch.Tensor): [batch size, num features, hidden dim]

    Returns:
        _type_: _description_
    """
    pairwise_dist = torch.cdist(features, features, p=2)
    pairwise_dist = pairwise_dist * (
        1 - torch.eye(features.size(1), device=features.device)
    )
    max_dist = pairwise_dist.max(dim=-1, keepdim=True)[0].detach()
    loss = (max_dist - pairwise_dist).mean()
    if loss > 50:
        breakpoint()
    return loss


def maximin_loss(features: torch.Tensor):
    pairwise = torch.cdist(features, features)
    eye = torch.eye(pairwise.size(1), dtype=torch.bool, device=features.device)
    masked_dists = pairwise.masked_fill(eye.unsqueeze(0), float("inf"))
    min_dists, _ = torch.min(masked_dists, dim=-1)
    max_dist = pairwise.max(dim=-1)[0].detach()
    loss = (max_dist - min_dists).mean()
    if loss > 50:
        breakpoint()
    return loss


def orthogonal_loss(features: torch.Tensor):
    batch_size = features.size(0)
    features = F.normalize(features, p=2, dim=-1)
    identity = torch.eye(features.size(1), device=features.device).unsqueeze(
        0
    ).repeat(batch_size, 1, 1)  # [N, N]
    ortho_loss = F.mse_loss(
        torch.matmul(features, features.transpose(-2, -1)), identity
    )
    return ortho_loss


class DissimilarLoss(nn.Module):
    def __init__(self, weights: torch.Tensor):
        super(DissimilarLoss, self).__init__()
        self.weights = weights

    def forward(self, features):
        loss_pairwise = torch.tensor(0.0, device=features.device)
        loss_maxmin = maximin_loss(features)
        loss_orthogonal = orthogonal_loss(features)

        if loss_pairwise > 50 or loss_maxmin > 50 or loss_orthogonal > 50:
            breakpoint()

        loss = (
            torch.stack([loss_pairwise, loss_maxmin, loss_orthogonal], dim=0)
            * self.weights
        )
        return loss.sum()


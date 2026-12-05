from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    def __init__(self):
        super(ContrastiveLoss, self).__init__()

    def forward(self, multi_features: List[torch.Tensor], target_pids: torch.Tensor):
        loss = 0
        for feature in multi_features:
            batch_size, hidden_dim = feature.shape

            cos_sim = F.cosine_similarity(
                feature.unsqueeze(dim=0), feature.unsqueeze(dim=1), dim=-1
            )
            label_mask = target_pids.unsqueeze(0) == target_pids.unsqueeze(1)
            loss = loss + torch.where(label_mask, 1 - cos_sim, cos_sim.clamp(0.0))
        return loss.mean()

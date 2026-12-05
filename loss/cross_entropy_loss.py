import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftCrossEntroopyLoss(nn.Module):
    def __init__(self, soft_ratio: int = 1, reduction="sum"):
        super(SoftCrossEntroopyLoss, self).__init__()
        self.soft_ratio = soft_ratio

        self.fuse = getattr(torch, reduction)

    def forward(self, logits, target_pids):
        batch_size, num_classes = logits.shape
        log_probs = F.log_softmax(logits, dim=-1)

        soft_targets = torch.full(
            (batch_size, num_classes),
            (1.0 - self.soft_ratio) / num_classes,
            dtype=logits.dtype,
            device=logits.device,
        )

        soft_targets[
            torch.arange(batch_size, device=target_pids.device),
            target_pids.unsqueeze(0),
        ] = self.soft_ratio

        loss = -soft_targets * log_probs
        return self.fuse(loss, dim=-1).mean()

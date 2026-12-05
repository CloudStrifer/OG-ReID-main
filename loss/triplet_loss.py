import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd import Function

from utils import functional as func


def gather_features_no_grad(global_feat: torch.Tensor, dim: int = 0) -> torch.Tensor:
    world_size = dist.get_world_size()
    gathered_feat = [torch.zeros_like(global_feat) for _ in range(world_size)]
    dist.all_gather(gathered_feat, global_feat)
    return torch.cat(gathered_feat, dim=dim)


def gather_features_grad(global_feat: torch.Tensor, dim: int = 0) -> torch.Tensor:
    global_feat_list = func.all_gather(global_feat)
    global_feat_all = torch.cat(global_feat_list, dim=dim)
    return global_feat_all


def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1.0 * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist = dist - 2 * torch.matmul(x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def angle_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute the angle matrix between all pairs of features in a and b.

    Args:
        a: Tensor of shape [N, C]
        b: Tensor of shape [N, C]

    Returns:
        angle_mat: Tensor of shape [N, N], where angle_mat[i][j] is the angle between a[i] and b[j]
    """
    a_norm = F.normalize(a, p=2, dim=1)  # [N, C]
    b_norm = F.normalize(b, p=2, dim=1)  # [N, C]

    dist = F.cosine_similarity(a_norm.unsqueeze(1), b_norm.unsqueeze(0), dim=-1)
    dist = (1 - dist).clamp(min=1e-8)

    return dist


def cosine_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    x_norm = torch.pow(x, 2).sum(1, keepdim=True).sqrt().expand(m, n)
    y_norm = torch.pow(y, 2).sum(1, keepdim=True).sqrt().expand(n, m).t()
    xy_intersection = torch.mm(x, y.t())
    dist = xy_intersection / (x_norm * y_norm)
    dist = (1.0 - dist) / 2
    return dist


def length_dist(x, y):
    """
    Compute the absolute length (L2 norm) difference matrix between all pairs of features in a and b.

    Args:
        a: Tensor of shape [N, C]
        b: Tensor of shape [N, C]

    Returns:
        diff_mat: Tensor of shape [N, N], where diff_mat[i][j] = abs(norm(a[i]) - norm(b[j]))
    """
    x_norms = torch.norm(x, p=2, dim=1)  # Shape: [N]
    y_norms = torch.norm(y, p=2, dim=1)  # Shape: [N]
    dist = torch.abs(x_norms[:, None] - y_norms[None, :])  # Shape: [N, N]
    return dist


def hard_example_mining(dist_mat, labels, return_inds=False):
    """For each anchor, find the hardest positive and negative sample.
    Args:
      dist_mat: pytorch Variable, pair wise distance between samples, shape [N, N]
      labels: pytorch LongTensor, with shape [N]
      return_inds: whether to return the indices. Save time if `False`(?)
    Returns:
      dist_ap: pytorch Variable, distance(anchor, positive); shape [N]
      dist_an: pytorch Variable, distance(anchor, negative); shape [N]
      p_inds: pytorch LongTensor, with shape [N];
        indices of selected hard positive samples; 0 <= p_inds[i] <= N - 1
      n_inds: pytorch LongTensor, with shape [N];
        indices of selected hard negative samples; 0 <= n_inds[i] <= N - 1
    NOTE: Only consider the case in which all labels have same num of samples,
      thus we can cope with all anchors in parallel.
    """

    assert len(dist_mat.size()) == 2
    assert dist_mat.size(0) == dist_mat.size(1)
    N = dist_mat.size(0)

    # shape [N, N]
    is_pos = labels.expand(N, N).eq(labels.expand(N, N).t())
    is_neg = labels.expand(N, N).ne(labels.expand(N, N).t())

    # `dist_ap` means distance(anchor, positive)
    # both `dist_ap` and `relative_p_inds` with shape [N, 1]
    dist_ap, relative_p_inds = torch.max(
        dist_mat[is_pos].contiguous().view(N, -1), 1, keepdim=True
    )
    # `dist_an` means distance(anchor, negative)
    # both `dist_an` and `relative_n_inds` with shape [N, 1]
    dist_an, relative_n_inds = torch.min(
        dist_mat[is_neg].contiguous().view(N, -1), 1, keepdim=True
    )
    # shape [N]
    dist_ap = dist_ap.squeeze(1)
    dist_an = dist_an.squeeze(1)

    if return_inds:
        # shape [N, N]
        ind = (
            labels.new()
            .resize_as_(labels)
            .copy_(torch.arange(0, N).long())
            .unsqueeze(0)
            .expand(N, N)
        )
        # shape [N, 1]
        p_inds = torch.gather(
            ind[is_pos].contiguous().view(N, -1), 1, relative_p_inds.data
        )
        n_inds = torch.gather(
            ind[is_neg].contiguous().view(N, -1), 1, relative_n_inds.data
        )
        # shape [N]
        p_inds = p_inds.squeeze(1)
        n_inds = n_inds.squeeze(1)
        return dist_ap, dist_an, p_inds, n_inds

    return dist_ap, dist_an


class TripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(self, margin=None, hard_factor=0.0):
        self.margin = margin
        self.hard_factor = hard_factor
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False, **kwargs):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels)

        dist_ap = dist_ap * (1.0 + self.hard_factor)
        dist_an = dist_an * (1.0 - self.hard_factor)

        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)
        return loss, dist_ap, dist_an

class WeightTripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(self, margin=None, hard_factor=0.0):
        self.margin = margin
        self.hard_factor = hard_factor
        if margin is not None:
            self.ranking_loss = nn.SoftMarginLoss()
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False, **kwargs):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels)

        dist_ap = dist_ap * (1.0 + self.hard_factor)
        dist_an = dist_an * (1.0 - self.hard_factor)

        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if isinstance(self.ranking_loss, nn.MarginRankingLoss):
            loss = torch.divide(
                self.ranking_loss(dist_an, dist_ap, y),
                (dist_an - self.margin <= dist_ap).sum().clamp(1.0),
            )
        else:
            loss = torch.divide(
                self.ranking_loss(dist_an - self.margin - dist_ap, y),
                torch.sum(dist_an - self.margin <= dist_ap).sum().clamp(1.0),
            )
        return loss, dist_ap, dist_an


class HistoryTripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(
        self,
        num_pids: int,
        margin: float = None,
        hard_factor: float = 0.0,
        device: torch.device = "cuda",
    ):
        self.margin = margin
        self.hard_factor = hard_factor
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

        self.num_pids = num_pids
        self.dist_ap_his = torch.full((self.num_pids,), -1.0).to(device).detach()  # max
        self.dist_an_his = (
            torch.full((self.num_pids,), 1000.0).to(device).detach()
        )  # min
        self.mean_dist = None

    def update(self, dist_mean, labels, dist_ap, dist_an):
        if self.mean_dist is None:
            self.mean_dist = dist_mean
        else:
            decay_factor = min(dist_mean / self.mean_dist, 1.0)
            self.dist_ap_his = self.dist_ap_his * decay_factor

        labels_gl = gather_features_no_grad(labels)
        dist_ap_gl = gather_features_no_grad(dist_ap)
        dist_an_gl = gather_features_no_grad(dist_an)
        dist_ap_mask = self.dist_ap_his[labels_gl] < dist_ap_gl
        self.dist_ap_his[labels_gl[dist_ap_mask]] = dist_ap_gl[dist_ap_mask]
        dist_an_mask = self.dist_an_his[labels_gl] > dist_an_gl
        self.dist_an_his[labels_gl[dist_an_mask]] = dist_an_gl[dist_an_mask]
        self.dist_ap_his = self.dist_ap_his.detach()
        self.dist_an_his = self.dist_an_his.detach()

    def __call__(self, global_feat, labels, normalize_feature=False, **kwargs):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels)

        self.update(dist_mat.mean().detach(), labels, dist_ap, dist_an)

        dist_ap = dist_ap * (1.0 + self.hard_factor)
        dist_an = dist_an * (1.0 - self.hard_factor)

        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if self.margin is not None:
            loss_0 = self.ranking_loss(dist_an, dist_ap, y)
            loss_1 = self.ranking_loss(
                dist_an, self.dist_ap_his[labels] * (1.0 + self.hard_factor), y
            )
            loss_2 = self.ranking_loss(
                self.dist_an_his[labels] * (1.0 + self.hard_factor), dist_ap, y
            )
            loss = loss_0 + loss_1 + loss_2
        else:
            loss = (
                self.ranking_loss(dist_an - dist_ap, y)
                + self.ranking_loss(
                    dist_an - self.dist_ap_his[labels] * (1.0 + self.hard_factor), y
                )
                + self.ranking_loss(
                    self.dist_an_his[labels] * (1.0 + self.hard_factor) - dist_ap, y
                )
            )

        return loss, dist_ap, dist_an


class DirectionTripletLoss(nn.Module):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(
        self,
        num_imgs: int,
        hidden_size: int,
        margin: int = None,
        hard_factor: float = 0.0,
        device: str = "cuda",
    ):
        super(DirectionTripletLoss, self).__init__()
        self.num_imgs = num_imgs
        self.hidden_size = hidden_size
        self.margin = margin
        self.hard_factor = hard_factor
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

        self.direc_bank = torch.zeros((num_imgs, hidden_size), device=device)

    def forward(self, global_feat, labels, marks, normalize_feature=False):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)

        def grad_hook(grad):
            # grad: grad for global_feat [N, C]
            with torch.no_grad():
                mask = torch.all(self.direc_bank[marks] == 0, dim=1)
                factor = F.cosine_similarity(self.direc_bank[marks], grad, dim=-1)
                factor[mask] = 1.0
                factor = (factor + 1.0) / 2
                factor = factor.view(-1, 1)
                updated_grad = grad * factor

                world_size = dist.get_world_size()
                all_marks_list = [torch.empty_like(marks) for _ in range(world_size)]
                all_grads_list = [
                    torch.empty_like(updated_grad) for _ in range(world_size)
                ]
                dist.all_gather(all_marks_list, marks)
                dist.all_gather(all_grads_list, updated_grad)
                all_marks = torch.cat(all_marks_list, dim=0)
                all_grads = torch.cat(all_grads_list, dim=0)
                self.direc_bank.index_add_(dim=0, index=all_marks, source=all_grads)
                self.direc_bank = self.direc_bank.detach()

                return updated_grad

        global_feat.register_hook(grad_hook)

        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels)

        dist_ap = dist_ap * (1.0 + self.hard_factor)
        dist_an = dist_an * (1.0 - self.hard_factor)

        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)
        return loss, dist_ap, dist_an


class SplitTripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(self, margin=None, hard_factor=0.0):
        self.margin = margin
        self.hard_factor = hard_factor
        self.angle_ranking_loss = nn.SoftMarginLoss()

        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False, **kwargs):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)

        # angle dist
        angle_dist_mat = angle_dist(global_feat, global_feat)
        assert torch.all(angle_dist_mat >= 0), "[SplitTripletLoss] Negtive Angle Dist!"
        angle_dist_ap, angle_dist_an = hard_example_mining(angle_dist_mat, labels)

        angle_dist_ap = angle_dist_ap * (1.0 + self.hard_factor)
        angle_dist_an = angle_dist_an * (1.0 - self.hard_factor)

        angle_y = angle_dist_an.new().resize_as_(angle_dist_an).fill_(1)
        angle_loss = self.angle_ranking_loss(angle_dist_an - angle_dist_ap, angle_y)

        # length dist
        length_dist_mat = length_dist(global_feat, global_feat)
        assert torch.all(
            length_dist_mat >= 0
        ), "[SplitTripletLoss] Negtive Length Dist!"
        length_dist_ap, length_dist_an = hard_example_mining(length_dist_mat, labels)

        length_dist_ap = length_dist_ap * (1.0 + self.hard_factor)
        length_dist_an = length_dist_an * (1.0 - self.hard_factor)

        length_y = length_dist_an.new().resize_as_(length_dist_an).fill_(1)
        if self.margin is not None:
            length_loss = self.ranking_loss(length_dist_an, length_dist_ap, length_y)
        else:
            length_loss = self.ranking_loss(length_dist_an - length_dist_ap, length_y)

        loss = angle_loss + length_loss
        return loss, angle_dist_ap, angle_dist_an, length_dist_ap, length_dist_an


class MultiTripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(
        self,
        margin=None,
        hard_factor: float = 0.0,
        levels: int = 12,
        randperm: bool = False,
    ):
        self.margin = margin
        self.hard_factor = hard_factor
        self.levels = levels
        self.randperm = randperm

        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False, **kwargs):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)

        batch_size, hidden_dim = global_feat.shape
        dim_block = hidden_dim // self.levels

        if self.randperm:
            index = torch.randperm(hidden_dim, device=global_feat.device)
            global_feat = global_feat[:, index]

        loss, dist_ap_l, dist_an_l = 0.0, [], []
        for level in range(self.levels):
            local_feat = global_feat[:, level * dim_block : (level + 1) * dim_block]
            dist_mat = euclidean_dist(local_feat, local_feat)
            dist_ap, dist_an = hard_example_mining(dist_mat, labels)

            dist_ap = dist_ap * (1.0 + self.hard_factor)
            dist_an = dist_an * (1.0 - self.hard_factor)

            dist_ap_l.append(dist_ap)
            dist_an_l.append(dist_an)

            y = dist_an.new().resize_as_(dist_an).fill_(1)
            if self.margin is not None:
                local_loss = self.ranking_loss(dist_an, dist_ap, y)
            else:
                local_loss = self.ranking_loss(dist_an - dist_ap, y)

            loss = loss + local_loss
        return loss, dist_ap_l, dist_an_l

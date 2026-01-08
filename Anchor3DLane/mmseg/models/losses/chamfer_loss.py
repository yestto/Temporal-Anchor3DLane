# mmseg/models/losses/chamfer_loss.py
import torch
import torch.nn as nn

def chamfer_pointset_distance(a, b, reduction='mean'):
    # a: (B, N, D), b: (B, M, D)
    B, N, D = a.shape
    M = b.shape[1]
    # compute pairwise squared distances
    diff = a.unsqueeze(2) - b.unsqueeze(1)  # (B, N, M, D)
    dist2 = (diff ** 2).sum(-1)            # (B, N, M)
    # for each point in a, distance to nearest in b
    a2b = dist2.min(dim=2)[0]              # (B, N)
    b2a = dist2.min(dim=1)[0]              # (B, M)
    if reduction == 'mean':
        return (a2b.mean(dim=1) + b2a.mean(dim=1)).mean()
    if reduction == 'sum':
        return (a2b.sum(dim=1) + b2a.sum(dim=1)).sum()
    return (a2b.mean(dim=1) + b2a.mean(dim=1))

class ChamferLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
    def forward(self, pred_pts, gt_pts):
        # pred_pts / gt_pts: (B, N_pred/gt, 3) or (B, N, 2) depending on usage
        return chamfer_pointset_distance(pred_pts, gt_pts, reduction=self.reduction)

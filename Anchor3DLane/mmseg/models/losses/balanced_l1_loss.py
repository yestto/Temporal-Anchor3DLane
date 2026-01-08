# mmseg/models/losses/balanced_l1_loss.py
import math
import torch
import torch.nn.functional as F
from torch import nn

def balanced_l1_loss(pred, target, beta=1.0, alpha=0.5, gamma=1.5, reduction='mean'):
    # Implementation adapted from Libra R-CNN style balanced L1
    diff = torch.abs(pred - target)
    b = math.exp(gamma / alpha) - 1.0  # Use math.exp for float
    loss = torch.where(
        diff < beta,
        alpha / b * (b * diff + 1.0) * torch.log(b * diff / beta + 1.0) - alpha * diff,
        gamma * diff + gamma / b - alpha * beta
    )
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss


class BalancedL1Loss(nn.Module):
    def __init__(self, beta=1.0, alpha=0.5, gamma=1.5, reduction='mean'):
        super().__init__()
        self.beta = beta
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target, weight=None):
        loss = balanced_l1_loss(pred, target, self.beta, self.alpha, self.gamma, self.reduction)
        if weight is not None:
            loss = loss * weight
        return loss

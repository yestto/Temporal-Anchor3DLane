# mmseg/models/losses/temporal_consistency_loss.py
"""
Temporal Consistency Loss for Temporal-Anchor3DLane.
Penalizes large discrepancies between consecutive frame predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConsistencyLoss(nn.Module):
    """
    Temporal consistency loss that encourages smooth predictions across frames.
    
    This loss penalizes large differences between predictions from consecutive
    frames, promoting temporal stability in lane detection.
    
    Args:
        reduction (str): Reduction method - 'mean', 'sum', or 'none'.
        smooth_type (str): Type of smoothing - 'l1', 'smooth_l1', or 'l2'.
        beta (float): Beta parameter for smooth L1 loss.
    """
    
    def __init__(self, reduction='mean', smooth_type='smooth_l1', beta=1.0):
        super(TemporalConsistencyLoss, self).__init__()
        self.reduction = reduction
        self.smooth_type = smooth_type
        self.beta = beta
    
    def forward(self, pred_t, pred_t_minus_1, weight=None, valid_mask=None):
        """
        Compute temporal consistency loss.
        
        Args:
            pred_t: Predictions at time t, shape (N, L, D) or (N, D)
            pred_t_minus_1: Predictions at time t-1, same shape as pred_t
            weight: Optional weight tensor, broadcastable to pred shape
            valid_mask: Optional mask for valid predictions (visibility)
            
        Returns:
            Temporal consistency loss value
        """
        if pred_t.shape != pred_t_minus_1.shape:
            raise ValueError(f"Prediction shapes must match: {pred_t.shape} vs {pred_t_minus_1.shape}")
        
        # Compute difference based on loss type
        if self.smooth_type == 'l1':
            diff = torch.abs(pred_t - pred_t_minus_1)
        elif self.smooth_type == 'smooth_l1':
            diff = F.smooth_l1_loss(pred_t, pred_t_minus_1, reduction='none', beta=self.beta)
        elif self.smooth_type == 'l2':
            diff = (pred_t - pred_t_minus_1) ** 2
        else:
            raise ValueError(f"Unknown smooth_type: {self.smooth_type}")
        
        # Apply weight if provided
        if weight is not None:
            diff = diff * weight
            
        # Apply valid mask if provided (for visibility-based masking)
        if valid_mask is not None:
            diff = diff * valid_mask
            valid_count = valid_mask.sum() + 1e-6
        else:
            valid_count = diff.numel()
        
        # Reduction
        if self.reduction == 'mean':
            if valid_mask is not None:
                return diff.sum() / valid_count
            return diff.mean()
        elif self.reduction == 'sum':
            return diff.sum()
        else:
            return diff


def temporal_consistency_loss(pred_t, pred_t_minus_1, weight=None, 
                               reduction='mean', smooth_type='smooth_l1', beta=1.0):
    """
    Functional interface for temporal consistency loss.
    
    Args:
        pred_t: Predictions at time t
        pred_t_minus_1: Predictions at time t-1
        weight: Optional weight tensor
        reduction: 'mean', 'sum', or 'none'
        smooth_type: 'l1', 'smooth_l1', or 'l2'
        beta: Beta for smooth L1
        
    Returns:
        Loss value
    """
    loss_fn = TemporalConsistencyLoss(reduction, smooth_type, beta)
    return loss_fn(pred_t, pred_t_minus_1, weight)

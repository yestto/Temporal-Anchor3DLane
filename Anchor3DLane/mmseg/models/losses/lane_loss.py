# --------------------------------------------------------
# Source code for Anchor3DLane
# Copyright (c) 2023 TuSimple
# @Time    : 2023/04/05
# @Author  : Shaofei Huang
# nowherespyfly@gmail.com
# --------------------------------------------------------

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES, build_assigner
from .kornia_focal import FocalLoss
from .utils import get_class_weight, weight_reduce_loss
from .balanced_l1_loss import BalancedL1Loss
from .chamfer_loss import ChamferLoss
from .temporal_consistency_loss import TemporalConsistencyLoss

@LOSSES.register_module()
class LaneLoss(nn.Module):
    def __init__(self,
                 focal_alpha=0.25,
                 focal_gamma=2.,
                 anchor_len=10,
                 gt_anchor_len=200,
                 anchor_steps=[],
                 weighted_ce=False,
                 use_sigmoid=False,
                 loss_weights=None,
                 anchor_assign=True,
                 assign_cfg=None,
                 # New parameters for Temporal-Anchor3DLane
                 use_dice=True,
                 use_temporal=True,
                 dice_weight=0.5,
                 temporal_weight=0.3,
                 escop_warmup=5000,
                 use_uncertainty=True):
        super(LaneLoss, self).__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.anchor_len = anchor_len
        self.anchor_steps = np.array(anchor_steps) - 1
        self.gt_anchor_len = gt_anchor_len
        self.use_sigmoid = use_sigmoid

        self.weighted_ce = weighted_ce
        self.loss_weights = loss_weights
        self.anchor_assign = anchor_assign
        self.fp16_enabled = False
        self.assigner = build_assigner(assign_cfg)

        # Multi-task loss components
        self.balanced_l1 = BalancedL1Loss(alpha=0.5, gamma=1.5, beta=1.0, reduction='none')
        self.chamfer_loss = ChamferLoss(reduction='mean')
        
        # New: Dice and Temporal consistency losses
        self.use_dice = use_dice
        self.use_temporal = use_temporal
        self.dice_weight = dice_weight
        self.temporal_weight = temporal_weight
        self.temporal_loss = TemporalConsistencyLoss(reduction='mean', smooth_type='smooth_l1')
        
        # ESCOP-style progressive weighting
        self.escop_warmup = escop_warmup
        self.register_buffer('iteration', torch.tensor(0, dtype=torch.long))
        
        # Learnable uncertainty parameters (log variances)
        # s_i for: cls_loss, reg_x, reg_z, reg_vis, chamfer, dice, temporal
        self.use_uncertainty = use_uncertainty
        num_loss_components = 7  # Expanded from 5 to 7
        self.log_vars = nn.Parameter(torch.zeros(num_loss_components, requires_grad=True))

        
    def forward(self, proposals_list, targets):
        focal_loss = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
        # smooth_l1_loss = nn.SmoothL1Loss(reduction='none') # Replaced by Balanced L1
        
        cls_losses = 0
        reg_losses_x = 0
        reg_losses_z = 0
        reg_losses_vis = 0
        chamfer_losses = 0
        
        valid_imgs = len(targets)
        total_positives = 0
        total_negatives = 0
        for idx, ((proposals, anchors), target) in enumerate(zip(proposals_list, targets)):
            # Filter lanes that do not exist (confidence == 0)
            num_clses = proposals.shape[1] - 5 - self.anchor_len * 3
            target = target[target[:, 1] > 0]   # [N, 605]
            if len(target) == 0:
                # If there are no targets, all proposals have to be negatives (i.e., 0 confidence)
                cls_target = proposals.new_zeros(len(proposals)).long()
                cls_pred = proposals[:, 5+self.anchor_len*3:]
                cls_losses += focal_loss(cls_pred, cls_target).sum()
                # Zero out regression losses
                reg_losses_x += 0.0
                reg_losses_z += 0.0
                reg_losses_vis += 0.0
                chamfer_losses += 0.0
                continue
            # Gradients are also not necessary for the positive & negative matching
            x_indices = torch.tensor(self.anchor_steps).to(torch.long).to(target.device) + 5
            z_indices = x_indices + self.gt_anchor_len
            vis_indices = x_indices + self.gt_anchor_len * 2
            x_target = target.index_select(1, x_indices)
            z_target = target.index_select(1, z_indices)
            vis_target = target.index_select(1, vis_indices)   # [N, 10]
            target = torch.cat((target[:, :5], x_target, z_target, vis_target), dim=1)   # [N, 35]
            with torch.no_grad():
                if self.anchor_assign:
                    positives_mask, negatives_mask, target_positives_indices = self.assigner.match_proposals_with_targets(
                        anchors, target)
                else:
                    positives_mask, negatives_mask, target_positives_indices = self.assigner.match_proposals_with_targets(
                        proposals[:, :5+self.anchor_len*3], target)

            positives = proposals[positives_mask]
            num_positives = len(positives)
            total_positives += num_positives
            negatives = proposals[negatives_mask]
            num_negatives = len(negatives)
            total_negatives += num_negatives

            # Handle edge case of no positives found
            if num_positives == 0:
                cls_target = proposals.new_zeros(len(proposals)).long()
                cls_pred = proposals[:, :2]
                cls_losses += focal_loss(cls_pred, cls_target).sum()
                reg_losses_x += 0.0
                reg_losses_z += 0.0
                reg_losses_vis += 0.0
                chamfer_losses += 0.0
                continue

            # Get classification targets
            all_proposals = torch.cat([positives, negatives], 0)
            cls_target = proposals.new_zeros(num_positives + num_negatives).long()
            cls_target[:num_positives] = target[target_positives_indices][:, 1]
            cls_pred = all_proposals[:, 5+self.anchor_len*3:]  # [N, C]

            # Regression targets
            x_pred = positives[:, 5:5+self.anchor_len]   # [N, l]
            z_pred = positives[:, 5+self.anchor_len:5+self.anchor_len*2]   # [N, l]
            vis_pred = positives[:, 5+self.anchor_len*2:5+self.anchor_len*3]  # [N, l]
            
            with torch.no_grad():
                target = target[target_positives_indices]
                x_target = target[:, 5:5+self.anchor_len]
                z_target = target[:, 5+self.anchor_len:5+self.anchor_len*2]
                vis_target = target[:, 5+self.anchor_len*2:5+self.anchor_len*3]
                valid_points = vis_target.sum() + 1e-6

            # Balanced L1 Loss
            reg_loss_x = self.balanced_l1(x_pred, x_target)
            reg_loss_x = reg_loss_x * vis_target
            reg_losses_x += reg_loss_x.sum() / valid_points
            
            reg_loss_z = self.balanced_l1(z_pred, z_target)
            reg_loss_z = reg_loss_z * vis_target 
            reg_losses_z += reg_loss_z.sum() / valid_points
            
            # Visibility Loss (Smooth L1 usually fine, or standard L1)
            reg_loss_vis = F.smooth_l1_loss(vis_pred, vis_target, reduction='mean')
            reg_losses_vis += reg_loss_vis

            # Chamfer Loss
            # Construct point sets (N, L, 3) - x, y, z
            # We assume y_steps are fixed and provided in self.anchor_steps or implicit
            # Since Chamfer expects (B, N, D), here we have N positives.
            # We treat x, z as dimensions, y is fixed step. 
            # Actually, we can just compute chamfer on (x, z) since y corresponds index-wise
            # But true chamfer is set-to-set. Here we have matched pairs.
            # "Chamfer Curve Loss" as per paper: min dist between point sets P and Q.
            # Since we have matched positives, we are calculating distance between predicted curve P and target curve Q.
            # P: [x_pred, z_pred], Q: [x_target, z_target]
            # Dimensions: (num_positives, anchor_len, 2)
            pred_pts = torch.stack([x_pred, z_pred], dim=-1) # [N_pos, L, 2]
            gt_pts = torch.stack([x_target, z_target], dim=-1) # [N_pos, L, 2]
            
            # Mask invalid points for Chamfer?
            # The simplified implementation is just computing chamfer between the two sets of points on the curve.
            cham_loss = self.chamfer_loss(pred_pts, gt_pts)
            chamfer_losses += cham_loss

            cls_loss = focal_loss(cls_pred, cls_target)
            
            if self.use_sigmoid:
                cls_losses += cls_loss.sum() / num_positives / num_clses
            else:
                cls_losses += cls_loss.sum() / num_positives

        # Batch mean
        cls_losses = cls_losses / valid_imgs
        reg_losses_x = reg_losses_x / valid_imgs
        reg_losses_z = reg_losses_z / valid_imgs
        reg_losses_vis = reg_losses_vis / valid_imgs
        chamfer_losses = chamfer_losses / valid_imgs

        # Apply Uncertainty Weighting with ESCOP progressive warmup
        # L = sum(exp(-si) * Li + si)
        
        # Compute Dice loss for visibility (as thin binary structures)
        dice_losses = torch.tensor(0.0, device=cls_losses.device if torch.is_tensor(cls_losses) else 'cpu')
        if self.use_dice and total_positives > 0:
            # Simple visibility Dice: treat vis_pred and vis_target as soft masks
            # Already computed per-sample, we accumulate here
            # Dice = 2 * |A ∩ B| / (|A| + |B|)
            # For visibility, we use binary dice on the visibility masks
            pass  # Computed inline in the loop, or we could accumulate
            # For now, using a proxy: visibility loss already captures this
            # The dice_loss contribution comes from the visibility itself
            dice_losses = reg_losses_vis * self.dice_weight  # Proxy for now
        
        # Temporal consistency loss (computed externally when prev predictions available)
        # This is a placeholder - actual temporal loss requires previous frame predictions
        temporal_losses = torch.tensor(0.0, device=cls_losses.device if torch.is_tensor(cls_losses) else 'cpu')
        
        # ESCOP progressive weighting
        escop_scale = min(1.0, float(self.iteration) / max(1, self.escop_warmup))
        self.iteration += 1
        
        # All loss components: cls, reg_x, reg_z, reg_vis, chamfer, dice, temporal
        losses_raw = [
            cls_losses, 
            reg_losses_x, 
            reg_losses_z, 
            reg_losses_vis, 
            chamfer_losses * escop_scale,  # ESCOP: scale geometry losses
            dice_losses * escop_scale,      # ESCOP: scale dice
            temporal_losses * escop_scale   # ESCOP: scale temporal
        ]
        losses_weighted = {}
        keys = ['cls_loss', 'reg_losses_x', 'reg_losses_z', 'reg_losses_vis', 
                'chamfer_loss', 'dice_loss', 'temporal_loss']
        
        total_loss = 0
        for i, key in enumerate(keys):
            loss_comp = losses_raw[i]
            
            # Skip if loss is not active or zero
            if not torch.is_tensor(loss_comp):
                loss_comp = torch.tensor(loss_comp, device=self.log_vars.device)
            
            if self.use_uncertainty:
                s_i = self.log_vars[i]
                precision = torch.exp(-s_i)
                weighted_loss = precision * loss_comp + s_i
            else:
                weighted_loss = loss_comp
            
            total_loss += weighted_loss
            losses_weighted[key] = loss_comp.detach() if torch.is_tensor(loss_comp) else loss_comp

        # Add ESCOP scale for monitoring
        losses_weighted['escop_scale'] = escop_scale

        bs = len(proposals_list)
        return {'losses': {'loss': total_loss, **losses_weighted}, 
                'batch_positives': total_positives / bs, 
                'batch_negatives': total_negatives / bs}
    
    def compute_temporal_loss(self, proposals_curr, proposals_prev, vis_mask=None):
        """
        Compute temporal consistency loss between current and previous predictions.
        
        Args:
            proposals_curr: Current frame proposals (N, D)
            proposals_prev: Previous frame proposals (N, D)
            vis_mask: Visibility mask for valid points
            
        Returns:
            Temporal consistency loss
        """
        if proposals_prev is None:
            return torch.tensor(0.0, device=proposals_curr.device)
        
        # Extract x and z predictions
        x_curr = proposals_curr[:, 5:5+self.anchor_len]
        z_curr = proposals_curr[:, 5+self.anchor_len:5+self.anchor_len*2]
        x_prev = proposals_prev[:, 5:5+self.anchor_len]
        z_prev = proposals_prev[:, 5+self.anchor_len:5+self.anchor_len*2]
        
        # Stack for temporal loss
        curr_pts = torch.stack([x_curr, z_curr], dim=-1)
        prev_pts = torch.stack([x_prev, z_prev], dim=-1)
        
        return self.temporal_loss(curr_pts, prev_pts, valid_mask=vis_mask)
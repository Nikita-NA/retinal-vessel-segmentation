"""
Loss Functions for Retinal Vessel Segmentation
1. BCE Loss                  — baseline
2. Dice + BCE combined       — standard segmentation loss
3. Focal Tversky Loss        — handles class imbalance, penalises FN
4. Hybrid Focal Tversky + clDice — novel combination (your contribution)

clDice reference: Shit et al. CVPR 2021
  "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# 1. BCE Loss
# ─────────────────────────────────────────────

class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        return self.bce(pred, target)


# ─────────────────────────────────────────────
# 2. Dice + BCE
# ─────────────────────────────────────────────

def dice_loss(pred, target, smooth=1.0):
    pred_f   = pred.view(-1)
    target_f = target.view(-1)
    intersection = (pred_f * target_f).sum()
    return 1 - (2. * intersection + smooth) / (pred_f.sum() + target_f.sum() + smooth)


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        bce  = self.bce(pred, target)
        dice = dice_loss(pred, target)
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


# ─────────────────────────────────────────────
# 3. Focal Tversky Loss
# ─────────────────────────────────────────────

class FocalTverskyLoss(nn.Module):
    """
    Tversky loss with focal exponent.
    alpha: weight for FP, beta: weight for FN (set beta > alpha to penalise FN more)
    gamma: focal parameter (>1 focuses on hard examples)
    """
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1.0):
        super().__init__()
        self.alpha  = alpha
        self.beta   = beta
        self.gamma  = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        pred_f   = pred.view(-1)
        target_f = target.view(-1)

        TP = (pred_f * target_f).sum()
        FP = ((1 - target_f) * pred_f).sum()
        FN = (target_f * (1 - pred_f)).sum()

        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        focal_tversky = (1 - tversky) ** self.gamma
        return focal_tversky


# ─────────────────────────────────────────────
# 4. Hybrid Focal Tversky + clDice  ← YOUR CONTRIBUTION
# ─────────────────────────────────────────────

def soft_skeletonize(x, iters=5):
    """
    Differentiable soft skeletonization via iterative erosion/dilation.
    Approximates the medial axis for topology-aware loss.
    x: (B, 1, H, W) float tensor in [0, 1]
    """
    min_pool = lambda t: -F.max_pool2d(-t, kernel_size=3, stride=1, padding=1)
    max_pool = lambda t:  F.max_pool2d( t, kernel_size=3, stride=1, padding=1)

    x_skel = x
    for _ in range(iters):
        eroded  = min_pool(x)
        dilated = max_pool(eroded)
        x_skel  = F.relu(x_skel - dilated)
        x       = eroded
    return x_skel


def cl_dice_loss(pred, target, iters=5, smooth=1.0):
    """
    Centreline Dice loss (clDice).
    Penalises breaks in tubular topology.
    """
    skel_pred   = soft_skeletonize(pred,   iters)
    skel_target = soft_skeletonize(target, iters)

    # Precision: how much of pred skeleton overlaps with target
    tprec = (skel_pred * target).sum() + smooth
    tprec = tprec / (skel_pred.sum() + smooth)

    # Recall: how much of target skeleton overlaps with pred
    tsens = (skel_target * pred).sum() + smooth
    tsens = tsens / (skel_target.sum() + smooth)

    cl_dice = 1 - 2 * (tprec * tsens) / (tprec + tsens)
    return cl_dice


class HybridFocalTverskyClDiceLoss(nn.Module):
    """
    Hybrid loss = λ * FocalTversky + (1-λ) * clDice
    Novel contribution: combines topology-preserving clDice
    with class-imbalance-aware Focal Tversky.

    Best for thin vessel segmentation where:
    - FocalTversky handles foreground/background imbalance
    - clDice penalises disconnected vessel predictions
    """
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75,
                 lam=0.5, skel_iters=5, smooth=1.0):
        super().__init__()
        self.focal_tversky = FocalTverskyLoss(alpha, beta, gamma, smooth)
        self.lam        = lam
        self.skel_iters = skel_iters
        self.smooth     = smooth

    def forward(self, pred, target):
        ft  = self.focal_tversky(pred, target)
        cld = cl_dice_loss(pred, target, self.skel_iters, self.smooth)
        return self.lam * ft + (1 - self.lam) * cld


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def get_loss(name):
    """
    name: 'bce' | 'dice_bce' | 'focal_tversky' | 'hybrid'
    """
    name = name.lower()
    if name == 'bce':
        return BCELoss()
    elif name == 'dice_bce':
        return DiceBCELoss()
    elif name == 'focal_tversky':
        return FocalTverskyLoss()
    elif name == 'hybrid':
        return HybridFocalTverskyClDiceLoss()
    else:
        raise ValueError(f"Unknown loss: {name}. Choose: bce, dice_bce, focal_tversky, hybrid")

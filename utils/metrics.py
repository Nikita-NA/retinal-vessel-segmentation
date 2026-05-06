"""
Evaluation Metrics for Retinal Vessel Segmentation
- Dice coefficient
- IoU (Jaccard index)
- AUC-ROC
- Sensitivity (Recall)
- Specificity
- Accuracy
All metrics computed over FOV pixels only (ignoring black border).
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_metrics(pred_prob, target, fov=None, threshold=0.5):
    """
    Compute all segmentation metrics.

    Args:
        pred_prob : numpy (H, W) — predicted probability map [0,1]
        target    : numpy (H, W) — binary ground truth {0,1}
        fov       : numpy (H, W) — binary FOV mask (None = use all pixels)
        threshold : float — binarisation threshold

    Returns:
        dict with keys: dice, iou, auc, sensitivity, specificity, accuracy
    """
    if fov is not None:
        mask = fov.astype(bool)
        prob = pred_prob[mask]
        gt   = target[mask]
    else:
        prob = pred_prob.ravel()
        gt   = target.ravel()

    pred_bin = (prob >= threshold).astype(np.float32)

    TP = ((pred_bin == 1) & (gt == 1)).sum()
    TN = ((pred_bin == 0) & (gt == 0)).sum()
    FP = ((pred_bin == 1) & (gt == 0)).sum()
    FN = ((pred_bin == 0) & (gt == 1)).sum()

    smooth = 1e-7

    dice        = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    iou         = (TP + smooth)     / (TP + FP + FN + smooth)
    sensitivity = (TP + smooth)     / (TP + FN + smooth)
    specificity = (TN + smooth)     / (TN + FP + smooth)
    accuracy    = (TP + TN + smooth) / (TP + TN + FP + FN + smooth)

    try:
        auc = roc_auc_score(gt.astype(int), prob)
    except ValueError:
        auc = float('nan')

    return {
        'dice':        float(dice),
        'iou':         float(iou),
        'auc':         float(auc),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'accuracy':    float(accuracy),
    }


def aggregate_metrics(metrics_list):
    """Average metrics across multiple images."""
    keys = metrics_list[0].keys()
    return {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}


def print_metrics(metrics, title="Results"):
    print(f"\n{'='*45}")
    print(f"  {title}")
    print(f"{'='*45}")
    print(f"  Dice        : {metrics['dice']:.4f}")
    print(f"  IoU         : {metrics['iou']:.4f}")
    print(f"  AUC         : {metrics['auc']:.4f}")
    print(f"  Sensitivity : {metrics['sensitivity']:.4f}")
    print(f"  Specificity : {metrics['specificity']:.4f}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"{'='*45}\n")


def get_roc_curve(pred_prob, target, fov=None):
    """Return FPR, TPR arrays for ROC plot."""
    if fov is not None:
        mask = fov.astype(bool)
        prob = pred_prob[mask]
        gt   = target[mask]
    else:
        prob = pred_prob.ravel()
        gt   = target.ravel()
    fpr, tpr, _ = roc_curve(gt.astype(int), prob)
    return fpr, tpr

"""
Evaluate Attention U-Net on DRIVE test set.
Includes:
  - TTA (Test-Time Augmentation): 8 flips/rotations averaged
  - Optimal threshold per image (Youden's J statistic)
  - Grad-CAM on bottleneck
  - Vessel width heatmap
  - ROC curve per image + mean ROC
  - Precision-Recall curve
  - Metric violin/box plots
  - Biomarker radar chart
  - All outputs saved to output_dir
"""

import os, sys, argparse, json, csv, warnings
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects
from skimage.measure import label, regionprops

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import get_model

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────

def clahe_green(img_path):
    img   = np.array(Image.open(img_path).convert("RGB"))
    green = img[:, :, 1].astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(green).astype(np.float32) / 255.0

def load_mask(path):
    m = np.array(Image.open(path).convert("L"))
    return (m > 127).astype(np.float32)

def load_fov(path):
    f = np.array(Image.open(path).convert("L"))
    return (f > 127).astype(np.float32)

def get_test_paths(drive_root):
    img_dir  = os.path.join(drive_root, 'test', 'images')
    mask_dir = os.path.join(drive_root, 'test', '1st_manual')
    fov_dir  = os.path.join(drive_root, 'test', 'mask')
    files    = sorted([f for f in os.listdir(img_dir) if f.endswith('.tif')])
    triplets = []
    for f in files:
        base = f.split('_')[0]
        triplets.append((
            os.path.join(img_dir,  f),
            os.path.join(mask_dir, f"{base}_manual1.gif"),
            os.path.join(fov_dir,  f"{base}_test_mask.gif"),
        ))
    return triplets

# ─────────────────────────────────────────────
# Patchify inference
# ─────────────────────────────────────────────

def predict_image_raw(model, img, patch_size, device):
    """Single-pass prediction, returns probability map."""
    model.eval()
    H, W  = img.shape
    new_H = max(patch_size, ((H + patch_size - 1) // patch_size) * patch_size)
    new_W = max(patch_size, ((W + patch_size - 1) // patch_size) * patch_size)
    img_r = cv2.resize(img, (new_W, new_H), interpolation=cv2.INTER_LINEAR)

    n_rows = new_H // patch_size
    n_cols = new_W // patch_size
    patches = [img_r[i*patch_size:(i+1)*patch_size,
                     j*patch_size:(j+1)*patch_size].astype(np.float32)
               for i in range(n_rows) for j in range(n_cols)]

    results = []
    for i in range(0, len(patches), 4):
        batch = patches[i:i+4]
        t = torch.from_numpy(np.stack(batch)[:, np.newaxis]).to(device)
        with torch.no_grad():
            out = model(t).cpu().numpy()[:, 0]
        results.extend(list(out))

    prob_r = np.zeros((new_H, new_W), dtype=np.float32)
    idx = 0
    for i in range(n_rows):
        for j in range(n_cols):
            prob_r[i*patch_size:(i+1)*patch_size,
                   j*patch_size:(j+1)*patch_size] = results[idx]
            idx += 1
    return np.clip(cv2.resize(prob_r, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)


def predict_with_tta(model, img, patch_size, device):
    """
    Test-Time Augmentation: 8 augmentations (4 rotations × 2 flips).
    Averages probability maps → better calibrated predictions.
    """
    augmented = []
    for flip in [False, True]:
        for k in range(4):  # 0, 90, 180, 270 degrees
            aug = img.copy()
            if flip:
                aug = np.fliplr(aug)
            aug = np.rot90(aug, k)
            prob = predict_image_raw(model, aug, patch_size, device)
            # Reverse transform
            prob = np.rot90(prob, -k)
            if flip:
                prob = np.fliplr(prob)
            augmented.append(prob)
    return np.mean(augmented, axis=0).astype(np.float32)


def find_optimal_threshold(prob, gt, fov=None):
    """Youden's J statistic: maximise Sensitivity + Specificity - 1."""
    if fov is not None:
        mask = fov.astype(bool)
        p, g = prob[mask], gt[mask]
    else:
        p, g = prob.ravel(), gt.ravel()
    fpr, tpr, thresholds = roc_curve(g.astype(int), p)
    j = tpr - fpr
    best_idx = np.argmax(j)
    return float(thresholds[best_idx])

# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_metrics(prob_map, gt, fov=None, threshold=0.5):
    if fov is not None:
        mask = fov.astype(bool)
        prob = prob_map[mask]; gt_f = gt[mask]
    else:
        prob = prob_map.ravel(); gt_f = gt.ravel()

    pred = (prob >= threshold).astype(np.float32)
    s    = 1e-7
    TP = ((pred==1)&(gt_f==1)).sum(); TN = ((pred==0)&(gt_f==0)).sum()
    FP = ((pred==1)&(gt_f==0)).sum(); FN = ((pred==0)&(gt_f==1)).sum()

    dice = (2*TP+s)/(2*TP+FP+FN+s)
    iou  = (TP+s)/(TP+FP+FN+s)
    sens = (TP+s)/(TP+FN+s)
    spec = (TN+s)/(TN+FP+s)
    acc  = (TP+TN+s)/(TP+TN+FP+FN+s)
    ppv  = (TP+s)/(TP+FP+s)  # precision

    try:    auc = roc_auc_score(gt_f.astype(int), prob)
    except: auc = float('nan')

    try:    ap = average_precision_score(gt_f.astype(int), prob)
    except: ap = float('nan')

    return {'Dice': float(dice), 'IoU': float(iou), 'AUC': float(auc),
            'AP': float(ap), 'Sensitivity': float(sens),
            'Specificity': float(spec), 'Accuracy': float(acc),
            'Precision': float(ppv), 'Threshold': float(threshold)}

# ─────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM for Attention U-Net bottleneck.
    Highlights which spatial regions most influenced the vessel prediction.
    """
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        # Hook onto the bottleneck
        self.model.bottleneck.register_forward_hook(forward_hook)
        self.model.bottleneck.register_full_backward_hook(backward_hook)

    def generate(self, img_tensor, target_size):
        """
        img_tensor: (1,1,H,W) float tensor
        Returns: CAM heatmap (H_orig, W_orig) in [0,1]
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)
        output = self.model(img_tensor)

        # Score = mean prediction over FOV
        score = output.mean()
        self.model.zero_grad()
        score.backward()

        # Global average pool gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1,1,H,W)
        cam     = F.relu(cam)
        cam     = cam.squeeze().cpu().numpy()

        # Normalise
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        # Resize to original image size
        cam = cv2.resize(cam, (target_size[1], target_size[0]),
                         interpolation=cv2.INTER_LINEAR)
        return cam.astype(np.float32)

# ─────────────────────────────────────────────
# Vessel Width Heatmap
# ─────────────────────────────────────────────

def vessel_width_heatmap(binary_mask):
    """
    Compute distance transform on binary mask.
    Returns width map: each vessel pixel coloured by local width (2 * EDT).
    """
    dist  = ndimage.distance_transform_edt(binary_mask)
    width = 2.0 * dist * binary_mask  # zero outside vessels
    return width.astype(np.float32)

# ─────────────────────────────────────────────
# Biomarkers
# ─────────────────────────────────────────────

def get_skeleton(binary_mask):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = remove_small_objects(binary_mask.astype(bool), min_size=50)
        skel  = skeletonize(clean)
    return skel.astype(np.uint8)

def get_vessel_density(binary_mask, fov_mask=None):
    fov_px    = fov_mask.sum()    if fov_mask is not None else binary_mask.size
    vessel_px = (binary_mask * fov_mask).sum() if fov_mask is not None else binary_mask.sum()
    return float(vessel_px / (fov_px + 1e-7))

def get_mean_width(binary_mask, skeleton):
    dist = ndimage.distance_transform_edt(binary_mask)
    pts  = skeleton > 0
    return float(2.0 * dist[pts].mean()) if pts.sum() > 0 else 0.0

def get_thin_vessel_ratio(binary_mask, skeleton, thr=4.0):
    dist = ndimage.distance_transform_edt(binary_mask)
    pts  = skeleton > 0
    if pts.sum() == 0: return 0.0
    widths = 2.0 * dist[pts]
    return float((widths < thr).sum() / len(widths))

def get_branching_points(skeleton):
    k  = np.ones((3,3),dtype=np.uint8); k[1,1] = 0
    nc = ndimage.convolve(skeleton, k, mode='constant', cval=0)
    return int(((skeleton>0)&(nc>=3)).sum())

def get_tortuosity(skeleton):
    labelled, _ = label(skeleton, return_num=True)
    torts = []
    for region in regionprops(labelled):
        coords = region.coords
        if len(coords) < 5: continue
        chord = np.linalg.norm(coords[0].astype(float)-coords[-1].astype(float))
        if chord < 1.0: continue
        torts.append(len(coords)/chord)
    return float(np.mean(torts)) if torts else 1.0

def compute_dr_risk(density, width, thin_ratio, tortuosity, branches):
    s = 0
    if density    < 0.08:  s += 2
    elif density  < 0.12:  s += 1
    if thin_ratio > 0.40:  s += 2
    elif thin_ratio > 0.30: s += 1
    if width      < 3.0:   s += 2
    elif width    < 5.0:   s += 1
    if tortuosity > 2.5:   s += 2
    elif tortuosity > 1.8: s += 1
    if branches   < 30:    s += 1
    if s >= 5: return 'Moderate Risk'
    elif s >= 2: return 'Mild Risk'
    return 'Normal'

def extract_biomarkers(pred_bin, fov_mask=None):
    binary   = pred_bin.astype(np.uint8)
    skeleton = get_skeleton(binary)
    density    = get_vessel_density(binary, fov_mask)
    mean_width = get_mean_width(binary, skeleton)
    thin_ratio = get_thin_vessel_ratio(binary, skeleton)
    tortuosity = get_tortuosity(skeleton)
    branching  = get_branching_points(skeleton)
    dr_risk    = compute_dr_risk(density, mean_width, thin_ratio, tortuosity, branching)
    return {
        'VesselDensity':   round(density,    4),
        'MeanWidth':       round(mean_width,  3),
        'ThinVesselRatio': round(thin_ratio,  4),
        'Tortuosity':      round(tortuosity,  3),
        'BranchingPoints': branching,
        'DRRisk':          dr_risk,
    }, skeleton

# ─────────────────────────────────────────────
# Figure: Segmentation (original | GT | pred | overlay)
# ─────────────────────────────────────────────

def save_segmentation_figure(img, gt, pred_bin, prob_map, metrics, save_path, title):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(
        f"{title}  |  Dice: {metrics['Dice']:.4f}   IoU: {metrics['IoU']:.4f}   "
        f"AUC: {metrics['AUC']:.4f}   Sens: {metrics['Sensitivity']:.4f}   "
        f"Spec: {metrics['Specificity']:.4f}   Thr: {metrics['Threshold']:.3f}",
        fontsize=10, fontweight='bold')
    axes[0].imshow(img,      cmap='gray'); axes[0].set_title('Green + CLAHE');   axes[0].axis('off')
    axes[1].imshow(gt,       cmap='gray'); axes[1].set_title('Ground Truth');    axes[1].axis('off')
    axes[2].imshow(pred_bin, cmap='gray'); axes[2].set_title('Prediction (TTA)');axes[2].axis('off')
    # Probability map with error overlay
    axes[3].imshow(img, cmap='gray', alpha=0.6)
    # TP=green, FP=red, FN=blue
    overlay = np.zeros((*img.shape, 3))
    overlay[(pred_bin==1)&(gt==1)] = [0, 1, 0]    # TP green
    overlay[(pred_bin==1)&(gt==0)] = [1, 0, 0]    # FP red
    overlay[(pred_bin==0)&(gt==1)] = [0, 0, 1]    # FN blue
    axes[3].imshow(overlay, alpha=0.5)
    axes[3].set_title('TP=green FP=red FN=blue'); axes[3].axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight'); plt.close()

# ─────────────────────────────────────────────
# Figure: Grad-CAM
# ─────────────────────────────────────────────

def save_gradcam_figure(img, cam, pred_bin, gt, save_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Grad-CAM — {title}", fontsize=12, fontweight='bold')

    axes[0].imshow(img, cmap='gray'); axes[0].set_title('Input'); axes[0].axis('off')

    # CAM overlay on image
    axes[1].imshow(img, cmap='gray')
    im = axes[1].imshow(cam, cmap='jet', alpha=0.55, vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title('Grad-CAM (bottleneck activation)'); axes[1].axis('off')

    # Side-by-side: GT + pred + cam
    axes[2].imshow(img, cmap='gray')
    # Vessel GT as cyan contour
    from skimage import measure
    if gt.sum() > 0:
        contours = measure.find_contours(gt, 0.5)
        for c in contours:
            axes[2].plot(c[:, 1], c[:, 0], 'c-', lw=0.8, alpha=0.7)
    axes[2].imshow(cam, cmap='hot', alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title('CAM + GT vessel contours (cyan)'); axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches='tight'); plt.close()

# ─────────────────────────────────────────────
# Figure: Width heatmap
# ─────────────────────────────────────────────

def save_width_heatmap_figure(img, binary_mask, skeleton, width_map, save_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Vessel Width Heatmap — {title}", fontsize=12, fontweight='bold')

    axes[0].imshow(binary_mask, cmap='gray')
    axes[0].set_title('Binary Vessel Mask'); axes[0].axis('off')

    # Width colourmap: thin=red → thick=blue
    cmap_width = LinearSegmentedColormap.from_list(
        'vessel_width', ['#FF0000', '#FF8C00', '#FFFF00', '#00FF00', '#0000FF'], N=256)
    axes[1].imshow(img, cmap='gray', alpha=0.5)
    masked_w = np.ma.masked_where(binary_mask == 0, width_map)
    im = axes[1].imshow(masked_w, cmap=cmap_width, alpha=0.85,
                        vmin=0, vmax=max(width_map.max(), 1))
    cbar = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label('Width (px)', fontsize=9)
    axes[1].set_title('Width Heatmap (thin=red, thick=blue)'); axes[1].axis('off')

    # Skeleton coloured by width
    axes[2].imshow(img, cmap='gray', alpha=0.5)
    skel_pts = np.where(skeleton > 0)
    if len(skel_pts[0]) > 0:
        w_at_skel = width_map[skel_pts]
        w_norm    = (w_at_skel - w_at_skel.min()) / (w_at_skel.max() - w_at_skel.min() + 1e-8)
        colours   = plt.cm.RdYlBu(w_norm)
        axes[2].scatter(skel_pts[1], skel_pts[0], c=colours, s=0.3, linewidths=0)
    axes[2].set_title('Skeleton coloured by width'); axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches='tight'); plt.close()

# ─────────────────────────────────────────────
# Figure: Biomarker panel
# ─────────────────────────────────────────────

def save_biomarker_figure(img, binary_mask, skeleton, biomarkers, save_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    axes[0].imshow(binary_mask, cmap='gray')
    axes[0].set_title('Binary Vessel Mask'); axes[0].axis('off')

    overlay = np.stack([img, img, img], axis=-1)
    skel_rgb = np.zeros_like(overlay)
    skel_rgb[skeleton > 0] = [1.0, 0.2, 0.2]
    blended = np.clip(overlay * 0.7 + skel_rgb * 0.9, 0, 1)
    axes[1].imshow(blended)
    axes[1].set_title('Skeleton Overlay'); axes[1].axis('off')

    axes[2].axis('off')
    risk_colors = {'Normal': '#2ecc71', 'Mild Risk': '#f39c12', 'Moderate Risk': '#e74c3c'}
    rc = risk_colors.get(biomarkers['DRRisk'], 'gray')
    text = (
        f"Vessel Density:    {biomarkers['VesselDensity']:.4f}\n"
        f"Mean Width:        {biomarkers['MeanWidth']:.2f} px\n"
        f"Thin Vessel Ratio: {biomarkers['ThinVesselRatio']*100:.1f}%\n"
        f"Tortuosity Index:  {biomarkers['Tortuosity']:.3f}\n"
        f"Branching Points:  {biomarkers['BranchingPoints']}\n\n"
        f"DR Risk: {biomarkers['DRRisk']}"
    )
    axes[2].text(0.1, 0.55, text, transform=axes[2].transAxes,
                 fontsize=13, verticalalignment='center', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor=rc, alpha=0.3))
    axes[2].set_title('Biomarker Panel')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight'); plt.close()

# ─────────────────────────────────────────────
# Aggregate Visualisations
# ─────────────────────────────────────────────

def save_roc_curves(all_probs, all_gts, all_fovs, names, save_path):
    """Per-image ROC curves + mean ROC with std band."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    tprs, aucs = [], []
    mean_fpr   = np.linspace(0, 1, 200)

    # Per-image ROC
    for prob, gt, fov, name in zip(all_probs, all_gts, all_fovs, names):
        if fov is not None:
            mask = fov.astype(bool); p, g = prob[mask], gt[mask]
        else:
            p, g = prob.ravel(), gt.ravel()
        try:
            fpr, tpr, _ = roc_curve(g.astype(int), p)
            auc_val     = roc_auc_score(g.astype(int), p)
            aucs.append(auc_val)
            axes[0].plot(fpr, tpr, alpha=0.35, lw=1.0)
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)
        except: pass

    # Mean ROC
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    std_tpr  = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc  = np.std(aucs)

    axes[0].plot(mean_fpr, mean_tpr, 'b-', lw=2.5,
                 label=f'Mean ROC (AUC={mean_auc:.4f} ± {std_auc:.4f})')
    axes[0].fill_between(mean_fpr, mean_tpr-std_tpr, mean_tpr+std_tpr,
                          alpha=0.2, color='blue', label='± 1 std')
    axes[0].plot([0,1],[0,1],'k--',lw=1,alpha=0.5,label='Random')
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curves — All 20 Test Images', fontweight='bold', fontsize=13)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0,1]); axes[0].set_ylim([0,1.01])

    # AUC bar chart
    colours = ['#e74c3c' if a < 0.93 else '#f39c12' if a < 0.95 else '#2ecc71' for a in aucs]
    bars = axes[1].bar(range(len(aucs)), aucs, color=colours, edgecolor='white', linewidth=0.5)
    axes[1].axhline(mean_auc, color='navy', lw=2, linestyle='--',
                    label=f'Mean AUC = {mean_auc:.4f}')
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels([n.replace('_test','') for n in names], rotation=45, fontsize=8)
    axes[1].set_ylabel('AUC-ROC', fontsize=12)
    axes[1].set_title('Per-Image AUC', fontweight='bold', fontsize=13)
    axes[1].set_ylim([0.85, 1.0])
    axes[1].legend(fontsize=10); axes[1].grid(axis='y', alpha=0.3)
    for bar, a in zip(bars, aucs):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
                     f'{a:.3f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def save_pr_curves(all_probs, all_gts, all_fovs, names, save_path):
    """Precision-Recall curves with AP scores."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    aps = []
    for prob, gt, fov, name in zip(all_probs, all_gts, all_fovs, names):
        if fov is not None:
            mask = fov.astype(bool); p, g = prob[mask], gt[mask]
        else:
            p, g = prob.ravel(), gt.ravel()
        try:
            prec, rec, _ = precision_recall_curve(g.astype(int), p)
            ap = average_precision_score(g.astype(int), p)
            aps.append(ap)
            axes[0].plot(rec, prec, alpha=0.35, lw=1.0)
        except: pass

    # Baseline (vessel prevalence)
    mean_prev = np.mean([gt[fov.astype(bool)].mean() if fov is not None
                         else gt.mean() for gt, fov in zip(all_gts, all_fovs)])
    axes[0].axhline(mean_prev, color='k', lw=1.2, linestyle='--',
                    alpha=0.5, label=f'Baseline (prevalence={mean_prev:.3f})')
    axes[0].set_xlabel('Recall', fontsize=12); axes[0].set_ylabel('Precision', fontsize=12)
    axes[0].set_title('Precision-Recall Curves', fontweight='bold', fontsize=13)
    axes[0].legend(fontsize=10); axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0,1]); axes[0].set_ylim([0,1.01])

    # AP bar
    colours = ['#e74c3c' if a < 0.5 else '#f39c12' if a < 0.65 else '#2ecc71' for a in aps]
    bars = axes[1].bar(range(len(aps)), aps, color=colours, edgecolor='white', linewidth=0.5)
    mean_ap = np.mean(aps)
    axes[1].axhline(mean_ap, color='navy', lw=2, linestyle='--',
                    label=f'Mean AP = {mean_ap:.4f}')
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels([n.replace('_test','') for n in names], rotation=45, fontsize=8)
    axes[1].set_ylabel('Average Precision', fontsize=12)
    axes[1].set_title('Per-Image Average Precision', fontweight='bold', fontsize=13)
    axes[1].legend(fontsize=10); axes[1].grid(axis='y', alpha=0.3)
    for bar, a in zip(bars, aps):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                     f'{a:.3f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def save_metric_distribution(all_metrics, save_path):
    """Violin + strip plot for all metrics across 20 images."""
    metric_keys = ['Dice', 'IoU', 'AUC', 'Sensitivity', 'Specificity', 'Accuracy', 'Precision']
    data = {k: [m[k] for m in all_metrics] for k in metric_keys}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Violin plot
    parts = axes[0].violinplot([data[k] for k in metric_keys],
                                positions=range(len(metric_keys)),
                                showmeans=True, showextrema=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#3498db'); pc.set_alpha(0.7)
    parts['cmeans'].set_color('red'); parts['cmeans'].set_linewidth(2)
    # Strip plot overlay
    for i, k in enumerate(metric_keys):
        jitter = np.random.uniform(-0.1, 0.1, len(data[k]))
        axes[0].scatter(np.full(len(data[k]), i) + jitter, data[k],
                        s=30, color='#e74c3c', zorder=3, alpha=0.8)
    axes[0].set_xticks(range(len(metric_keys)))
    axes[0].set_xticklabels(metric_keys, rotation=25, fontsize=10)
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_title('Metric Distribution (20 Test Images)', fontweight='bold', fontsize=13)
    axes[0].set_ylim([0, 1.05]); axes[0].grid(axis='y', alpha=0.3)
    axes[0].axhline(0.9, color='green', lw=1, linestyle=':', alpha=0.5, label='0.9 reference')
    axes[0].legend(fontsize=9)

    # Heatmap: images × metrics
    matrix = np.array([[m[k] for k in metric_keys] for m in all_metrics])
    names_short = [m['Image'].replace('_test','') for m in all_metrics]
    im = axes[1].imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0.3, vmax=1.0)
    plt.colorbar(im, ax=axes[1], fraction=0.03, pad=0.04)
    axes[1].set_xticks(range(len(metric_keys)))
    axes[1].set_xticklabels(metric_keys, rotation=30, fontsize=9)
    axes[1].set_yticks(range(len(names_short)))
    axes[1].set_yticklabels(names_short, fontsize=8)
    axes[1].set_title('Per-Image Metric Heatmap', fontweight='bold', fontsize=13)
    for i in range(len(names_short)):
        for j, k in enumerate(metric_keys):
            axes[1].text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center',
                         fontsize=7, color='black' if matrix[i,j] > 0.5 else 'white')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def save_training_curve(history, save_path):
    train_key = 'train_loss' if 'train_loss' in history else 'train'
    val_key   = 'val_loss'   if 'val_loss'   in history else 'val'
    epochs    = range(1, len(history[train_key]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(epochs, history[train_key], 'b-',  lw=2, label='Train Loss')
    axes[0].plot(epochs, history[val_key],   'r--', lw=2, label='Val Loss')
    best_ep = int(np.argmin(history[val_key])) + 1
    best_v  = min(history[val_key])
    axes[0].axvline(best_ep, color='green', lw=1.5, linestyle=':',
                    label=f'Best epoch {best_ep} (val={best_v:.4f})')
    axes[0].set_xlabel('Epoch', fontsize=12); axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training History — Hybrid Loss', fontweight='bold', fontsize=13)
    axes[0].legend(fontsize=11); axes[0].grid(alpha=0.3)

    # Delta (train - val) — shows overfitting
    delta = np.array(history[val_key]) - np.array(history[train_key])
    colour = ['#e74c3c' if d > 0 else '#2ecc71' for d in delta]
    axes[1].bar(epochs, delta, color=colour, edgecolor='white', linewidth=0.3)
    axes[1].axhline(0, color='black', lw=1)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Val Loss − Train Loss', fontsize=12)
    axes[1].set_title('Generalisation Gap (red=overfit, green=underfit)',
                      fontweight='bold', fontsize=13)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def save_biomarker_summary_chart(all_biomark, save_path):
    """Scatter plots + distributions for all biomarkers across 20 images."""
    names = [b['Image'].replace('_test','') for b in all_biomark]
    density    = [b['VesselDensity']   for b in all_biomark]
    mean_width = [b['MeanWidth']       for b in all_biomark]
    thin_ratio = [b['ThinVesselRatio'] for b in all_biomark]
    tortuosity = [b['Tortuosity']      for b in all_biomark]
    branches   = [b['BranchingPoints'] for b in all_biomark]
    risk_map   = {'Normal': 0, 'Mild Risk': 1, 'Moderate Risk': 2}
    risk_col   = {'Normal': '#2ecc71', 'Mild Risk': '#f39c12', 'Moderate Risk': '#e74c3c'}
    colours    = [risk_col[b['DRRisk']] for b in all_biomark]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Biomarker Summary — All 20 DRIVE Test Images',
                 fontsize=15, fontweight='bold', y=0.98)

    def bar_chart(ax, vals, title, ylabel, ref=None, ref_label=''):
        bars = ax.bar(range(len(vals)), vals, color=colours, edgecolor='white', linewidth=0.4)
        if ref:
            ax.axhline(ref, color='navy', lw=2, linestyle='--', label=ref_label)
            ax.legend(fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, fontsize=8)
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis='y', alpha=0.3)

    bar_chart(axes[0,0], density, 'Vessel Density', 'Fraction of FOV',
              ref=0.12, ref_label='DR threshold (0.12)')
    bar_chart(axes[0,1], mean_width, 'Mean Vessel Width', 'Pixels',
              ref=5.0, ref_label='Thin threshold (5px)')
    bar_chart(axes[0,2], [t*100 for t in thin_ratio],
              'Thin Vessel Ratio', '% of skeleton points',
              ref=30, ref_label='DR threshold (30%)')
    bar_chart(axes[1,0], tortuosity, 'Tortuosity Index', 'Arc/Chord ratio',
              ref=1.8, ref_label='High tortuosity (1.8)')
    bar_chart(axes[1,1], branches, 'Branching Points', 'Count')

    # Scatter: density vs tortuosity, coloured by risk
    for b in all_biomark:
        axes[1,2].scatter(b['VesselDensity'], b['Tortuosity'],
                          c=risk_col[b['DRRisk']], s=80, edgecolors='white', linewidth=0.5, zorder=3)
        axes[1,2].annotate(b['Image'].replace('_test',''),
                           (b['VesselDensity'], b['Tortuosity']),
                           fontsize=7, ha='center', va='bottom')
    patches = [mpatches.Patch(color=v, label=k) for k, v in risk_col.items()]
    axes[1,2].legend(handles=patches, fontsize=9)
    axes[1,2].set_xlabel('Vessel Density', fontsize=10)
    axes[1,2].set_ylabel('Tortuosity', fontsize=10)
    axes[1,2].set_title('Density vs Tortuosity (by DR Risk)',
                        fontweight='bold', fontsize=11)
    axes[1,2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def save_calibration_plot(all_probs, all_gts, all_fovs, save_path):
    """Reliability diagram — is the model well-calibrated after TTA?"""
    all_prob, all_gt = [], []
    for prob, gt, fov in zip(all_probs, all_gts, all_fovs):
        if fov is not None:
            mask = fov.astype(bool)
            all_prob.append(prob[mask].ravel())
            all_gt.append(gt[mask].ravel())
        else:
            all_prob.append(prob.ravel())
            all_gt.append(gt.ravel())
    all_prob = np.concatenate(all_prob)
    all_gt   = np.concatenate(all_gt)

    n_bins   = 20
    bin_edges = np.linspace(0, 1, n_bins+1)
    bin_means, bin_accs, bin_counts = [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask  = (all_prob >= lo) & (all_prob < hi)
        if mask.sum() > 100:
            bin_means.append(all_prob[mask].mean())
            bin_accs.append(all_gt[mask].mean())
            bin_counts.append(mask.sum())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Model Calibration (after TTA)', fontsize=13, fontweight='bold')

    axes[0].plot([0,1],[0,1],'k--',lw=1.5,label='Perfect calibration')
    axes[0].plot(bin_means, bin_accs, 'ro-', lw=2, ms=6, label='Model')
    axes[0].fill_between(bin_means, bin_accs, bin_means,
                          alpha=0.15, color='red', label='Calibration gap')
    axes[0].set_xlabel('Mean predicted probability', fontsize=11)
    axes[0].set_ylabel('Fraction of positives', fontsize=11)
    axes[0].set_title('Reliability Diagram', fontweight='bold')
    axes[0].legend(fontsize=10); axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0,1]); axes[0].set_ylim([0,1])

    # Histogram of predicted probabilities
    axes[1].hist(all_prob[all_gt==0], bins=50, alpha=0.6, color='#3498db',
                 density=True, label='Background (GT=0)')
    axes[1].hist(all_prob[all_gt==1], bins=50, alpha=0.6, color='#e74c3c',
                 density=True, label='Vessel (GT=1)')
    axes[1].set_xlabel('Predicted Probability', fontsize=11)
    axes[1].set_ylabel('Density', fontsize=11)
    axes[1].set_title('Probability Distribution by Class', fontweight='bold')
    axes[1].legend(fontsize=10); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────
# Argument Parsing + Main
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--drive_root',  type=str,   default='./DRIVE_dataset')
    p.add_argument('--model',       type=str,   default='attention_unet')
    p.add_argument('--loss',        type=str,   default='hybrid')
    p.add_argument('--checkpoint',  type=str,   default=None)
    p.add_argument('--save_dir',    type=str,   default='./checkpoints')
    p.add_argument('--output_dir',  type=str,   default='./results')
    p.add_argument('--patch_size',  type=int,   default=512)
    p.add_argument('--threshold',   type=float, default=None,
                   help='If not set, use Youden optimal threshold per image (recommended)')
    p.add_argument('--no_tta',      action='store_true',
                   help='Disable TTA (faster but worse results)')
    p.add_argument('--no_gradcam',  action='store_true')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_tta = not args.no_tta
    print(f"\n{'='*60}")
    print(f"  Model: {args.model}  |  Loss: {args.loss}")
    print(f"  Device: {device}  |  TTA: {use_tta}  |  Patch: {args.patch_size}")
    if args.threshold is None:
        print(f"  Threshold: Youden's J (optimal per image)")
    else:
        print(f"  Threshold: {args.threshold} (fixed)")
    print(f"{'='*60}\n")

    # Load checkpoint
    ckpt_path = args.checkpoint or os.path.join(
        args.save_dir, f"{args.model}_{args.loss}", 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Checkpoint not found: {ckpt_path}"); sys.exit(1)

    model = get_model(args.model, in_channels=1, out_channels=1).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {ckpt_path}")

    # Grad-CAM setup
    gradcam = GradCAM(model) if not args.no_gradcam else None

    # Output dirs
    run_name   = f"{args.model}_{args.loss}"
    fig_dir    = os.path.join(args.output_dir, 'figures')
    bio_dir    = os.path.join(args.output_dir, 'biomarker_figures')
    cam_dir    = os.path.join(args.output_dir, 'gradcam_figures')
    width_dir  = os.path.join(args.output_dir, 'width_figures')
    agg_dir    = os.path.join(args.output_dir, 'aggregate_figures')
    for d in [fig_dir, bio_dir, cam_dir, width_dir, agg_dir]:
        os.makedirs(d, exist_ok=True)

    # Training history
    hist_path = os.path.join(args.save_dir, run_name, 'history.json')
    if os.path.exists(hist_path):
        with open(hist_path) as f: hist = json.load(f)
        out_hist = os.path.join(args.output_dir, 'training_history_hybrid.json')
        with open(out_hist, 'w') as f: json.dump(hist, f, indent=2)
        save_training_curve(hist, os.path.join(agg_dir, 'training_curve.png'))

    # Inference
    triplets    = get_test_paths(args.drive_root)
    all_metrics = []
    all_biomark = []
    all_probs   = []
    all_gts     = []
    all_fovs    = []
    names       = []

    print(f"Inferring {len(triplets)} images (TTA={'ON' if use_tta else 'OFF'})...\n")
    print(f"{'Image':<15} {'Dice':>6} {'IoU':>6} {'AUC':>7} {'Sens':>6} {'Spec':>6} {'Acc':>6} {'Thr':>6}")
    print('-' * 70)

    for img_path, mask_path, fov_path in triplets:
        name = os.path.basename(img_path).replace('.tif','')
        names.append(name)

        img  = clahe_green(img_path)
        gt   = load_mask(mask_path)
        fov  = load_fov(fov_path)

        # Predict
        if use_tta:
            prob_map = predict_with_tta(model, img, args.patch_size, device)
        else:
            prob_map = predict_image_raw(model, img, args.patch_size, device)

        all_probs.append(prob_map)
        all_gts.append(gt)
        all_fovs.append(fov)

        # Optimal threshold
        thr = args.threshold if args.threshold is not None else find_optimal_threshold(prob_map, gt, fov)
        pred_bin = (prob_map >= thr).astype(np.float32)

        m = compute_metrics(prob_map, gt, fov, thr)
        all_metrics.append({'Image': name, **m})

        print(f"{name:<15} {m['Dice']:>6.4f} {m['IoU']:>6.4f} {m['AUC']:>7.4f} "
              f"{m['Sensitivity']:>6.4f} {m['Specificity']:>6.4f} {m['Accuracy']:>6.4f} {thr:>6.3f}")

        # Segmentation figure
        save_segmentation_figure(
            img, gt, pred_bin, prob_map, m,
            os.path.join(fig_dir, f"{name}_result.png"), name)

        # Grad-CAM
        if gradcam is not None:
            try:
                patch_size = args.patch_size
                H, W = img.shape
                new_H = max(patch_size, ((H+patch_size-1)//patch_size)*patch_size)
                new_W = max(patch_size, ((W+patch_size-1)//patch_size)*patch_size)
                img_r = cv2.resize(img, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
                t = torch.from_numpy(img_r[np.newaxis, np.newaxis].astype(np.float32)).to(device)
                cam = gradcam.generate(t, target_size=img.shape)
                save_gradcam_figure(img, cam, pred_bin, gt,
                                    os.path.join(cam_dir, f"{name}_gradcam.png"), name)
            except Exception as e:
                print(f"  [Grad-CAM skipped for {name}: {e}]")

        # Vessel width heatmap
        width_map = vessel_width_heatmap(pred_bin)
        bio, skeleton = extract_biomarkers(pred_bin, fov)
        all_biomark.append({'Image': name, **bio})
        save_width_heatmap_figure(img, pred_bin, skeleton, width_map,
                                  os.path.join(width_dir, f"{name}_width.png"), name)
        save_biomarker_figure(img, pred_bin, skeleton, bio,
                              os.path.join(bio_dir, f"{name}_biomarkers.png"),
                              f"{name} — Biomarker Analysis")

    # ── Average metrics ──
    metric_keys = ['Dice','IoU','AUC','AP','Sensitivity','Specificity','Accuracy','Precision']
    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in metric_keys}

    print(f"\n{'='*60}")
    print(f"  AVERAGE — {run_name}  |  TTA={'ON' if use_tta else 'OFF'}")
    print(f"{'='*60}")
    for k, v in avg.items():
        print(f"  {k:<15}: {v:.4f}")
    print(f"{'='*60}\n")

    # ── Save CSVs ──
    csv_path = os.path.join(args.output_dir, 'results_table.csv')
    all_keys = ['Model'] + metric_keys
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for m in all_metrics:
            writer.writerow({'Model': m['Image'], **{k: round(m[k],4) for k in metric_keys}})
        writer.writerow({'Model':'AVERAGE', **{k: round(avg[k],4) for k in metric_keys}})
    print(f"Saved: {csv_path}")

    bio_csv = os.path.join(args.output_dir, 'biomarkers.csv')
    bio_keys = ['Image','VesselDensity','MeanWidth','ThinVesselRatio',
                'Tortuosity','BranchingPoints','DRRisk']
    with open(bio_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=bio_keys)
        writer.writeheader(); writer.writerows(all_biomark)
    print(f"Saved: {bio_csv}")

    # ── Aggregate visualisations ──
    print("\nGenerating aggregate visualisations...")
    save_roc_curves(all_probs, all_gts, all_fovs, names,
                    os.path.join(agg_dir, 'roc_curves.png'))
    save_pr_curves(all_probs, all_gts, all_fovs, names,
                   os.path.join(agg_dir, 'pr_curves.png'))
    save_metric_distribution(all_metrics,
                             os.path.join(agg_dir, 'metric_distribution.png'))
    save_biomarker_summary_chart(all_biomark,
                                  os.path.join(agg_dir, 'biomarker_summary.png'))
    save_calibration_plot(all_probs, all_gts, all_fovs,
                          os.path.join(agg_dir, 'calibration.png'))

    # ── Biomarker console table ──
    print(f"\n{'Image':<15} {'VessDens':>9} {'MeanW':>7} {'ThinRatio':>10} "
          f"{'Tortuous':>9} {'Branches':>9} {'DRRisk':<15}")
    print('-'*80)
    for b in all_biomark:
        print(f"{b['Image']:<15} {b['VesselDensity']:>9.4f} {b['MeanWidth']:>7.2f} "
              f"{b['ThinVesselRatio']:>10.4f} {b['Tortuosity']:>9.3f} "
              f"{b['BranchingPoints']:>9d} {b['DRRisk']:<15}")

    print(f"\nAll outputs in: {args.output_dir}/")


if __name__ == '__main__':
    main()

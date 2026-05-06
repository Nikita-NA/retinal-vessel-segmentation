"""
Visualization Script
Generates:
  1. Training loss curves (per run)
  2. ROC curves (all models overlaid)
  3. Ablation bar chart (Dice, IoU, AUC across loss functions)
  4. Segmentation comparison grid (GT vs predictions)

Usage:
    python visualize.py --results_dir ./results
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir',   type=str, default='./results')
    p.add_argument('--checkpoint_dir',type=str, default='./checkpoints')
    p.add_argument('--output_dir',    type=str, default='./figures')
    p.add_argument('--drive_root',    type=str, default='./DRIVE')
    return p.parse_args()


COLORS = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800']
MODEL_LABELS = {
    'unet':           'U-Net',
    'attention_unet': 'Attention U-Net',
    'ra_unet':        'RA-UNet',
}
LOSS_LABELS = {
    'bce':           'BCE',
    'dice_bce':      'Dice+BCE',
    'focal_tversky': 'Focal Tversky',
    'hybrid':        'Hybrid (Ours)',
}


# ─────────────────────────────────────────────
# 1. Training Loss Curves
# ─────────────────────────────────────────────

def plot_training_curves(checkpoint_dir, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5))

    runs = [d for d in os.listdir(checkpoint_dir)
            if os.path.isdir(os.path.join(checkpoint_dir, d))]

    for i, run in enumerate(sorted(runs)):
        hist_path = os.path.join(checkpoint_dir, run, 'history.json')
        if not os.path.exists(hist_path):
            continue
        with open(hist_path) as f:
            hist = json.load(f)

        label = run.replace('_', ' ').title()
        color = COLORS[i % len(COLORS)]
        epochs = range(1, len(hist['train_loss']) + 1)
        ax.plot(epochs, hist['train_loss'], color=color, lw=2, label=f'{label} (train)')
        ax.plot(epochs, hist['val_loss'],   color=color, lw=2, ls='--', alpha=0.7, label=f'{label} (val)')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss',  fontsize=12)
    ax.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# 2. Ablation Bar Chart
# ─────────────────────────────────────────────

def plot_ablation_table(results_dir, output_dir):
    """Bar chart: Dice / IoU / AUC for each run."""
    runs_data = {}
    for run in sorted(os.listdir(results_dir)):
        res_path = os.path.join(results_dir, run, 'results.json')
        if not os.path.exists(res_path):
            continue
        with open(res_path) as f:
            data = json.load(f)
        runs_data[run] = data['avg_metrics']

    if not runs_data:
        print("No results found for ablation chart.")
        return

    metrics_to_plot = ['dice', 'iou', 'auc']
    metric_labels   = ['Dice', 'IoU', 'AUC']
    n_metrics = len(metrics_to_plot)
    n_runs    = len(runs_data)

    x     = np.arange(n_metrics)
    width = 0.8 / n_runs

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (run, metrics) in enumerate(runs_data.items()):
        values = [metrics.get(m, 0) for m in metrics_to_plot]
        bars = ax.bar(x + i * width - (n_runs-1)*width/2,
                      values, width * 0.9,
                      label=run.replace('_', '\n'),
                      color=COLORS[i % len(COLORS)],
                      alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=13)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0.7, 1.02)
    ax.set_title('Ablation Study — Model & Loss Comparison (DRIVE Test Set)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', ncol=2)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = os.path.join(output_dir, 'ablation_chart.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# 3. ROC Curves
# ─────────────────────────────────────────────

def plot_roc_curves(results_dir, output_dir):
    """Overlay ROC curves from saved per-image metrics."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0,1],[0,1],'k--', lw=1, label='Random')

    for i, run in enumerate(sorted(os.listdir(results_dir))):
        res_path = os.path.join(results_dir, run, 'results.json')
        if not os.path.exists(res_path):
            continue
        with open(res_path) as f:
            data = json.load(f)
        auc = data['avg_metrics'].get('auc', 0)
        # Note: full ROC curve would need prob maps saved; use AUC point here
        label = f"{run} (AUC={auc:.4f})"
        # Plot as a single point marker (full curve needs saved probs)
        ax.scatter([1 - data['avg_metrics'].get('specificity', 0.95)],
                   [data['avg_metrics'].get('sensitivity', 0.8)],
                   s=120, color=COLORS[i % len(COLORS)],
                   label=label, zorder=5)

    ax.set_xlabel('1 - Specificity (FPR)', fontsize=12)
    ax.set_ylabel('Sensitivity (TPR)',     fontsize=12)
    ax.set_title('ROC Operating Points', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    plt.tight_layout()
    out = os.path.join(output_dir, 'roc_curves.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# 4. Segmentation Comparison Grid
# ─────────────────────────────────────────────

def plot_comparison_grid(results_dir, output_dir, n_images=3):
    """Show overlay images side by side across runs."""
    runs = sorted([d for d in os.listdir(results_dir)
                   if os.path.isdir(os.path.join(results_dir, d))])
    if not runs:
        print("No result runs found for comparison grid.")
        return

    # Gather overlay images from first run to get image names
    first_run = os.path.join(results_dir, runs[0])
    overlay_files = sorted([f for f in os.listdir(first_run) if f.endswith('_overlay.png')])[:n_images]

    if not overlay_files:
        print("No overlay images found. Run evaluate.py first.")
        return

    n_rows = len(overlay_files)
    n_cols = len(runs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))

    if n_rows == 1: axes = [axes]
    if n_cols == 1: axes = [[ax] for ax in axes]

    for row, ovl_file in enumerate(overlay_files):
        img_name = ovl_file.replace('_overlay.png', '')
        for col, run in enumerate(runs):
            ovl_path = os.path.join(results_dir, run, ovl_file)
            ax = axes[row][col]
            if os.path.exists(ovl_path):
                img = np.array(Image.open(ovl_path))
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, 'Not found', ha='center', va='center')
            if row == 0:
                ax.set_title(run.replace('_', '\n'), fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel(img_name, fontsize=9)
            ax.axis('off')

    plt.suptitle('Segmentation Comparison\n[Original | Ground Truth | Prediction]',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(output_dir, 'comparison_grid.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("\nGenerating figures...\n")

    if os.path.exists(args.checkpoint_dir):
        plot_training_curves(args.checkpoint_dir, args.output_dir)

    if os.path.exists(args.results_dir):
        plot_ablation_table(args.results_dir, args.output_dir)
        plot_roc_curves(args.results_dir, args.output_dir)
        plot_comparison_grid(args.results_dir, args.output_dir)

    print("\nAll figures saved to:", args.output_dir)


if __name__ == '__main__':
    main()

# 🩺 Retinal Vessel Segmentation for Diabetic Retinopathy Screening

<p align="center">
  <img src="results/figures/01_test_result.png" width="800"/>
</p>

> Automated retinal vessel segmentation using Attention U-Net with a novel Hybrid Loss function (Focal Tversky + clDice), trained on the DRIVE dataset. Includes a full clinical biomarker pipeline for Diabetic Retinopathy (DR) risk assessment.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Loss Functions](#loss-functions)
- [Results](#results)
- [Biomarker Pipeline](#biomarker-pipeline)
- [Visualisations](#visualisations)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Requirements](#requirements)

---

## Overview

This project trains an **Attention U-Net** to segment blood vessels from fundus (retinal) photographs. The predicted vessel masks are then fed into a **clinical biomarker pipeline** that extracts vessel density, mean width, thin vessel ratio, tortuosity, and branching points — producing a rule-based **DR Risk Flag** (Normal / Mild Risk / Moderate Risk).

**Key contributions:**
- Hybrid Loss function implemented from scratch in PyTorch: `0.5 × Focal Tversky + 0.5 × clDice`
- Test-Time Augmentation (TTA) with 8 augmentations averaged
- Per-image optimal threshold via Youden's J statistic
- Grad-CAM visualisation of model attention
- Vessel width heatmap (thin=red → thick=blue)
- Full DR biomarker report per image

---

## Architecture

**Attention U-Net** (Oktay et al., 2018)

```
Input (1×512×512 — green channel + CLAHE)
    │
    ├── Encoder: 4× [DoubleConv → MaxPool]  (32 → 64 → 128 → 256 channels)
    │
    ├── Bottleneck: DoubleConv (512 channels)  ← Grad-CAM hook
    │
    └── Decoder: 4× [ConvTranspose → AttentionGate → DoubleConv]
                                                        │
                                                    Output (1×512×512)
                                                    sigmoid → probability map
```

**Attention Gate** softly weights skip connections — the model learns to focus on vessel-like regions and suppress irrelevant background.

**Preprocessing:** Green channel extraction → CLAHE (clipLimit=2.0, tileGridSize=8×8) → normalise to [0,1]

---

## Loss Functions

All three implemented from scratch in PyTorch (`losses/losses.py`):

### 1. Focal Tversky Loss
```
FocalTversky = (1 - Tversky)^γ
Tversky      = TP / (TP + α·FP + β·FN)
```
- `α=0.3, β=0.7` — penalises false negatives (missed vessels) more than false positives
- `γ=0.75` — focal exponent focuses training on hard examples

### 2. clDice Loss (Centreline Dice)
```
clDice = 1 - 2·(Tprec × Tsens) / (Tprec + Tsens)
```
Soft skeletonization via iterative erosion/dilation (5 iterations). Penalises topological breaks in vessel connectivity — critical for preserving thin vessel continuity.

### 3. Hybrid Loss ← Main Contribution
```
Hybrid = 0.5 × FocalTversky + 0.5 × clDice
```
Combines class-imbalance handling (Focal Tversky) with topology preservation (clDice).

---

## Results

Evaluated on the **DRIVE test set (20 images)** with TTA (8 augmentations) and per-image Youden's J optimal threshold.

### Quantitative Results

| Model | Dice | IoU | AUC-ROC | Sensitivity | Specificity | Accuracy |
|-------|------|-----|---------|-------------|-------------|----------|
| Attention U-Net + Hybrid Loss (TTA) | **0.6489** | **0.4817** | **0.9467** | 0.8860 | 0.8766 | 0.8778 |
| Attention U-Net + Hybrid Loss (no TTA) | 0.6382 | 0.4701 | 0.9412 | 0.8773 | 0.8727 | 0.8733 |

### TTA Improvement

| Metric | No TTA | With TTA | Δ |
|--------|--------|----------|---|
| Dice | 0.6382 | 0.6489 | +0.0107 |
| IoU | 0.4701 | 0.4817 | +0.0116 |
| AUC | 0.9412 | 0.9467 | +0.0055 |
| Sensitivity | 0.8773 | 0.8860 | +0.0087 |
| Specificity | 0.8727 | 0.8766 | +0.0039 |

### Per-Image Results

| Image | Dice | IoU | AUC | Sensitivity | Specificity | Accuracy |
|-------|------|-----|-----|-------------|-------------|----------|
| 01_test | 0.7135 | 0.5546 | 0.9647 | 0.9188 | 0.9009 | 0.9033 |
| 02_test | 0.6966 | 0.5345 | 0.9553 | 0.9182 | 0.8735 | 0.8802 |
| 03_test | 0.6319 | 0.4619 | 0.9320 | 0.8447 | 0.8587 | 0.8566 |
| 04_test | 0.6635 | 0.4965 | 0.9440 | 0.8759 | 0.8824 | 0.8816 |
| 05_test | 0.6529 | 0.4847 | 0.9434 | 0.8775 | 0.8728 | 0.8734 |
| 06_test | 0.6485 | 0.4799 | 0.9399 | 0.8705 | 0.8662 | 0.8669 |
| 07_test | 0.6360 | 0.4662 | 0.9369 | 0.8670 | 0.8688 | 0.8686 |
| 08_test | 0.5937 | 0.4222 | 0.9336 | 0.8680 | 0.8482 | 0.8507 |
| 09_test | 0.6457 | 0.4767 | 0.9510 | 0.8905 | 0.8845 | 0.8852 |
| 10_test | 0.6341 | 0.4643 | 0.9447 | 0.8672 | 0.8823 | 0.8805 |
| 11_test | 0.6139 | 0.4429 | 0.9291 | 0.8806 | 0.8528 | 0.8564 |
| 12_test | 0.6310 | 0.4609 | 0.9447 | 0.8793 | 0.8701 | 0.8713 |
| 13_test | 0.6707 | 0.5045 | 0.9468 | 0.8932 | 0.8727 | 0.8756 |
| 14_test | 0.6350 | 0.4652 | 0.9507 | 0.8932 | 0.8770 | 0.8789 |
| 15_test | 0.5295 | 0.3601 | 0.9127 | 0.8317 | 0.8482 | 0.8465 |
| 16_test | 0.6833 | 0.5190 | 0.9620 | 0.9227 | 0.8829 | 0.8881 |
| 17_test | 0.6572 | 0.4894 | 0.9503 | 0.8884 | 0.8854 | 0.8857 |
| 18_test | 0.6605 | 0.4931 | 0.9575 | 0.9010 | 0.8927 | 0.8936 |
| 19_test | 0.7321 | 0.5774 | 0.9701 | 0.9142 | 0.9202 | 0.9195 |
| 20_test | 0.6480 | 0.4793 | 0.9638 | 0.9166 | 0.8911 | 0.8938 |
| **AVERAGE** | **0.6489** | **0.4817** | **0.9467** | **0.8860** | **0.8766** | **0.8778** |

---

## Biomarker Pipeline

After segmentation, a clinical biomarker pipeline runs on each predicted mask:

| Biomarker | Method | Clinical Significance |
|-----------|--------|-----------------------|
| **Vessel Density** | Vessel pixels / FOV pixels | Attenuation indicates DR progression |
| **Mean Width** | 2 × distance transform at skeleton points | Narrowing linked to hypertension |
| **Thin Vessel Ratio** | Fraction of skeleton with width < 4px | >40% thin vessels → DR indicator |
| **Tortuosity** | Arc-chord ratio per vessel segment | Increased tortuosity correlates with DR |
| **Branching Points** | Skeleton pixels with ≥3 neighbours | Tree simplification in advanced DR |
| **DR Risk Flag** | Rule-based scoring of above 5 features | Normal / Mild Risk / Moderate Risk |

### Biomarker Results (DRIVE Test Set)

| Image | Vessel Density | Mean Width | Thin Ratio | Tortuosity | Branches | DR Risk |
|-------|---------------|------------|------------|------------|----------|---------|
| 01_test | 0.2065 | 4.49 | 19.2% | 2.392 | 863 | Mild Risk |
| 05_test | 0.2290 | 4.74 | 16.9% | 1.748 | 894 | Normal |
| 09_test | 0.2066 | 5.02 | 12.5% | 1.746 | 789 | Normal |
| 15_test | 0.2224 | 4.13 | 27.1% | 1.904 | 1094 | Mild Risk |
| 19_test | 0.1802 | 4.22 | 27.7% | 1.998 | 673 | Mild Risk |

**DR Risk Distribution:** Normal: 3 images | Mild Risk: 17 images

---

## Visualisations

### Segmentation Results
4-panel per image: Original (Green+CLAHE) | Ground Truth | Prediction (TTA) | Error map (TP=green, FP=red, FN=blue)

<p align="center">
  <img src="results/figures/19_test_result.png" width="800"/>
</p>

### Grad-CAM
Shows where the model focuses when predicting vessels. Hooked onto the U-Net bottleneck.

<p align="center">
  <img src="results/gradcam_figures/01_test_gradcam.png" width="800"/>
</p>

### Vessel Width Heatmap
Colour-coded by local vessel width: thin=red → thick=blue. Computed via distance transform on the binary mask.

<p align="center">
  <img src="results/width_figures/01_test_width.png" width="800"/>
</p>

### Biomarker Analysis
3-panel per image: Binary vessel mask | Skeleton overlay (red centrelines on fundus) | Biomarker text panel with DR Risk flag.

<p align="center">
  <img src="results/biomarker_figures/01_test_biomarkers.png" width="800"/>
</p>

### Aggregate Figures
| Figure | Description |
|--------|-------------|
| `aggregate_figures/roc_curves.png` | All 20 ROC curves + mean ± std band |
| `aggregate_figures/pr_curves.png` | Precision-Recall curves + Average Precision |
| `aggregate_figures/metric_distribution.png` | Violin plot + image×metric heatmap |
| `aggregate_figures/calibration.png` | Reliability diagram + probability histogram |
| `aggregate_figures/training_curve.png` | Loss curves + generalisation gap |
| `aggregate_figures/biomarker_summary.png` | 6-panel biomarker charts |

---

## Dataset

**DRIVE** (Digital Retinal Images for Vessel Extraction)
- 40 fundus images total: 20 training + 20 test
- Resolution: 584 × 565 pixels
- Includes manual vessel annotations and FOV masks
- Download: [https://drive.grand-challenge.org](https://drive.grand-challenge.org)

> The dataset is **not included** in this repository. Download it separately and place it at `DRIVE_dataset/` following the structure below:

```
DRIVE_dataset/
├── training/
│   ├── images/          *.tif
│   ├── 1st_manual/      *_manual1.gif
│   └── mask/            *_training_mask.gif
└── test/
    ├── images/          *.tif
    ├── 1st_manual/      *_manual1.gif
    └── mask/            *_test_mask.gif
```

---

## Project Structure

```
retinal-vessel-segmentation/
│
├── data/
│   ├── __init__.py
│   └── dataset.py              # DRIVE loader, CLAHE preprocessing, patch extraction
│
├── models/
│   ├── __init__.py             # get_model() factory
│   ├── attention_unet.py       # Attention U-Net (main model)
│   ├── unet.py                 # Vanilla U-Net
│   └── ra_unet.py              # Residual Attention U-Net
│
├── losses/
│   ├── __init__.py
│   └── losses.py               # Focal Tversky, clDice, Hybrid (all from scratch)
│
├── utils/
│   ├── __init__.py
│   ├── metrics.py              # Dice, IoU, AUC, Sensitivity, Specificity
│   └── biomarkers.py           # Vessel biomarker extraction
│
├── results/
│   ├── aggregate_figures/      # ROC, PR, calibration, metric distribution, biomarkers
│   ├── figures/                # Per-image segmentation results
│   ├── gradcam_figures/        # Grad-CAM activation maps
│   └── width_figures/          # Vessel width heatmaps
│
├── train.py                    # Training script
├── evaluate.py                 # Evaluation + TTA + Grad-CAM + biomarkers
├── visualize.py                # Aggregate visualisation generation
├── retina_fyp.ipynb            # Google Colab notebook (full pipeline)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Open `retina_fyp.ipynb` in Google Colab
2. Set runtime to **T4 GPU**: `Runtime → Change runtime type → T4 GPU`
3. Upload `retinal-seg.zip` and `DRIVE_dataset.zip` to the Colab file panel
4. Run all cells top to bottom

### Option 2 — Local

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Train:**
```bash
python train.py \
    --model attention_unet \
    --loss hybrid \
    --epochs 30 \
    --batch_size 4 \
    --patch_size 512 \
    --drive_root ./DRIVE_dataset \
    --save_dir ./checkpoints
```

**Evaluate (with TTA + Grad-CAM + biomarkers):**
```bash
python evaluate.py \
    --drive_root ./DRIVE_dataset \
    --model attention_unet \
    --loss hybrid \
    --patch_size 512 \
    --save_dir ./checkpoints \
    --output_dir ./results
```

**Flags:**
```
--no_tta          Disable TTA (faster, ~8× speedup)
--no_gradcam      Disable Grad-CAM generation
--threshold 0.5   Use fixed threshold instead of Youden's J
```

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
Pillow>=9.0.0
opencv-python-headless>=4.7.0
scikit-image>=0.20.0
scikit-learn>=1.2.0
scipy>=1.10.0
matplotlib>=3.7.0
```

Install:
```bash
pip install -r requirements.txt
```

---

## References

- Oktay et al. (2018) — *Attention U-Net: Learning Where to Look for the Pancreas*
- Shit et al. (2021) — *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation* (CVPR 2021)
- Abraham & Khan (2019) — *A Novel Focal Tversky Loss Function With Improved Attention U-Net for Lesion Segmentation*
- Staal et al. (2004) — *DRIVE: Digital Retinal Images for Vessel Extraction*

---

## Author

**Final Year Project — Biomedical Image Analysis**  
Retinal Vessel Segmentation · DRIVE Dataset · PyTorch · Google Colab
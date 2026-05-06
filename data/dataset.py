"""
DRIVE Dataset Loader + Preprocessing
- Green channel extraction
- CLAHE enhancement (same as reference repo)
- Patchify-based patch extraction for training (patch_size=512)
- Full image inference support
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import random
import cv2


# ─────────────────────────────────────────────
# Preprocessing helpers
# ─────────────────────────────────────────────

def apply_clahe(img_green):
    """Apply CLAHE to green channel (numpy uint8 HxW)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_green)


def preprocess_image(img_path):
    """
    Load fundus image → extract green channel → CLAHE → normalize to [0,1].
    Returns: numpy float32 array of shape (H, W)
    """
    img      = np.array(Image.open(img_path).convert("RGB"))
    green    = img[:, :, 1].astype(np.uint8)
    enhanced = apply_clahe(green)
    return enhanced.astype(np.float32) / 255.0


def preprocess_mask(mask_path):
    """Load binary mask → {0,1} float32."""
    mask = np.array(Image.open(mask_path).convert("L"))
    return (mask > 127).astype(np.float32)


def preprocess_fov(fov_path):
    """Load FOV mask → binary float32."""
    fov = np.array(Image.open(fov_path).convert("L"))
    return (fov > 127).astype(np.float32)


# ─────────────────────────────────────────────
# Patchify patch extraction (patch_size=512)
# ─────────────────────────────────────────────

def extract_patches_grid(image, mask, patch_size=512):
    """
    Extract non-overlapping grid patches.
    Pads image to nearest multiple of patch_size, then takes all patches.
    Returns: patches (N, 1, P, P), labels (N, 1, P, P)
    """
    H, W = image.shape
    new_H = max(patch_size, ((H + patch_size - 1) // patch_size) * patch_size)
    new_W = max(patch_size, ((W + patch_size - 1) // patch_size) * patch_size)

    img_r  = cv2.resize(image, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask,  (new_W, new_H), interpolation=cv2.INTER_NEAREST)
    # Re-binarise after resize
    mask_r = (mask_r > 0.5).astype(np.float32)

    n_rows = new_H // patch_size
    n_cols = new_W // patch_size

    patches, labels = [], []
    for i in range(n_rows):
        for j in range(n_cols):
            p = img_r[i*patch_size:(i+1)*patch_size,
                      j*patch_size:(j+1)*patch_size]
            m = mask_r[i*patch_size:(i+1)*patch_size,
                       j*patch_size:(j+1)*patch_size]
            patches.append(p[np.newaxis])   # (1, P, P)
            labels.append(m[np.newaxis])

    patches = np.stack(patches).astype(np.float32)
    labels  = np.stack(labels).astype(np.float32)
    return patches, labels


# ─────────────────────────────────────────────
# DRIVE directory structure helper
# ─────────────────────────────────────────────

def get_drive_paths(drive_root, split='training'):
    """
    Returns list of (image_path, mask_path, fov_path) for DRIVE dataset.

    Expected DRIVE structure:
        DRIVE_dataset/
          training/
            images/        *.tif
            1st_manual/    *_manual1.gif
            mask/          *_training_mask.gif
          test/
            images/        *.tif
            1st_manual/    *_manual1.gif
            mask/          *_test_mask.gif
    """
    img_dir  = os.path.join(drive_root, split, 'images')
    mask_dir = os.path.join(drive_root, split, '1st_manual')
    fov_dir  = os.path.join(drive_root, split, 'mask')

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.tif')])
    triplets  = []
    for img_f in img_files:
        base       = img_f.split('_')[0]
        mask_f     = f"{base}_manual1.gif"
        fov_suffix = 'training_mask' if split == 'training' else 'test_mask'
        fov_f      = f"{base}_{fov_suffix}.gif"
        triplets.append((
            os.path.join(img_dir,  img_f),
            os.path.join(mask_dir, mask_f),
            os.path.join(fov_dir,  fov_f),
        ))
    return triplets


# ─────────────────────────────────────────────
# Patch Dataset (for training)
# ─────────────────────────────────────────────

class DRIVEPatchDataset(Dataset):
    """
    Loads ALL DRIVE training images, extracts grid patches (patch_size=512).
    Uses patchify: image → resize to multiple of 512 → take all patches.
    """

    def __init__(self, drive_root, split='training',
                 patch_size=512, patches_per_image=None,
                 augment=True):
        super().__init__()
        self.augment    = augment
        self.patch_size = patch_size

        triplets    = get_drive_paths(drive_root, split)
        all_patches, all_labels = [], []

        for img_path, mask_path, fov_path in triplets:
            img  = preprocess_image(img_path)
            mask = preprocess_mask(mask_path)
            p, l = extract_patches_grid(img, mask, patch_size=patch_size)
            all_patches.append(p)
            all_labels.append(l)

        self.patches = np.concatenate(all_patches, axis=0)  # (N,1,P,P)
        self.labels  = np.concatenate(all_labels,  axis=0)

        print(f"[DRIVEPatchDataset] {split}: {len(self.patches)} patches "
              f"(patch_size={patch_size})")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx])
        label = torch.from_numpy(self.labels[idx])
        if self.augment:
            patch, label = self._augment(patch, label)
        return patch, label

    def _augment(self, patch, label):
        if random.random() > 0.5:
            patch = TF.hflip(patch); label = TF.hflip(label)
        if random.random() > 0.5:
            patch = TF.vflip(patch); label = TF.vflip(label)
        k = random.randint(0, 3)
        patch = torch.rot90(patch, k, dims=[1, 2])
        label = torch.rot90(label, k, dims=[1, 2])
        return patch, label


# ─────────────────────────────────────────────
# Full-image Dataset (for inference)
# ─────────────────────────────────────────────

class DRIVEFullImageDataset(Dataset):
    """Full preprocessed images for inference."""

    def __init__(self, drive_root, split='test'):
        super().__init__()
        self.triplets = get_drive_paths(drive_root, split)

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        img_path, mask_path, fov_path = self.triplets[idx]
        img  = preprocess_image(img_path)
        mask = preprocess_mask(mask_path)
        fov  = preprocess_fov(fov_path)
        img_t  = torch.from_numpy(img).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        fov_t  = torch.from_numpy(fov)
        return img_t, mask_t, fov_t, img_path


def get_train_loader(drive_root, patch_size=512, patches_per_image=None,
                     batch_size=4, num_workers=2):
    ds = DRIVEPatchDataset(drive_root, split='training',
                           patch_size=patch_size, augment=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True)


def get_test_loader(drive_root):
    ds = DRIVEFullImageDataset(drive_root, split='test')
    return DataLoader(ds, batch_size=1, shuffle=False)

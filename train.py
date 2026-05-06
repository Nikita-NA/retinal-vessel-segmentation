"""
Training Script — Retinal Vessel Segmentation
Attention U-Net + Hybrid Loss (Focal Tversky + clDice)

Usage:
    python train.py \
        --model attention_unet \
        --loss hybrid \
        --epochs 30 \
        --batch_size 4 \
        --patch_size 512 \
        --drive_root /content/DRIVE_dataset \
        --save_dir /content/drive/MyDrive/retinal_checkpoints
"""

import os, sys, argparse, json, time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import get_train_loader
from models import get_model
from losses.losses import get_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--drive_root',        type=str,   default='./DRIVE_dataset')
    p.add_argument('--model',             type=str,   default='attention_unet')
    p.add_argument('--loss',              type=str,   default='hybrid')
    p.add_argument('--epochs',            type=int,   default=30)
    p.add_argument('--batch_size',        type=int,   default=4)
    p.add_argument('--lr',                type=float, default=1e-3)
    p.add_argument('--patch_size',        type=int,   default=512,
                   help='Patch size for patchify training (512 as in reference)')
    p.add_argument('--patches_per_image', type=int,   default=9,
                   help='Patches per training image (9 for 512px on 584x565 images)')
    p.add_argument('--val_split',         type=float, default=0.1)
    p.add_argument('--save_dir',          type=str,   default='./checkpoints')
    p.add_argument('--results_dir',       type=str,   default='./results')
    p.add_argument('--num_workers',       type=int,   default=2)
    p.add_argument('--seed',              type=int,   default=42)
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss  = criterion(preds, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss  = criterion(preds, masks)
            total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*55}")
    print(f"  Retinal Vessel Segmentation — Training")
    print(f"{'='*55}")
    print(f"  Model      : {args.model}")
    print(f"  Loss       : {args.loss}")
    print(f"  Device     : {device}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Patch size : {args.patch_size}")
    print(f"  LR         : {args.lr}")
    print(f"{'='*55}\n")

    # ── Data ──
    print("Loading DRIVE training patches...")
    full_loader = get_train_loader(
        args.drive_root,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    dataset = full_loader.dataset
    n_total = len(dataset)
    n_val   = max(1, int(n_total * args.val_split))
    n_train = n_total - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"Train patches: {n_train} | Val patches: {n_val}\n")

    # ── Model / Loss / Optimizer ──
    model     = get_model(args.model).to(device)
    criterion = get_loss(args.loss)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # ── Save dirs ──
    run_name = f"{args.model}_{args.loss}"
    save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Named checkpoint path (as requested)
    named_ckpt = os.path.join(save_dir, 'attention_unet_hybrid_30epochs.pth')

    # ── Training loop ──
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(1, args.epochs + 1):
        t0         = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss   = validate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{args.epochs}]  "
              f"Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  |  "
              f"{elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'args': vars(args),
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"  ✓ Best checkpoint saved (val_loss={val_loss:.4f})")

    # Save final named checkpoint
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': best_val_loss,
        'args': vars(args),
    }, named_ckpt)

    # Save history JSON (results_dir with the requested filename)
    hist_run_path = os.path.join(save_dir, 'history.json')
    hist_res_path = os.path.join(args.results_dir, 'training_history_hybrid.json')
    for p in [hist_run_path, hist_res_path]:
        with open(p, 'w') as f:
            json.dump(history, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Best model    : {save_dir}/best_model.pth")
    print(f"  Named model   : {named_ckpt}")
    print(f"  History JSON  : {hist_res_path}")
    print(f"{'='*55}\n")


if __name__ == '__main__':
    main()

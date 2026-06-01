"""
Step 8: xView Fine-tuning
==========================
Fine-tunes the existing checkpoint on xView training images only.
Freezes the ResNet backbone and only trains the RPN + detection heads —
faster per step and prevents overwriting RarePlanes knowledge in the backbone.

After this runs, evaluate with:
    python3 08_xview_eval.py --checkpoint checkpoints/detector_xview_finetuned.pth

Run:
    python3 09_finetune_xview.py
"""

import importlib.util
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ── Config ─────────────────────────────────────────────────────────────────────

SEED         = 42
EPOCHS       = 1
BATCH_SIZE   = 2
LR           = 1e-3       # lower than original — fine-tuning an existing checkpoint
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
VAL_FRACTION = 0.2

BASE_CKPT  = Path("/Users/rohansingh/voyager_home/checkpoints/detector_epoch02.pth")
OUT_CKPT   = Path("/Users/rohansingh/voyager_home/checkpoints/detector_xview_finetuned.pth")
CHIPS_DIR  = Path("/Users/rohansingh/voyager_home/aircraft_annotations")

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)


# ── Load pipeline modules ───────────────────────────────────────────────────────

def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Build xView train-only DataLoader ──────────────────────────────────────────

def build_xview_train_loader(dataset_mod, batch_size=BATCH_SIZE, seed=SEED):
    xv_records = dataset_mod.load_manifest(CHIPS_DIR / "xview_manifest.json")
    xv_groups  = dataset_mod.group_by_image(xv_records)

    # Reproduce the exact same split used in training
    image_paths = sorted(xv_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(image_paths)
    n_val = max(1, int(len(image_paths) * VAL_FRACTION))
    train_paths = set(image_paths[n_val:])

    xv_train_groups = {p: xv_groups[p] for p in train_paths}
    print(f"xView train images for fine-tuning: {len(xv_train_groups)}")

    ds = dataset_mod.AircraftDetectionDataset(xv_train_groups)
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = True,
        collate_fn  = dataset_mod.collate_fn,
        num_workers = 0,
    )


# ── Freeze backbone, only train RPN + heads ────────────────────────────────────

def freeze_backbone(model):
    """Freeze all backbone (ResNet + FPN) parameters."""
    frozen = 0
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = False
            frozen += 1
    print(f"Froze {frozen} backbone parameter tensors — training RPN + heads only.")


# ── Training loop ───────────────────────────────────────────────────────────────

def train_one_epoch(model, optimizer, loader, device, epoch, n_epochs):
    model.train()
    totals = {}
    t0 = time.time()
    n_batches = len(loader)

    for batch_idx, (images, targets) in enumerate(loader):
        images  = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items() if isinstance(v, torch.Tensor)}
            for t in targets
        ]
        loss_dict = model(images, targets)
        losses    = sum(loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + v.item()

        elapsed = time.time() - t0
        print(f"  Epoch {epoch}/{n_epochs}  batch {batch_idx+1}/{n_batches}"
              f"  loss={losses.item():.4f}  elapsed={elapsed:.0f}s", flush=True)

    means = {k: v / n_batches for k, v in totals.items()}
    means["total"] = sum(means.values())
    return means


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    dataset_mod = _load_module("dataset_mod", "04_dataset.py")
    model_mod   = _load_module("model_mod",   "05_model.py")

    loader = build_xview_train_loader(dataset_mod)
    print(f"  Batches per epoch: {len(loader)}")
    print()

    model = model_mod.build_model().to(DEVICE)

    # Load existing checkpoint
    ckpt = torch.load(BASE_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded base checkpoint: {BASE_CKPT}  (epoch {ckpt['epoch']})")

    freeze_backbone(model)
    print()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        trainable, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    print(f"Device  : {DEVICE}")
    print(f"Epochs  : {EPOCHS}  |  batch_size={BATCH_SIZE}  |  lr={LR}")
    print()

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        print(f"── Epoch {epoch}/{EPOCHS} ──────────────────────────────────────")
        losses = train_one_epoch(model, optimizer, loader, DEVICE, epoch, EPOCHS)
        scheduler.step()

        parts = "  ".join(f"{k}={v:.4f}" for k, v in losses.items())
        print(f"  [avg] {parts}")
        print()

        if losses["total"] < best_loss:
            best_loss = losses["total"]

    torch.save({
        "epoch"      : EPOCHS,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "train_loss" : best_loss,
        "base_ckpt"  : str(BASE_CKPT),
    }, OUT_CKPT)
    print(f"Saved fine-tuned checkpoint → {OUT_CKPT}")
    print()
    print("Now evaluate with:")
    print(f"  python3 08_xview_eval.py --checkpoint {OUT_CKPT}")


if __name__ == "__main__":
    main()

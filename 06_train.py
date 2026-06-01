"""
Step 5: Training
==================
Fine-tunes the Faster R-CNN detector on the combined RarePlanes + xView dataset.

Faster R-CNN returns a loss dict in train mode containing:
    loss_classifier   — cross-entropy on predicted class vs ground truth
    loss_box_reg      — smooth-L1 on predicted box offsets vs ground truth
    loss_objectness   — RPN objectness (anchor is foreground vs background)
    loss_rpn_box_reg  — RPN box regression

All four losses are summed and backpropagated together.

Hyperparameters:
    epochs     = 2   (time-constrained; extend to 10+ for production)
    batch_size = 2   (Faster R-CNN is memory-heavy; 2 is safe on CPU/MPS)
    lr         = 5e-3
    momentum   = 0.9
    weight_decay = 5e-4
    seed       = 42

Run:
    python3 06_train.py
"""

import random
import time
from pathlib import Path

import torch

# Lazy imports resolved at bottom of file via _lazy_import()
build_dataloaders = None
build_model       = None


# ── Config ─────────────────────────────────────────────────────────────────────

SEED         = 42
EPOCHS       = 2
BATCH_SIZE   = 2
LR           = 5e-3
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
STEP_SIZE    = 1     # decay LR every N epochs
GAMMA        = 0.5   # LR multiplied by this each step
MAX_BATCHES  = 30    # set to None for full training; 30 = ~2 min smoke run on CPU

CKPT_DIR = Path("/Users/rohansingh/voyager_home/checkpoints")
CKPT_DIR.mkdir(exist_ok=True)

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)


# ── Training loop ──────────────────────────────────────────────────────────────

def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    totals = {}
    t0 = time.time()

    for batch_idx, (images, targets) in enumerate(loader):
        if MAX_BATCHES and batch_idx >= MAX_BATCHES:
            break

        images  = [img.to(device) for img in images]
        # Faster R-CNN targets must only contain tensor fields; strip str fields
        targets = [
            {k: v.to(device) for k, v in t.items() if isinstance(v, torch.Tensor)}
            for t in targets
        ]

        loss_dict = model(images, targets)
        losses    = sum(loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        # Accumulate for epoch-level logging
        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + v.item()

        elapsed = time.time() - t0
        n_total = min(MAX_BATCHES, len(loader)) if MAX_BATCHES else len(loader)
        print(f"  Epoch {epoch}  batch {batch_idx+1}/{n_total}"
              f"  loss={losses.item():.4f}  elapsed={elapsed:.0f}s", flush=True)

    n = len(loader)
    means = {k: v / n for k, v in totals.items()}
    means["total"] = sum(means.values())
    return means


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """
    Compute average training losses on the val set.
    Faster R-CNN only produces losses in train mode, so we temporarily
    switch to train mode without gradient tracking.
    """
    model.train()
    totals = {}

    for batch_idx, (images, targets) in enumerate(loader):
        if MAX_BATCHES and batch_idx >= MAX_BATCHES:
            break
        images  = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items() if isinstance(v, torch.Tensor)}
            for t in targets
        ]
        loss_dict = model(images, targets)
        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + v.item()

    n = min(MAX_BATCHES, len(loader)) if MAX_BATCHES else len(loader)
    means = {k: v / n for k, v in totals.items()}
    means["total"] = sum(means.values())
    return means


def print_losses(tag: str, losses: dict[str, float]) -> None:
    parts = "  ".join(f"{k}={v:.4f}" for k, v in losses.items())
    print(f"  [{tag}]  {parts}")


# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"Device : {DEVICE}")
    print(f"Epochs : {EPOCHS}  |  batch_size={BATCH_SIZE}  |  lr={LR}")
    print()

    # ── Data ────────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(
        batch_size=BATCH_SIZE, seed=SEED
    )

    # ── Model ───────────────────────────────────────────────────────────────
    model = build_model().to(DEVICE)
    print(f"Model loaded → {DEVICE}")
    print()

    # Only fine-tune the head by default — set requires_grad=True on all params
    # since we want the whole network to adapt to satellite imagery
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=STEP_SIZE, gamma=GAMMA
    )

    # ── Training loop ───────────────────────────────────────────────────────
    history = []
    for epoch in range(1, EPOCHS + 1):
        print(f"── Epoch {epoch}/{EPOCHS} ──────────────────────────────────────")
        t_start = time.time()

        train_losses = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch)
        val_losses   = evaluate_loss(model, val_loader, DEVICE)
        scheduler.step()

        elapsed = time.time() - t_start
        print_losses("train", train_losses)
        print_losses("val  ", val_losses)
        print(f"  LR={scheduler.get_last_lr()[0]:.2e}  epoch_time={elapsed:.0f}s")
        print()

        history.append({"epoch": epoch, "train": train_losses, "val": val_losses})

        # Save checkpoint after every epoch
        ckpt_path = CKPT_DIR / f"detector_epoch{epoch:02d}.pth"
        torch.save({
            "epoch"      : epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "train_loss" : train_losses["total"],
            "val_loss"   : val_losses["total"],
        }, ckpt_path)
        print(f"  Checkpoint saved → {ckpt_path}")
        print()

    print("Training complete.")
    print(f"Best val total loss: "
          f"{min(h['val']['total'] for h in history):.4f}")


# ── Import aliases so this file can be run standalone ──────────────────────────
# These avoid circular imports when other files import from 04_dataset / 05_model

import importlib, sys

def _lazy_import():
    global build_dataloaders, build_model
    spec = importlib.util.spec_from_file_location(
        "dataset_mod",
        Path(__file__).parent / "04_dataset.py"
    )
    dataset_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset_mod)
    build_dataloaders = dataset_mod.build_dataloaders

    spec2 = importlib.util.spec_from_file_location(
        "model_mod",
        Path(__file__).parent / "05_model.py"
    )
    model_mod = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(model_mod)
    build_model = model_mod.build_model


if __name__ == "__main__":
    _lazy_import()
    main()

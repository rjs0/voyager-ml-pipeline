"""
Plot per-batch training loss and epoch-level train/val loss from the training run.
Run:
    python3 plot_training_loss.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Per-batch losses from training terminal output ──────────────────────────────
epoch1_losses = [
    1.6995, 0.9008, 1.0189, 0.7856, 1.1711, 1.1992, 0.3264, 0.4937, 0.5930,
    0.2705, 0.3920, 1.7868, 0.2562, 0.3758, 0.4616, 0.4886, 0.3004, 0.3309,
    0.2846, 0.3527, 0.5220, 0.6134, 0.3982, 0.6844, 0.1556, 0.3044, 0.6172,
    0.5860, 0.4832, 0.2688,
]
epoch2_losses = [
    0.2311, 0.3541, 0.3317, 0.5895, 0.4537, 0.2560, 0.2120, 0.1890, 0.3671,
    0.3421, 0.3747, 0.4385, 0.1341, 0.1833, 0.1419, 0.5647, 0.2691, 0.2277,
    0.1256, 0.4587, 0.1918, 0.1676, 0.2520, 0.1792, 0.4796, 0.1315, 0.4374,
    0.6331, 0.6867, 0.3666,
]

# ── Epoch-level train / val losses ─────────────────────────────────────────────
epoch_train = [0.0100, 0.0054]   # total averaged across batches
epoch_val   = [0.4204, 0.2939]

# ── Epoch-level loss component breakdown ───────────────────────────────────────
components = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]
train_components = {
    "loss_classifier":   [0.0043, 0.0021],
    "loss_box_reg":      [0.0044, 0.0030],
    "loss_objectness":   [0.0012, 0.0002],
    "loss_rpn_box_reg":  [0.0002, 0.0001],
}
val_components = {
    "loss_classifier":   [0.1725, 0.1007],
    "loss_box_reg":      [0.2050, 0.1764],
    "loss_objectness":   [0.0329, 0.0086],
    "loss_rpn_box_reg":  [0.0100, 0.0082],
}

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Training Loss Summary (2 epochs × 30 batches)", fontsize=13, fontweight="bold")

# 1) Per-batch loss curve
ax = axes[0]
all_batches = list(range(1, 31)) + list(range(31, 61))
all_losses  = epoch1_losses + epoch2_losses
ax.plot(range(1, 31), epoch1_losses, color="steelblue", alpha=0.7, label="Epoch 1")
ax.plot(range(31, 61), epoch2_losses, color="darkorange", alpha=0.7, label="Epoch 2")
window = 5
smoothed = np.convolve(all_losses, np.ones(window)/window, mode="valid")
ax.plot(range(window, 61), smoothed, color="black", lw=2, label=f"{window}-batch avg")
ax.axvline(30.5, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Batch (global)")
ax.set_ylabel("Total Loss")
ax.set_title("Per-batch Training Loss")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 2) Epoch train vs val total loss
ax = axes[1]
epochs = [1, 2]
ax.plot(epochs, epoch_train, "o-", color="steelblue", label="Train (avg)")
ax.plot(epochs, epoch_val,   "s--", color="tomato",    label="Val")
ax.set_xlabel("Epoch")
ax.set_ylabel("Total Loss")
ax.set_title("Epoch-level Train vs Val Loss")
ax.legend()
ax.set_xticks([1, 2])
ax.grid(True, alpha=0.3)
# Note: train loss is averaged over 30 batches; val uses same 30-batch cap
ax.text(0.05, 0.95,
        "Note: train loss is averaged\nover 30 batches (not full epoch)",
        transform=ax.transAxes, fontsize=7, va="top", color="gray")

# 3) Val loss breakdown by component
ax = axes[2]
x = np.arange(2)
width = 0.18
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
bottoms = np.zeros(2)
for i, comp in enumerate(components):
    vals = val_components[comp]
    ax.bar(x, vals, width=0.5, bottom=bottoms, label=comp.replace("loss_", ""),
           color=colors[i], alpha=0.85)
    bottoms += np.array(vals)
ax.set_xlabel("Epoch")
ax.set_ylabel("Val Loss")
ax.set_title("Val Loss by Component")
ax.set_xticks([0, 1])
ax.set_xticklabels(["Epoch 1", "Epoch 2"])
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
from pathlib import Path
Path("results").mkdir(exist_ok=True)
plt.savefig("results/training_loss_plot.png", dpi=130, bbox_inches="tight")
print("Saved: results/training_loss_plot.png")

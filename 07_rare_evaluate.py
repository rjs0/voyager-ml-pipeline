"""
Step 6: Evaluation
====================
Evaluates the trained Faster R-CNN on the held-out RarePlanes test set.

Metrics:
    - mAP@0.5     : mean Average Precision at IoU threshold 0.5
    - Per-class AP : AP@0.5 broken down by large vs small aircraft
    - Per-source AP: AP@0.5 broken down by RarePlanes vs xView images
    - Confusion matrix : predicted class vs ground-truth class (matched detections)
    - Precision / Recall / F1 per class

Visualization:
    - 4 sample test tiles with predicted boxes overlaid (colored by class)
    - Confusion matrix heatmap
    - Precision-Recall curves per class

Run (after training):
    python3 07_evaluate.py --checkpoint checkpoints/detector_epoch02.pth

Or without a checkpoint (runs on randomly initialized model — sanity check only):
    python3 07_evaluate.py
"""

import argparse
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)

LABEL_NAMES  = {0: "background", 1: "large", 2: "small"}
CLASS_COLORS = {1: "red", 2: "lime"}
SCORE_THRESH = 0.5   # detections below this confidence are ignored
IOU_THRESH   = 0.5   # IoU threshold for a detection to count as a true positive


# ── Import helpers from other pipeline files ───────────────────────────────────

def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── IoU ────────────────────────────────────────────────────────────────────────

def box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes [N,4] and [M,4].
    Returns IoU matrix [N, M].
    """
    area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
    area_b = (box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])

    inter_x1 = torch.max(box_a[:, None, 0], box_b[None, :, 0])
    inter_y1 = torch.max(box_a[:, None, 1], box_b[None, :, 1])
    inter_x2 = torch.min(box_a[:, None, 2], box_b[None, :, 2])
    inter_y2 = torch.min(box_a[:, None, 3], box_b[None, :, 3])

    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


# ── Per-class AP computation ───────────────────────────────────────────────────

def compute_ap(
    all_preds: list[dict],   # [{"boxes","labels","scores","source"}]
    all_targets: list[dict], # [{"boxes","labels","source"}]
    cls: int,
    iou_thresh: float = IOU_THRESH,
) -> float:
    """
    Compute Average Precision for a single class using the VOC 11-point method.
    """
    # Collect all predictions for this class, sorted by descending score
    det_scores, det_tp, det_fp = [], [], []
    n_gt = 0

    for pred, target in zip(all_preds, all_targets):
        gt_boxes  = target["boxes"][target["labels"] == cls]
        det_boxes = pred["boxes"][pred["labels"] == cls]
        det_sc    = pred["scores"][pred["labels"] == cls]

        n_gt += len(gt_boxes)

        if len(det_boxes) == 0:
            continue

        # Sort detections by score descending
        order     = det_sc.argsort(descending=True)
        det_boxes = det_boxes[order]
        det_sc    = det_sc[order]

        matched_gt = torch.zeros(len(gt_boxes), dtype=torch.bool)

        for db, sc in zip(det_boxes, det_sc):
            det_scores.append(sc.item())
            if len(gt_boxes) == 0:
                det_tp.append(0); det_fp.append(1)
                continue
            iou = box_iou(db.unsqueeze(0), gt_boxes)[0]
            best_iou, best_idx = iou.max(0) if len(gt_boxes) > 0 else (torch.tensor(0.), 0)
            if best_iou >= iou_thresh and not matched_gt[best_idx]:
                matched_gt[best_idx] = True
                det_tp.append(1); det_fp.append(0)
            else:
                det_tp.append(0); det_fp.append(1)

    if n_gt == 0:
        return float("nan")
    if not det_scores:
        return 0.0

    # Sort all detections by score
    order     = np.argsort(-np.array(det_scores))
    tp_cumsum = np.cumsum(np.array(det_tp)[order])
    fp_cumsum = np.cumsum(np.array(det_fp)[order])

    recall    = tp_cumsum / n_gt
    precision = tp_cumsum / (tp_cumsum + fp_cumsum)

    # 11-point interpolation (VOC metric)
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precision[recall >= t].max() if any(recall >= t) else 0.0
        ap += p / 11
    return ap


# ── Run inference ──────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
PARTIAL_RESULTS_PATH = RESULTS_DIR / "eval_partial_results.pt"


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    score_thresh: float = SCORE_THRESH,
    max_batches: int | None = None,
) -> tuple[list[dict], list[dict]]:
    model.eval()
    all_preds, all_targets = [], []

    total = max_batches or len(loader)
    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        print(f"  Inference batch {batch_idx + 1}/{total}...", flush=True)
        images  = [img.to(device) for img in images]
        preds   = model(images)

        for pred, target in zip(preds, targets):
            keep = pred["scores"] >= score_thresh
            all_preds.append({
                "boxes"  : pred["boxes"][keep].cpu(),
                "labels" : pred["labels"][keep].cpu(),
                "scores" : pred["scores"][keep].cpu(),
                "source" : target["source"],
            })
            all_targets.append({
                "boxes"            : target["boxes"].cpu(),
                "labels"           : target["labels"].cpu(),
                "source"           : target["source"],
                "image_path"       : target["image_path"],
                "meta_propulsion"  : target.get("meta_propulsion", []),
                "meta_wingspan_cls": target.get("meta_wingspan_cls", []),
                "meta_xview_class" : target.get("meta_xview_class", []),
                "meta_role"        : target.get("meta_role", []),
            })

        # Save partial results after every batch so we can resume metrics if interrupted
        torch.save({"preds": all_preds, "targets": all_targets}, PARTIAL_RESULTS_PATH)

    return all_preds, all_targets


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(all_preds, all_targets) -> None:
    classes = [1, 2]

    # ── Test-set composition ────────────────────────────────────────────────
    n_with_planes    = sum(1 for t in all_targets if len(t["boxes"]) > 0)
    n_background     = sum(1 for t in all_targets if len(t["boxes"]) == 0)
    total_gt_large   = sum((t["labels"] == 1).sum().item() for t in all_targets)
    total_gt_small   = sum((t["labels"] == 2).sum().item() for t in all_targets)
    print("── Test-set composition (sampled images) ─────────────────────")
    print(f"  Images with ≥1 aircraft : {n_with_planes}")
    print(f"  Background images       : {n_background}")
    print(f"  Total GT boxes — large  : {total_gt_large}")
    print(f"  Total GT boxes — small  : {total_gt_small}")
    print()

    # ── Overall mAP ────────────────────────────────────────────────────────
    print("── Overall Detection Metrics (test set) ──────────────────────")
    aps = {}
    for cls in classes:
        ap = compute_ap(all_preds, all_targets, cls)
        aps[cls] = ap
        print(f"  AP@0.5  {LABEL_NAMES[cls]:<8} : {ap:.4f}")
    valid_aps = [v for v in aps.values() if not np.isnan(v)]
    print(f"  mAP@0.5          : {np.mean(valid_aps):.4f}")
    print()

    # ── Precision / Recall / F1 per class ──────────────────────────────────
    # For each class: match each predicted box greedily to the best GT box.
    # Unmatched predictions = FP; unmatched GT boxes = FN.
    print("── Precision / Recall / F1 per class ────────────────────────")
    total_preds = sum(len(p["boxes"]) for p in all_preds)
    print(f"  Total predicted boxes (score >= {SCORE_THRESH}): {total_preds}")
    print(f"  Total GT boxes: {sum(len(t['boxes']) for t in all_targets)}")
    print()
    for cls in classes:
        tp = fp = fn = 0
        for pred, target in zip(all_preds, all_targets):
            gt_mask   = target["labels"] == cls
            pred_mask = pred["labels"]   == cls
            gt_boxes   = target["boxes"][gt_mask]
            pred_boxes = pred["boxes"][pred_mask]
            matched_gt = set()

            # For each predicted box of this class, find best matching GT
            for pb in pred_boxes:
                if len(gt_boxes) == 0:
                    fp += 1
                    continue
                ious = box_iou(pb.unsqueeze(0), gt_boxes)[0]
                best_iou, best_idx = ious.max(0)
                if best_iou >= IOU_THRESH and best_idx.item() not in matched_gt:
                    tp += 1
                    matched_gt.add(best_idx.item())
                else:
                    fp += 1

            fn += gt_mask.sum().item() - len(matched_gt)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        print(f"  {LABEL_NAMES[cls]:<8}  P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}"
              f"  (TP={tp}  FP={fp}  FN={fn})")
    print()

    # ── Per-source breakdown ────────────────────────────────────────────────
    sources = sorted(set(t["source"] for t in all_targets))
    print("── Per-source mAP@0.5 ────────────────────────────────────────")
    for src in sources:
        src_preds   = [p for p, t in zip(all_preds, all_targets) if t["source"] == src]
        src_targets = [t for t in all_targets if t["source"] == src]
        if not src_targets:
            continue
        src_aps = [compute_ap(src_preds, src_targets, c) for c in classes]
        src_aps = [v for v in src_aps if not np.isnan(v)]
        mean_ap = np.mean(src_aps) if src_aps else float("nan")
        print(f"  {src:<30} mAP={mean_ap:.4f}  (n={len(src_targets)} images)")
    print()

    # ── Per-propulsion breakdown (RarePlanes only) ──────────────────────────
    # Match each GT box to its best prediction and check propulsion label.
    # This shows whether jet or propeller aircraft are harder to detect/classify.
    print("── Per-propulsion Precision (RarePlanes GT boxes) ────────────")
    prop_stats = defaultdict(lambda: {"tp": 0, "fn": 0})

    for pred, target in zip(all_preds, all_targets):
        if not target["meta_propulsion"] or all(p is None for p in target["meta_propulsion"]):
            continue
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]

        for i, (gt_box, gt_lbl, prop) in enumerate(
            zip(gt_boxes, gt_labels, target["meta_propulsion"])
        ):
            if prop is None:
                continue
            if len(pred["boxes"]) == 0:
                prop_stats[prop]["fn"] += 1
                continue
            iou = box_iou(gt_box.unsqueeze(0), pred["boxes"])[0]
            best_iou, best_idx = iou.max(0)
            if best_iou >= IOU_THRESH and pred["labels"][best_idx] == gt_lbl:
                prop_stats[prop]["tp"] += 1
            else:
                prop_stats[prop]["fn"] += 1

    for prop, s in sorted(prop_stats.items()):
        total  = s["tp"] + s["fn"]
        recall = s["tp"] / total if total > 0 else 0.0
        print(f"  {prop:<12}  recall={recall:.3f}  "
              f"({s['tp']} correct / {total} GT boxes)")
    print()

    # ── Per-wingspan-class breakdown (RarePlanes) ───────────────────────────
    print("── Per-wingspan-class Recall (RarePlanes GT boxes) ───────────")
    wc_stats = defaultdict(lambda: {"tp": 0, "fn": 0})

    for pred, target in zip(all_preds, all_targets):
        if not target["meta_wingspan_cls"]:
            continue
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]

        for gt_box, gt_lbl, wc in zip(
            gt_boxes, gt_labels, target["meta_wingspan_cls"]
        ):
            if wc is None:
                continue
            if len(pred["boxes"]) == 0:
                wc_stats[wc]["fn"] += 1
                continue
            iou = box_iou(gt_box.unsqueeze(0), pred["boxes"])[0]
            best_iou, best_idx = iou.max(0)
            if best_iou >= IOU_THRESH and pred["labels"][best_idx] == gt_lbl:
                wc_stats[wc]["tp"] += 1
            else:
                wc_stats[wc]["fn"] += 1

    for wc, s in sorted(wc_stats.items()):
        total  = s["tp"] + s["fn"]
        recall = s["tp"] / total if total > 0 else 0.0
        label  = "large" if wc >= 3 else "small"
        print(f"  wingspan_class={wc} ({label:<5})  "
              f"recall={recall:.3f}  ({s['tp']}/{total})")
    print()

    # ── Per-xview-class breakdown ───────────────────────────────────────────
    print("── Per-xView-class Recall ────────────────────────────────────")
    xv_stats = defaultdict(lambda: {"tp": 0, "fn": 0})

    for pred, target in zip(all_preds, all_targets):
        if not target["meta_xview_class"]:
            continue
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]

        for gt_box, gt_lbl, xvc in zip(
            gt_boxes, gt_labels, target["meta_xview_class"]
        ):
            if xvc is None:
                continue
            if len(pred["boxes"]) == 0:
                xv_stats[xvc]["fn"] += 1
                continue
            iou = box_iou(gt_box.unsqueeze(0), pred["boxes"])[0]
            best_iou, best_idx = iou.max(0)
            if best_iou >= IOU_THRESH and pred["labels"][best_idx] == gt_lbl:
                xv_stats[xvc]["tp"] += 1
            else:
                xv_stats[xvc]["fn"] += 1

    for xvc, s in sorted(xv_stats.items()):
        total  = s["tp"] + s["fn"]
        recall = s["tp"] / total if total > 0 else 0.0
        print(f"  {xvc:<22}  recall={recall:.3f}  ({s['tp']}/{total})")
    print()


# ── Confusion matrix ───────────────────────────────────────────────────────────

def plot_confusion_matrix(all_preds, all_targets) -> None:
    """
    Match each detection to its highest-IoU ground truth box and
    record predicted class vs true class.
    """
    cm = np.zeros((3, 3), dtype=int)  # rows=true, cols=pred (0=bg,1=large,2=small)

    for pred, target in zip(all_preds, all_targets):
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]
        det_boxes = pred["boxes"]
        det_labels = pred["labels"]

        matched_gt = torch.zeros(len(gt_boxes), dtype=torch.bool)

        for db, dl in zip(det_boxes, det_labels):
            if len(gt_boxes) == 0:
                cm[0, dl.item()] += 1  # false positive → true=bg
                continue
            iou = box_iou(db.unsqueeze(0), gt_boxes)[0]
            best_iou, best_idx = iou.max(0)
            if best_iou >= IOU_THRESH and not matched_gt[best_idx]:
                matched_gt[best_idx] = True
                true_label = gt_labels[best_idx].item()
                cm[true_label, dl.item()] += 1
            else:
                cm[0, dl.item()] += 1  # false positive

        # Unmatched GTs → false negatives (predicted as background)
        for i, matched in enumerate(matched_gt):
            if not matched:
                cm[gt_labels[i].item(), 0] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["background", "large", "small"]
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (matched detections)", fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "eval_confusion_matrix.png", dpi=120, bbox_inches="tight")
    print("  Saved: results/eval_confusion_matrix.png")
    plt.show()


# ── Visual samples ─────────────────────────────────────────────────────────────

def visualize_predictions(all_preds, all_targets, loader, n: int = 4) -> None:
    """Draw predicted and GT boxes on a sample of test images."""
    dataset = loader.dataset
    indices = list(range(min(n, len(dataset))))

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        img_path_str = dataset.samples[idx][0]
        img = np.array(Image.open(img_path_str).convert("RGB"))

        pred   = all_preds[idx]
        target = all_targets[idx]

        ax.imshow(img)
        ax.set_title(f"idx={idx}\nsrc={target['source']}", fontsize=8)
        ax.axis("off")

        # Ground truth — dashed white boxes
        for box, lbl in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box.tolist()
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor="white", facecolor="none", linestyle="--"
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 2, f"GT:{LABEL_NAMES[lbl.item()]}", color="white", fontsize=6)

        # Predictions — solid colored boxes
        for box, lbl, sc in zip(pred["boxes"], pred["labels"], pred["scores"]):
            x1, y1, x2, y2 = box.tolist()
            color = CLASS_COLORS.get(lbl.item(), "yellow")
            rect  = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 10, f"{LABEL_NAMES[lbl.item()]} {sc:.2f}",
                    color=color, fontsize=6)

    plt.suptitle("Predictions (solid) vs Ground Truth (dashed white)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "eval_predictions.png", dpi=120, bbox_inches="tight")
    print("  Saved: results/eval_predictions.png")
    plt.show()


# ── Main ────────────────────────────────────────────────────────────────────────

def run_metrics_only() -> None:
    """Load partial inference results from disk and compute all metrics."""
    if not PARTIAL_RESULTS_PATH.exists():
        print(f"No partial results found at {PARTIAL_RESULTS_PATH}. Run inference first.")
        return
    saved = torch.load(PARTIAL_RESULTS_PATH, map_location="cpu")
    all_preds, all_targets = saved["preds"], saved["targets"]
    print(f"Loaded {len(all_preds)} images from {PARTIAL_RESULTS_PATH}")
    print()

    import os; os.environ["MPLBACKEND"] = os.environ.get("MPLBACKEND", "Agg")

    dataset_mod = _load_module("dataset_mod", "04_dataset.py")
    _, _, test_loader = dataset_mod.build_dataloaders()

    compute_metrics(all_preds, all_targets)
    plot_confusion_matrix(all_preds, all_targets)
    visualize_predictions(all_preds, all_targets, test_loader)


def main(checkpoint: str | None = None, from_results: bool = False) -> None:
    import os; os.environ["MPLBACKEND"] = os.environ.get("MPLBACKEND", "Agg")

    if from_results:
        run_metrics_only()
        return

    dataset_mod = _load_module("dataset_mod", "04_dataset.py")
    model_mod   = _load_module("model_mod",   "05_model.py")

    _, _, test_loader = dataset_mod.build_dataloaders()

    model = model_mod.build_model().to(DEVICE)

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint: {checkpoint}  (epoch {ckpt['epoch']})")
    else:
        print("No checkpoint provided — evaluating randomly initialized model.")
    print()

    print("Running inference on test set (first 100 batches)...")
    all_preds, all_targets = run_inference(model, test_loader, DEVICE, max_batches=100)
    print(f"Processed {len(all_preds)} test images.", flush=True)
    print()

    compute_metrics(all_preds, all_targets)
    plot_confusion_matrix(all_preds, all_targets)
    visualize_predictions(all_preds, all_targets, test_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint .pth file")
    parser.add_argument("--from-results", action="store_true",
                        help="Skip inference; load eval_partial_results.pt and compute metrics")
    args = parser.parse_args()
    main(args.checkpoint, from_results=args.from_results)

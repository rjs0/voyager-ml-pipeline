"""
Step 7: xView-specific Evaluation
===================================
Evaluates the trained Faster R-CNN on the xView val split — the ~20% of
xView images held out from training (same seed=42 split as 04_dataset.py).

Outputs (separate from RarePlanes eval files):
    xview_eval_confusion_matrix.png
    xview_eval_predictions.png
    xview_eval_results.md

Run:
    python3 08_xview_eval.py --checkpoint checkpoints/detector_epoch02.pth
"""

import argparse
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from torch.utils.data import DataLoader


SEED        = 42
VAL_FRACTION = 0.2
BATCH_SIZE  = 2

CHIPS_DIR   = Path("/Users/rohansingh/voyager_home/aircraft_annotations")

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)

LABEL_NAMES  = {0: "background", 1: "large", 2: "small"}
CLASS_COLORS = {1: "red", 2: "lime"}
SCORE_THRESH = 0.5
IOU_THRESH   = 0.5


# ── Load pipeline modules ───────────────────────────────────────────────────────

def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Build xView-only val DataLoader ────────────────────────────────────────────

def build_xview_val_loader(batch_size: int = BATCH_SIZE, seed: int = SEED) -> DataLoader:
    dataset_mod = _load_module("dataset_mod", "04_dataset.py")

    xv_records = dataset_mod.load_manifest(CHIPS_DIR / "xview_manifest.json")
    xv_groups  = dataset_mod.group_by_image(xv_records)

    # Reproduce the exact same 80/20 split used in training
    image_paths = sorted(xv_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(image_paths)
    n_val = max(1, int(len(image_paths) * VAL_FRACTION))
    val_paths = set(image_paths[:n_val])

    xv_val_groups = {p: xv_groups[p] for p in val_paths}

    print(f"xView total images  : {len(xv_groups)}")
    print(f"xView val images    : {len(xv_val_groups)}  (held out from training)")

    ds = dataset_mod.AircraftDetectionDataset(xv_val_groups)
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        collate_fn  = dataset_mod.collate_fn,
        num_workers = 0,
    )


# ── IoU helper ─────────────────────────────────────────────────────────────────

def box_iou(box, boxes):
    x1 = torch.max(box[0], boxes[:, 0])
    y1 = torch.max(box[1], boxes[:, 1])
    x2 = torch.min(box[2], boxes[:, 2])
    y2 = torch.min(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    area_box  = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area_box + area_boxes - inter + 1e-6)


# ── Inference ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    total = len(loader)
    for batch_idx, (images, targets) in enumerate(loader):
        print(f"  xView batch {batch_idx + 1}/{total}...", flush=True)
        images = [img.to(device) for img in images]
        preds  = model(images)
        for pred, target in zip(preds, targets):
            keep = pred["scores"] >= SCORE_THRESH
            all_preds.append({
                "boxes" : pred["boxes"][keep].cpu(),
                "labels": pred["labels"][keep].cpu(),
                "scores": pred["scores"][keep].cpu(),
            })
            all_targets.append({
                "boxes"           : target["boxes"].cpu(),
                "labels"          : target["labels"].cpu(),
                "image_path"      : target["image_path"],
                "meta_xview_class": target.get("meta_xview_class", []),
            })
    return all_preds, all_targets


# ── AP helper ──────────────────────────────────────────────────────────────────

def compute_ap(all_preds, all_targets, cls):
    entries = []
    n_gt = 0
    for pred, target in zip(all_preds, all_targets):
        gt_mask = target["labels"] == cls
        n_gt += gt_mask.sum().item()
        gt_boxes = target["boxes"][gt_mask]
        matched  = set()
        pred_mask = pred["labels"] == cls
        scores    = pred["scores"][pred_mask]
        boxes     = pred["boxes"][pred_mask]
        order = scores.argsort(descending=True)
        for idx in order:
            pb = boxes[idx]
            sc = scores[idx].item()
            if len(gt_boxes) == 0:
                entries.append((sc, 0))
                continue
            ious = box_iou(pb, gt_boxes)
            best_iou, best_j = ious.max(0)
            if best_iou >= IOU_THRESH and best_j.item() not in matched:
                entries.append((sc, 1))
                matched.add(best_j.item())
            else:
                entries.append((sc, 0))
    if n_gt == 0:
        return float("nan")
    entries.sort(key=lambda x: -x[0])
    tp = fp = 0
    precisions, recalls = [], []
    for _, is_tp in entries:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_gt)
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls):
        ap += p * (r - prev_r)
        prev_r = r
    return ap


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(all_preds, all_targets):
    classes = [1, 2]
    lines = []

    # Composition
    n_with = sum(1 for t in all_targets if len(t["boxes"]) > 0)
    n_bg   = sum(1 for t in all_targets if len(t["boxes"]) == 0)
    total_large = sum((t["labels"] == 1).sum().item() for t in all_targets)
    total_small = sum((t["labels"] == 2).sum().item() for t in all_targets)
    lines += [
        "## xView Val Set Composition",
        f"- Images with ≥1 aircraft : {n_with}",
        f"- Background images       : {n_bg}",
        f"- Total GT large boxes    : {total_large}",
        f"- Total GT small boxes    : {total_small}",
        "",
    ]

    print("── xView Val Composition ─────────────────────────────────────")
    print(f"  Images with ≥1 aircraft : {n_with}")
    print(f"  Background images       : {n_bg}")
    print(f"  GT large : {total_large}  |  GT small : {total_small}")
    print()

    # mAP
    print("── xView mAP@0.5 ─────────────────────────────────────────────")
    aps = {}
    for cls in classes:
        ap = compute_ap(all_preds, all_targets, cls)
        aps[cls] = ap
        print(f"  AP@0.5  {LABEL_NAMES[cls]:<8} : {ap:.4f}")
    valid = [v for v in aps.values() if not np.isnan(v)]
    map_score = np.mean(valid) if valid else float("nan")
    print(f"  mAP@0.5          : {map_score:.4f}")
    print()
    lines += [
        "## mAP@0.5",
        f"| Class  | AP@0.5 |",
        f"|--------|--------|",
        f"| large  | {aps[1]:.4f} |",
        f"| small  | {aps[2]:.4f} |",
        f"| **mAP** | **{map_score:.4f}** |",
        "",
    ]

    # Precision / Recall / F1
    print("── xView Precision / Recall / F1 ─────────────────────────────")
    total_pred = sum(len(p["boxes"]) for p in all_preds)
    total_gt   = sum(len(t["boxes"]) for t in all_targets)
    print(f"  Total predicted boxes : {total_pred}  |  Total GT boxes : {total_gt}")
    print()
    prf_lines = [
        "## Precision / Recall / F1",
        f"Total predicted boxes: {total_pred}  |  Total GT boxes: {total_gt}",
        "",
        "| Class  | Precision | Recall | F1    | TP | FP | FN |",
        "|--------|-----------|--------|-------|----|----|----|",
    ]
    for cls in classes:
        tp = fp = fn = 0
        for pred, target in zip(all_preds, all_targets):
            gt_mask   = target["labels"] == cls
            pred_mask = pred["labels"]   == cls
            gt_boxes   = target["boxes"][gt_mask]
            pred_boxes = pred["boxes"][pred_mask]
            matched_gt = set()
            for pb in pred_boxes:
                if len(gt_boxes) == 0:
                    fp += 1
                    continue
                ious = box_iou(pb, gt_boxes)
                best_iou, best_idx = ious.max(0)
                if best_iou >= IOU_THRESH and best_idx.item() not in matched_gt:
                    tp += 1
                    matched_gt.add(best_idx.item())
                else:
                    fp += 1
            fn += gt_mask.sum().item() - len(matched_gt)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        print(f"  {LABEL_NAMES[cls]:<8}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}"
              f"  (TP={tp}  FP={fp}  FN={fn})")
        prf_lines.append(f"| {LABEL_NAMES[cls]:<6} | {prec:.3f}      | {rec:.3f}  | {f1:.3f} | {tp} | {fp} | {fn} |")
    print()
    lines += prf_lines + [""]

    # Per-xView-class recall
    print("── Per-xView-class Recall ────────────────────────────────────")
    xv_stats = defaultdict(lambda: {"tp": 0, "fn": 0})
    for pred, target in zip(all_preds, all_targets):
        if not target["meta_xview_class"]:
            continue
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]
        for gt_box, gt_lbl, xvc in zip(gt_boxes, gt_labels, target["meta_xview_class"]):
            if xvc is None:
                continue
            if len(pred["boxes"]) == 0:
                xv_stats[xvc]["fn"] += 1
                continue
            ious = box_iou(gt_box, pred["boxes"])
            best_iou, best_idx = ious.max(0)
            if best_iou >= IOU_THRESH and pred["labels"][best_idx] == gt_lbl:
                xv_stats[xvc]["tp"] += 1
            else:
                xv_stats[xvc]["fn"] += 1
    xvc_lines = [
        "## Per-xView-class Recall",
        "| xView class | Recall | TP / GT |",
        "|-------------|--------|---------|",
    ]
    for xvc, s in sorted(xv_stats.items()):
        total  = s["tp"] + s["fn"]
        recall = s["tp"] / total if total > 0 else 0.0
        print(f"  {xvc:<22}  recall={recall:.3f}  ({s['tp']}/{total})")
        xvc_lines.append(f"| {xvc:<22} | {recall:.3f}  | {s['tp']}/{total} |")
    print()
    lines += xvc_lines + [""]

    return lines


# ── Confusion matrix ────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def plot_confusion_matrix(all_preds, all_targets, out_path=None):
    out_path = out_path or str(RESULTS_DIR / "xview_eval_confusion_matrix.png")
    label_ids = [0, 1, 2]
    n = len(label_ids)
    cm = np.zeros((n, n), dtype=int)

    for pred, target in zip(all_preds, all_targets):
        gt_boxes  = target["boxes"]
        gt_labels = target["labels"]
        matched_pred = set()

        for gt_box, gt_lbl in zip(gt_boxes, gt_labels):
            if len(pred["boxes"]) == 0:
                cm[gt_lbl.item()][0] += 1
                continue
            ious = box_iou(gt_box, pred["boxes"])
            best_iou, best_idx = ious.max(0)
            if best_iou >= IOU_THRESH:
                pred_lbl = pred["labels"][best_idx].item()
                cm[gt_lbl.item()][pred_lbl] += 1
                matched_pred.add(best_idx.item())
            else:
                cm[gt_lbl.item()][0] += 1

        for i, (pb, pl) in enumerate(zip(pred["boxes"], pred["labels"])):
            if i not in matched_pred:
                cm[0][pl.item()] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    names = [LABEL_NAMES[i] for i in label_ids]
    ax.set_xticklabels(names); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("xView Confusion Matrix (matched detections)")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close()


# ── Sample predictions visualization ───────────────────────────────────────────

def visualize_predictions(all_preds, all_targets, n=4, out_path=None):
    out_path = out_path or str(RESULTS_DIR / "xview_eval_predictions.png")
    idxs = [i for i, t in enumerate(all_targets) if len(t["boxes"]) > 0][:n]
    if not idxs:
        idxs = list(range(min(n, len(all_targets))))

    fig, axes = plt.subplots(1, len(idxs), figsize=(5 * len(idxs), 5))
    if len(idxs) == 1:
        axes = [axes]

    for ax, idx in zip(axes, idxs):
        target = all_targets[idx]
        pred   = all_preds[idx]
        img    = Image.open(target["image_path"]).convert("RGB")

        # Scale to match resize applied during inference
        orig_w, orig_h = img.size
        from dataset_mod import MAX_XVIEW_DIM  # imported via _load_module
        if max(orig_w, orig_h) > MAX_XVIEW_DIM:
            scale = MAX_XVIEW_DIM / max(orig_w, orig_h)
            img = img.resize((int(orig_w * scale), int(orig_h * scale)), Image.BILINEAR)

        ax.imshow(img)
        ax.axis("off")
        ax.set_title(Path(target["image_path"]).name[:30], fontsize=7)

        for box, lbl in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box.tolist()
            rect = patches.FancyBboxPatch(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2, edgecolor="white", facecolor="none", linestyle="--"
            )
            ax.add_patch(rect)

        for box, lbl, sc in zip(pred["boxes"], pred["labels"], pred["scores"]):
            color = CLASS_COLORS.get(lbl.item(), "yellow")
            x1, y1, x2, y2 = box.tolist()
            rect = patches.FancyBboxPatch(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2, edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 8, f"{LABEL_NAMES[lbl.item()]} {sc:.2f}",
                    color=color, fontsize=6)

    plt.suptitle("xView Predictions (solid) vs GT (dashed white)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close()


# ── Write markdown results ──────────────────────────────────────────────────────

def write_results_md(lines, checkpoint, n_images):
    out = RESULTS_DIR / "xview_eval_results.md"
    header = [
        "# xView-specific Evaluation Results",
        f"**Checkpoint**: `{checkpoint}`  ",
        f"**Images evaluated**: {n_images} (xView val split — held out from training)  ",
        f"**Score threshold**: {SCORE_THRESH}  **IoU threshold**: {IOU_THRESH}",
        "",
    ]
    out.write_text("\n".join(header + lines))
    print(f"  Saved: {out}")


# ── Main ────────────────────────────────────────────────────────────────────────

def main(checkpoint):
    import os; os.environ["MPLBACKEND"] = os.environ.get("MPLBACKEND", "Agg")

    # Need dataset_mod in scope for visualize_predictions
    import sys
    dataset_mod = _load_module("dataset_mod", "04_dataset.py")
    sys.modules["dataset_mod"] = dataset_mod

    model_mod = _load_module("model_mod", "05_model.py")

    xview_loader = build_xview_val_loader()
    print()

    model = model_mod.build_model().to(DEVICE)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint: {checkpoint}  (epoch {ckpt['epoch']})")
    else:
        print("No checkpoint — random weights.")
    print()

    print(f"Running xView inference ({len(xview_loader)} batches)...")
    all_preds, all_targets = run_inference(model, xview_loader, DEVICE)
    print(f"Processed {len(all_preds)} xView images.")
    print()

    md_lines = compute_metrics(all_preds, all_targets)
    plot_confusion_matrix(all_preds, all_targets)
    visualize_predictions(all_preds, all_targets)
    write_results_md(md_lines, checkpoint, len(all_preds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    main(args.checkpoint)

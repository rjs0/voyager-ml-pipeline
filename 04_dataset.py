"""
Step 3: Dataset & DataLoader
==============================
Builds PyTorch Datasets for Faster R-CNN from the manifests produced by
03_preprocess_bboxes.py.

LABELS:
    0 = background  (implicit — images with empty box tensors)
    1 = large aircraft
    2 = small aircraft

Split strategy:
    - rareplanes_train_manifest + xview_manifest → 80% train / 20% val
      Split is by unique IMAGE PATH, not by chip, to prevent leakage.
    - rareplanes_test_manifest → held-out test set (never touched during training)
    - xview background images → added to train split only

xView images can be several thousand pixels wide. They are resized to at most
MAX_XVIEW_DIM on the longer side before being returned; bboxes are scaled
accordingly. RarePlanes tiles are 512×512 and returned as-is.

Usage:
    from 04_dataset import build_dataloaders
    train_loader, val_loader, test_loader = build_dataloaders()
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF


# ── Config ─────────────────────────────────────────────────────────────────────

SEED          = 42
VAL_FRACTION  = 0.2
BATCH_SIZE    = 2
NUM_WORKERS   = 0      # 0 = load in main process; safe on macOS with PIL
MAX_XVIEW_DIM = 1333   # resize xView long-edge to this; matches Faster R-CNN default

CHIPS_DIR  = Path("/Users/rohansingh/voyager_home/aircraft_annotations")
BG_DIR     = Path("/Users/rohansingh/voyager_home/xViewSet/images_background")

LABEL_NAMES = {0: "background", 1: "large", 2: "small"}


# ── Load manifests ─────────────────────────────────────────────────────────────

def load_manifest(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def group_by_image(records: list[dict]) -> dict[str, list[dict]]:
    """Group annotation records by their image path."""
    groups = defaultdict(list)
    for r in records:
        groups[r["image_path"]].append(r)
    return dict(groups)


# ── Train / val split ──────────────────────────────────────────────────────────

def split_by_image(
    image_groups: dict[str, list[dict]],
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> tuple[dict, dict]:
    """
    Split a dict keyed by image_path into train and val subsets.
    The split is performed at the IMAGE level so no image's chips
    appear in both splits.
    """
    image_paths = sorted(image_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(image_paths)

    n_val = max(1, int(len(image_paths) * val_fraction))
    val_paths  = set(image_paths[:n_val])
    train_paths = set(image_paths[n_val:])

    train = {p: image_groups[p] for p in train_paths}
    val   = {p: image_groups[p] for p in val_paths}
    return train, val


# ── Dataset ────────────────────────────────────────────────────────────────────

class AircraftDetectionDataset(Dataset):
    """
    Returns (image_tensor, target) pairs in the format expected by
    torchvision's Faster R-CNN:

        image_tensor : FloatTensor [3, H, W] in [0, 1]
        target = {
            "boxes"    : FloatTensor [N, 4]  (x1, y1, x2, y2)
            "labels"   : Int64Tensor [N]     (1=large, 2=small)
            "image_id" : Int64Tensor [1]
        }

    Images with zero aircraft (background images) have N=0 tensors.
    """

    def __init__(
        self,
        image_groups: dict[str, list[dict]],
        background_paths: list[Path] | None = None,
    ):
        # Each entry is (image_path_str, list_of_records)
        # Background images have an empty records list
        self.samples: list[tuple[str, list[dict]]] = list(image_groups.items())

        if background_paths:
            for p in background_paths:
                self.samples.append((str(p), []))  # zero boxes; source="xview_background"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_path_str, records = self.samples[idx]
        img_path = Path(img_path_str)

        # Derive source from the first record, or from path for background images
        if records:
            source = records[0].get("source", "unknown")
        else:
            source = "xview_background"

        # ── Load image ──────────────────────────────────────────────────────
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        # Resize large xView images so training is tractable.
        # RarePlanes tiles are 512×512 and are not resized.
        scale = 1.0
        if max(orig_w, orig_h) > MAX_XVIEW_DIM:
            scale = MAX_XVIEW_DIM / max(orig_w, orig_h)
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            img = img.resize((new_w, new_h), Image.BILINEAR)

        img_tensor = TF.to_tensor(img)  # [3, H, W] in [0, 1]

        # ── Build targets ───────────────────────────────────────────────────
        if records:
            boxes             = []
            labels            = []
            # Per-box raw metadata — kept as lists (not tensors) for evaluation.
            # These let us break down failures by propulsion type, wingspan class,
            # or xView class rather than just the coarse large/small label.
            meta_propulsion   = []   # "jet" | "propeller" | None (xView has no propulsion)
            meta_wingspan_cls = []   # int 1-6 | None (xView only)
            meta_xview_class  = []   # "cargo_plane" | "small_aircraft" | None (RarePlanes only)
            meta_role         = []   # RarePlanes role string | None

            for r in records:
                x1 = r["x1"] * scale
                y1 = r["y1"] * scale
                x2 = r["x2"] * scale
                y2 = r["y2"] * scale
                # Clamp to resized image bounds and skip degenerate boxes
                x1 = max(0.0, x1); y1 = max(0.0, y1)
                x2 = min(float(img_tensor.shape[2]), x2)
                y2 = min(float(img_tensor.shape[1]), y2)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(r["label"])
                meta_propulsion.append(r.get("propulsion"))
                meta_wingspan_cls.append(r.get("faa_wingspan_class"))
                meta_xview_class.append(r.get("xview_class"))
                meta_role.append(r.get("role"))

            if boxes:
                boxes_t  = torch.tensor(boxes,  dtype=torch.float32)
                labels_t = torch.tensor(labels, dtype=torch.int64)
            else:
                boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
                labels_t = torch.zeros((0,),   dtype=torch.int64)
                meta_propulsion = meta_wingspan_cls = meta_xview_class = meta_role = []
        else:
            # Background image — no annotations
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.int64)
            meta_propulsion = meta_wingspan_cls = meta_xview_class = meta_role = []

        target = {
            "boxes"            : boxes_t,
            "labels"           : labels_t,
            "image_id"         : torch.tensor([idx], dtype=torch.int64),
            "source"           : source,
            "image_path"       : img_path_str,
            # Raw per-box metadata for fine-grained evaluation
            "meta_propulsion"  : meta_propulsion,   # list[str|None]
            "meta_wingspan_cls": meta_wingspan_cls,  # list[int|None]
            "meta_xview_class" : meta_xview_class,   # list[str|None]
            "meta_role"        : meta_role,          # list[str|None]
        }

        return img_tensor, target


# ── Collate ────────────────────────────────────────────────────────────────────

def collate_fn(batch):
    """
    Each image has a different number of boxes so we cannot stack into a
    single tensor. Return lists instead — the format Faster R-CNN expects.
    """
    return tuple(zip(*batch))


# ── Build loaders ──────────────────────────────────────────────────────────────

def build_dataloaders(
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).

    train_loader : RarePlanes train 80% + xView 80% + all background images
    val_loader   : RarePlanes train 20% + xView 20%
    test_loader  : RarePlanes test manifest (held-out, never seen during training)
    """
    # ── Load manifests ──────────────────────────────────────────────────────
    rp_train_records = load_manifest(CHIPS_DIR / "rareplanes_train_manifest.json")
    rp_test_records  = load_manifest(CHIPS_DIR / "rareplanes_test_manifest.json")
    xv_records       = load_manifest(CHIPS_DIR / "xview_manifest.json")

    print(f"Loaded manifests:")
    print(f"  RarePlanes train : {len(rp_train_records):,} records")
    print(f"  RarePlanes test  : {len(rp_test_records):,} records")
    print(f"  xView            : {len(xv_records):,} records")
    print()

    # ── Group by image ──────────────────────────────────────────────────────
    rp_train_groups = group_by_image(rp_train_records)
    xv_groups       = group_by_image(xv_records)
    rp_test_groups  = group_by_image(rp_test_records)

    print(f"Unique images:")
    print(f"  RarePlanes train : {len(rp_train_groups):,}")
    print(f"  xView            : {len(xv_groups):,}")
    print(f"  RarePlanes test  : {len(rp_test_groups):,}")
    print()

    # ── 80/20 split per source ──────────────────────────────────────────────
    rp_train_split, rp_val_split = split_by_image(rp_train_groups, seed=seed)
    xv_train_split, xv_val_split = split_by_image(xv_groups, seed=seed)

    # Merge train splits; background images go to train only
    train_groups = {**rp_train_split, **xv_train_split}
    val_groups   = {**rp_val_split,   **xv_val_split}

    bg_paths = sorted(BG_DIR.glob("*.tif")) if BG_DIR.exists() else []

    print(f"Split (by image):")
    print(f"  Train images : {len(train_groups):,}  + {len(bg_paths)} background")
    print(f"  Val   images : {len(val_groups):,}")
    print(f"  Test  images : {len(rp_test_groups):,}")
    print()

    # ── Build datasets ──────────────────────────────────────────────────────
    train_ds = AircraftDetectionDataset(train_groups, background_paths=bg_paths)
    val_ds   = AircraftDetectionDataset(val_groups)
    test_ds  = AircraftDetectionDataset(rp_test_groups)

    # ── Build loaders ───────────────────────────────────────────────────────
    loader_kwargs = dict(
        batch_size  = batch_size,
        collate_fn  = collate_fn,
        num_workers = NUM_WORKERS,
        pin_memory  = False,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    print(f"DataLoaders ready (batch_size={batch_size}):")
    print(f"  Train batches : {len(train_loader):,}")
    print(f"  Val   batches : {len(val_loader):,}")
    print(f"  Test  batches : {len(test_loader):,}")

    return train_loader, val_loader, test_loader


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    train_loader, val_loader, test_loader = build_dataloaders()

    print()
    print("── Smoke test: first train batch ─────────────────────────────")
    images, targets = next(iter(train_loader))
    for i, (img, tgt) in enumerate(zip(images, targets)):
        print(f"  Image {i}: shape={tuple(img.shape)}  source={tgt['source']}")
        print(f"    boxes : {tgt['boxes'].shape}  {tgt['boxes'][:2]}")
        print(f"    labels: {tgt['labels']}")
    print()
    print("Dataset OK.")

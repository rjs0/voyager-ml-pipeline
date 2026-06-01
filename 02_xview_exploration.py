"""
xView — Step 1: Data Exploration (Aircraft Subset)
====================================================
Analyse class distribution, annotation quality, and image properties
for the 4 aircraft classes extracted from xView.

Run:
    python3 02_xview_exploration.py

Dependencies: stdlib + numpy + Pillow + matplotlib
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from PIL import Image


# ── Config ─────────────────────────────────────────────────────────────────────

ROOT    = Path("/Users/rohansingh/voyager_home/xViewSet")
GEO     = ROOT / "xView_train.geojson"
IMG_DIR = ROOT / "images"

# xView type_id → human label for aircraft classes
AIRCRAFT_CLASSES = {
    11: "Fixed-wing Aircraft",
    12: "Small Aircraft",
    13: "Cargo Plane",
    15: "Helicopter",
}
COLORS = {11: "red", 12: "lime", 13: "cyan", 15: "yellow"}


# ── 1. Load and filter annotations ─────────────────────────────────────────────

def load_aircraft_annotations() -> tuple[list, dict]:
    """Returns (flat list of aircraft records, dict keyed by image_id)."""
    with open(GEO) as f:
        data = json.load(f)

    records  = []
    by_image = defaultdict(list)

    for feat in data["features"]:
        p = feat["properties"]
        if p["type_id"] not in AIRCRAFT_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, p["bounds_imcoords"].split(","))
        rec = {
            "image_id"  : p["image_id"],
            "type_id"   : p["type_id"],
            "label"     : AIRCRAFT_CLASSES[p["type_id"]],
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "width_px"  : x2 - x1,
            "height_px" : y2 - y1,
            "area_px"   : (x2 - x1) * (y2 - y1),
        }
        records.append(rec)
        by_image[p["image_id"]].append(rec)

    print("── Annotation Counts ─────────────────────────────────────────")
    print(f"  Total aircraft annotations : {len(records):,}")
    print(f"  Images with aircraft       : {len(by_image)}")
    print()
    print("  Per-class breakdown:")
    for tid, label in AIRCRAFT_CLASSES.items():
        n = sum(1 for r in records if r["type_id"] == tid)
        print(f"    {label:<24} type_id={tid}  count={n:>4,}")
    print()

    return records, by_image


# ── 2. Class distribution plot ─────────────────────────────────────────────────

def plot_class_distribution(records: list) -> None:
    type_counts = Counter(r["label"] for r in records)
    labels      = list(type_counts.keys())
    values      = list(type_counts.values())
    colors      = [COLORS[tid] for tid in AIRCRAFT_CLASSES if AIRCRAFT_CLASSES[tid] in type_counts]
    total       = len(records)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ── Bar: class counts ──
    ax = axes[0]
    bars = ax.bar(labels, values, color=colors, edgecolor="white")
    ax.set_title("Aircraft Class Counts", fontweight="bold")
    ax.set_ylabel("Annotations")
    ax.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}\n({100*val/total:.1f}%)", ha="center", va="bottom", fontsize=9)

    # ── Histogram: bounding box width ──
    ax = axes[1]
    widths = [r["width_px"] for r in records]
    ax.hist(widths, bins=40, color="steelblue", edgecolor="white")
    ax.set_title("Bounding Box Width (px)", fontweight="bold")
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Count")
    ax.axvline(np.mean(widths), color="red", linestyle="--", label=f"mean={np.mean(widths):.0f}px")
    ax.legend()

    # ── Histogram: bounding box area ──
    ax = axes[2]
    areas = [r["area_px"] for r in records]
    ax.hist(areas, bins=40, color="darkorange", edgecolor="white")
    ax.set_title("Bounding Box Area (px²)", fontweight="bold")
    ax.set_xlabel("Area (pixels²)")
    ax.set_ylabel("Count")
    ax.axvline(np.mean(areas), color="red", linestyle="--", label=f"mean={np.mean(areas):.0f}px²")
    ax.legend()

    plt.suptitle("xView — Aircraft Subset Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    from pathlib import Path; Path("explore_data").mkdir(exist_ok=True)
    plt.savefig("explore_data/xview_distributions.png", dpi=120, bbox_inches="tight")
    print("  Saved: xview_distributions.png")
    plt.show()


# ── 3. Annotation quality ──────────────────────────────────────────────────────

def inspect_quality(records: list, by_image: dict) -> None:
    widths  = [r["width_px"]  for r in records]
    heights = [r["height_px"] for r in records]
    areas   = [r["area_px"]   for r in records]
    per_img = [len(v) for v in by_image.values()]

    print("── Bounding Box Sizes ────────────────────────────────────────")
    print(f"  Width  (px) — mean {np.mean(widths):.1f},  "
          f"min {np.min(widths)},  max {np.max(widths)}")
    print(f"  Height (px) — mean {np.mean(heights):.1f},  "
          f"min {np.min(heights)},  max {np.max(heights)}")
    print(f"  Area   (px²)— mean {np.mean(areas):.0f},  "
          f"min {np.min(areas)},  max {np.max(areas)}")
    print()

    # Tiny boxes — likely noise or labelling errors
    tiny = sum(1 for r in records if r["area_px"] < 100)
    print(f"  Tiny boxes (area < 100px²) : {tiny}  "
          f"({100*tiny/len(records):.1f}%)  ← consider filtering")
    print()

    print("── Annotations per Image ─────────────────────────────────────")
    print(f"  Min  : {min(per_img)}")
    print(f"  Max  : {max(per_img)}")
    print(f"  Mean : {np.mean(per_img):.1f}")
    print()

    # Note: xView has NO propulsion labels — that's a key difference from RarePlanes
    print("── Key Difference vs RarePlanes ──────────────────────────────")
    print("  xView annotations use pixel bounding boxes (no geo transform needed).")
    print("  xView has NO propulsion label — class is the object type (Fixed-wing etc).")
    print("  When combining with RarePlanes, xView provides extra chips but")
    print("  only class-level (not jet/propeller) supervision.")
    print()


# ── 4. Sample tile visualization ───────────────────────────────────────────────

def visualize_samples(by_image: dict, n: int = 4) -> None:
    # Pick n images with the most aircraft
    top = sorted(by_image.items(), key=lambda x: -len(x[1]))[:n]

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.flatten()

    for ax, (img_id, anns) in zip(axes, top):
        img_path = IMG_DIR / img_id
        if not img_path.exists():
            ax.set_title(f"{img_id} — not found")
            ax.axis("off")
            continue

        img = np.array(Image.open(img_path))

        # Crop a window around the aircraft centroid so aircraft are visible
        cx = int(np.mean([(r["x1"] + r["x2"]) / 2 for r in anns]))
        cy = int(np.mean([(r["y1"] + r["y2"]) / 2 for r in anns]))
        pad = 600
        rx1 = max(0, cx - pad);  ry1 = max(0, cy - pad)
        rx2 = min(img.shape[1], cx + pad);  ry2 = min(img.shape[0], cy + pad)
        crop = img[ry1:ry2, rx1:rx2]

        ax.imshow(crop)
        ax.set_title(f"{img_id}  —  {len(anns)} aircraft", fontweight="bold", fontsize=11)
        ax.axis("off")

        for r in anns:
            bx1, by1 = r["x1"] - rx1, r["y1"] - ry1
            bw, bh   = r["width_px"], r["height_px"]
            if 0 <= bx1 < crop.shape[1] and 0 <= by1 < crop.shape[0]:
                color = COLORS[r["type_id"]]
                rect  = patches.Rectangle((bx1, by1), bw, bh,
                                          linewidth=1.5, edgecolor=color, facecolor="none")
                ax.add_patch(rect)

    legend = [Line2D([0], [0], color=c, linewidth=2, label=AIRCRAFT_CLASSES[tid])
              for tid, c in COLORS.items()]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=11)
    plt.suptitle("xView — Aircraft Samples (cropped to aircraft region)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig("explore_data/xview_aircraft_samples.png", dpi=120, bbox_inches="tight")
    print("  Saved: xview_aircraft_samples.png")
    plt.show()


# ── 5. Summary ─────────────────────────────────────────────────────────────────

def print_summary(records: list, by_image: dict) -> None:
    print("=" * 60)
    print("xView AIRCRAFT SUBSET — SUMMARY")
    print("=" * 60)
    print(f"  Images with aircraft : {len(by_image)}")
    print(f"  Total annotations    : {len(records):,}")
    print()
    print("  Class breakdown:")
    for tid, label in AIRCRAFT_CLASSES.items():
        n = sum(1 for r in records if r["type_id"] == tid)
        print(f"    {label:<24}  {n:>4,}  ({100*n/len(records):.1f}%)")
    print()
    print("=" * 60)
    print("GOTCHAS")
    print("=" * 60)
    print("""
  1. PIXEL COORDS (ALREADY)
     bounds_imcoords = x1,y1,x2,y2 in pixel space. No affine
     transform needed — direct crop from the GeoTIFF.

  2. LARGE IMAGES
     xView GeoTIFFs are several thousand pixels wide. Cropping
     chips is fast but PIL needs enough RAM to open them.
     Open with PIL (not rasterio) for simplicity; use .crop().

  3. NO PROPULSION LABEL
     xView only tells you object type (Fixed-wing, Small Aircraft,
     etc.). When combining with RarePlanes, xView chips can only
     contribute domain diversity — not propulsion supervision —
     unless you map Fixed-wing/Cargo Plane → jet and leave
     Small Aircraft ambiguous.

  4. CLASS HEAVILY SKEWED
     Cargo Plane (13) dominates. Consider rebalancing or capping
     per-class sample count when combining datasets.

  5. TINY BOXES
     Some bounding boxes are < 100px² — likely annotation noise.
     Filter these before chip extraction.
""")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    records, by_image = load_aircraft_annotations()
    plot_class_distribution(records)
    inspect_quality(records, by_image)
    visualize_samples(by_image)
    print_summary(records, by_image)

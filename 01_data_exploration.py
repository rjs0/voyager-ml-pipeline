"""
RarePlanes — Step 1: Data Exploration
======================================
Understand folder structure, GeoJSON schema, class distributions,
image sizes, and annotation quality before building anything.

Run:
    python3 01_data_exploration.py

Dependencies: stdlib + numpy + Pillow + matplotlib (no torch needed here).
"""

import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ── Paths ──────────────────────────────────────────────────────────────────────

ROOT          = Path("/Users/rohansingh/voyager_home/rarePlanes")
TRAIN_GEO_DIR = ROOT / "train" / "geojson_aircraft_tiled"
TRAIN_IMG_DIR = ROOT / "train" / "PS-RGB_tiled"
TEST_GEO_DIR  = ROOT / "test"  / "geojson_aircraft_tiled"


# ── Helpers ────────────────────────────────────────────────────────────────────

def scene_id(path: Path) -> str:
    """Strip tile index to get the parent scene: loc_id + cat_id."""
    return re.sub(r"_tile_\d+$", "", path.stem)


def count_field(records: list, field: str) -> Counter:
    return Counter(r[field] for r in records)


# ── 1. Folder structure ────────────────────────────────────────────────────────

def inspect_structure() -> tuple[list, list, list]:
    train_geos = sorted(TRAIN_GEO_DIR.glob("*.geojson"))
    train_imgs = sorted(TRAIN_IMG_DIR.glob("*.png"))  # .aux.xml excluded by .png glob
    test_geos  = sorted(TEST_GEO_DIR.glob("*.geojson"))

    train_scenes = set(scene_id(p) for p in train_geos)

    print("── Folder Structure ──────────────────────────────────────────")
    print(f"  Train GeoJSON files : {len(train_geos):,}")
    print(f"  Train image  files  : {len(train_imgs):,}")
    print(f"  Test  GeoJSON files : {len(test_geos):,}")
    print(f"  Unique train scenes : {len(train_scenes)}")
    print(f"  Avg tiles/scene     : {len(train_geos)/max(len(train_scenes),1):.1f}")
    print()
    print("  Naming convention (first 3 files):")
    for p in train_geos[:3]:
        print(f"    {p.name}")
    print()

    return train_geos, train_imgs, test_geos


# ── 2. GeoJSON schema ──────────────────────────────────────────────────────────

def inspect_geojson(train_geos: list) -> None:
    sample_path = train_geos[0]
    with open(sample_path) as f:
        data = json.load(f)

    feat = data["features"][0]

    print("── GeoJSON Schema ────────────────────────────────────────────")
    print(f"  File            : {sample_path.name}")
    print(f"  CRS             : {data['crs']['properties']['name']}")
    print(f"  Features        : {len(data['features'])}")
    print(f"  Geometry type   : {feat['geometry']['type']}")
    print(f"  Vertices/polygon: {len(feat['geometry']['coordinates'][0])}")
    print(f"  Sample coord    : {feat['geometry']['coordinates'][0][0]}  ← lon/lat, NOT pixels")
    print()
    print("  Properties on first feature:")
    for k, v in feat["properties"].items():
        print(f"    {k:<24} {v}")
    print()


# ── 3. Aggregate all annotations ───────────────────────────────────────────────

def load_all_annotations(train_geos: list) -> tuple[list, list]:
    """Returns (all_records, plane_records) where each record is one aircraft."""
    records = []

    for geo_path in train_geos:
        with open(geo_path) as f:
            data = json.load(f)
        for feat in data["features"]:
            p      = feat["properties"]
            coords = feat["geometry"]["coordinates"][0]
            lons   = [c[0] for c in coords]
            lats   = [c[1] for c in coords]
            records.append({
                "file"              : geo_path.stem,
                "is_plane"          : p.get("is_plane", 1),
                "propulsion"        : p.get("propulsion"),
                "role"              : p.get("role"),
                "num_engines"       : p.get("num_engines"),
                "wing_type"         : p.get("wing_type"),
                "wing_position"     : p.get("wing_position"),
                "faa_wingspan_class": p.get("faa_wingspan_class"),
                "canards"           : p.get("canards"),
                "length_m"          : p.get("length"),
                "wingspan_m"        : p.get("wingspan"),
                "truncated"         : p.get("truncated", 0),
                "partial_dec"       : p.get("partialDec", 1.0),
                "public_train"      : p.get("Public_Train", 1),
                "lon_min": min(lons), "lon_max": max(lons),
                "lat_min": min(lats), "lat_max": max(lats),
            })

    planes = [r for r in records if r["is_plane"] == 1]

    print("── Annotation Counts ─────────────────────────────────────────")
    print(f"  Total features (all)    : {len(records):,}")
    print(f"  Aircraft (is_plane=1)   : {len(planes):,}")
    print(f"  Non-aircraft            : {len(records) - len(planes):,}")
    print()

    return records, planes


# ── 4. Class distributions ─────────────────────────────────────────────────────

def plot_distributions(planes: list) -> None:
    fields = ["propulsion", "role", "num_engines", "wing_type",
              "wing_position", "canards", "faa_wingspan_class"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    axes = axes.flatten()

    for ax, field in zip(axes, fields):
        c      = count_field(planes, field)
        labels = [str(k) for k in c.keys()]
        values = list(c.values())
        bars   = ax.bar(labels, values, color="steelblue", edgecolor="white")
        ax.set_title(field, fontweight="bold")
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=30)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2,
                    str(val), ha="center", va="bottom", fontsize=8)

    axes[-1].set_visible(False)
    plt.suptitle("RarePlanes Train — Attribute Distributions (is_plane=1)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    from pathlib import Path; Path("explore_data").mkdir(exist_ok=True)
    plt.savefig("explore_data/rareplane_exploration_distributions.png", dpi=120, bbox_inches="tight")
    print("  Saved: exploration_distributions.png")
    plt.show()

    print()
    print("── Propulsion (target label) ─────────────────────────────────")
    prop_counts = count_field(planes, "propulsion")
    total = len(planes)
    for k, v in sorted(prop_counts.items(), key=lambda x: -x[1]):
        print(f"  {str(k):<20} {v:>5,}  ({100*v/total:.1f}%)")
    print()


# ── 5. Annotation quality ──────────────────────────────────────────────────────

def inspect_quality(planes: list) -> None:
    truncated    = sum(1 for r in planes if r["truncated"] == 1)
    partial      = sum(1 for r in planes if r["partial_dec"] is not None and r["partial_dec"] < 1.0)
    not_public   = sum(1 for r in planes if r["public_train"] == 0)
    missing_prop = sum(1 for r in planes if r["propulsion"] is None)
    total        = len(planes)

    lengths   = [r["length_m"]   for r in planes if r["length_m"]   is not None]
    wingspans = [r["wingspan_m"] for r in planes if r["wingspan_m"] is not None]

    print("── Annotation Quality ────────────────────────────────────────")
    print(f"  Truncated (at tile edge)    : {truncated:,}  ({100*truncated/total:.1f}%)")
    print(f"  Partial  (partialDec < 1.0) : {partial:,}  ({100*partial/total:.1f}%)")
    print(f"  Public_Train=0 (held-out)   : {not_public:,}  ({100*not_public/total:.1f}%)")
    print(f"  Missing propulsion label    : {missing_prop:,}")
    print()
    print(f"  Length  (m) — mean {np.mean(lengths):.1f}, "
          f"min {np.min(lengths):.1f}, max {np.max(lengths):.1f}")
    print(f"  Wingspan (m)— mean {np.mean(wingspans):.1f}, "
          f"min {np.min(wingspans):.1f}, max {np.max(wingspans):.1f}")
    print()


# ── 6. Image inspection ────────────────────────────────────────────────────────

def inspect_images(train_imgs: list, n: int = 10) -> None:
    if not train_imgs:
        print("── Images ────────────────────────────────────────────────────")
        print("  No images found — still extracting? Run again after extraction.")
        print()
        return

    print("── Image Sizes ───────────────────────────────────────────────")
    sizes, modes = [], []
    for p in train_imgs[:n]:
        with Image.open(p) as im:
            sizes.append(im.size)
            modes.append(im.mode)
        print(f"  {p.name:<52}  {im.size[0]}×{im.size[1]}  {im.mode}")

    print(f"\n  Unique sizes : {set(sizes)}")
    print(f"  Unique modes : {set(modes)}")
    print()


# ── 7. Visualize one tile ──────────────────────────────────────────────────────

def visualize_tile(train_geos: list) -> None:
    # Find a tile with at least 2 aircraft
    busy_geo = next(
        (p for p in train_geos
         if len(json.loads(p.read_text())["features"]) >= 2),
        train_geos[0]
    )
    img_path = TRAIN_IMG_DIR / (busy_geo.stem + ".png")

    with open(busy_geo) as f:
        geo_data = json.load(f)

    print("── Sample Tile ───────────────────────────────────────────────")
    print(f"  GeoJSON : {busy_geo.name}")
    print(f"  Image   : {img_path.name}  exists={img_path.exists()}")
    print(f"  Aircraft: {len(geo_data['features'])}")

    if not img_path.exists():
        print("  Image not yet available — re-run after image extraction completes.")
        print()
        return

    img = np.array(Image.open(img_path))
    print(f"  Array   : shape={img.shape}  dtype={img.dtype}")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(img)
    ax.set_title(f"{busy_geo.stem}\n{len(geo_data['features'])} aircraft | "
                 f"no pixel boxes (geo coords require affine transform)", fontsize=9)
    ax.axis("off")

    print()
    for feat in geo_data["features"]:
        p      = feat["properties"]
        coords = feat["geometry"]["coordinates"][0]
        lons   = [c[0] for c in coords]
        lats   = [c[1] for c in coords]
        label  = f"{p.get('propulsion','?')} / {(p.get('role') or '?')[:20]}"
        print(f"  {label}")
        print(f"    lon [{min(lons):.6f} → {max(lons):.6f}]  "
              f"lat [{min(lats):.6f} → {max(lats):.6f}]")

    plt.tight_layout()
    plt.savefig("explore_data/rareplane_exploration_sample_tile.png", dpi=120, bbox_inches="tight")
    print("\n  Saved: exploration_sample_tile.png")
    plt.show()
    print()


# ── 8. Summary ─────────────────────────────────────────────────────────────────

def print_summary(train_geos, train_imgs, test_geos, planes) -> None:
    prop_counts  = count_field(planes, "propulsion")
    train_scenes = set(scene_id(p) for p in train_geos)

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Train tiles         : {len(train_imgs):,}")
    print(f"  Train GeoJSONs      : {len(train_geos):,}")
    print(f"  Unique scenes       : {len(train_scenes)}")
    print(f"  Total aircraft      : {len(planes):,}")
    print()
    print("  Propulsion (target label):")
    for k, v in sorted(prop_counts.items(), key=lambda x: -x[1]):
        print(f"    {str(k):<18} {v:>5,}  ({100*v/len(planes):.1f}%)")
    print()
    print("=" * 60)
    print("GOTCHAS")
    print("=" * 60)
    print("""
  1. GEO COORDS, NOT PIXELS
     Polygons are in WGS84 lon/lat. Chip extraction requires the
     affine geotransform from the .png.aux.xml sidecar to convert
     geo → pixel. Parse <GeoTransform> from the XML, or use rasterio.

  2. POLYGON, NOT BBOX
     Annotations are tight polygons (~4–6 vertices). Compute an
     axis-aligned bbox (min/max lon/lat) for rectangular crops.

  3. CLASS IMBALANCE
     Check propulsion split above — likely jet >> propeller.
     Use WeightedRandomSampler or pos_weight in BCEWithLogitsLoss.

  4. FILTER BEFORE TRAINING
     Exclude: truncated=1, partialDec < 1.0, Public_Train=0.

  5. AUX.XML FILES
     Every .png has a .png.aux.xml sidecar in the same folder.
     Already excluded above by globbing *.png specifically.
""")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_geos, train_imgs, test_geos = inspect_structure()
    inspect_geojson(train_geos)
    _, planes = load_all_annotations(train_geos)
    plot_distributions(planes)
    inspect_quality(planes)
    inspect_images(train_imgs)
    visualize_tile(train_geos)
    print_summary(train_geos, train_imgs, test_geos, planes)

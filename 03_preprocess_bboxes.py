"""
Step 2: Bounding Box Preprocessing
====================================
Converts both datasets to a unified manifest of pixel-space bounding boxes
with the final classification labels applied.

LABELS:
    0 = background  (implicit — images with no boxes)
    1 = large aircraft
    2 = small aircraft

RarePlanes mapping (faa_wingspan_class):
    1, 2      → 2 (small)
    4, 5, 6   → 1 (large)
    3         → dropped (ambiguous — medium class has no clear size signal)

xView mapping:
    type_id=13 Cargo Plane   → 1 (large)   HIGH CONFIDENCE
    type_id=12 Small Aircraft → 2 (small)   HIGH CONFIDENCE
    type_id=11 Fixed-wing     → dropped     (ambiguous size)
    type_id=15 Helicopter     → dropped     (no RarePlanes equivalent)

Output:
    aircraft_annotations/rareplanes_train_manifest.json  {image_path, x1,y1,x2,y2, label, source, ...}
    aircraft_annotations/rareplanes_test_manifest.json
    aircraft_annotations/xview_manifest.json

Run:
    python3 03_preprocess_bboxes.py
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image


# ── Paths ───────────────────────────────────────────────────────────────────────

RP_ROOT      = Path("/Users/rohansingh/voyager_home/rarePlanes")
RP_TRAIN_IMG = RP_ROOT / "train" / "PS-RGB_tiled"
RP_TRAIN_GEO = RP_ROOT / "train" / "geojson_aircraft_tiled"
RP_TEST_IMG  = RP_ROOT / "test"  / "PS-RGB_tiled"
RP_TEST_GEO  = RP_ROOT / "test"  / "geojson_aircraft_tiled"

XV_ROOT      = Path("/Users/rohansingh/voyager_home/xViewSet")
XV_GEO       = XV_ROOT / "xView_train.geojson"
XV_IMG_DIR   = XV_ROOT / "images"

OUT_DIR = Path("/Users/rohansingh/voyager_home/aircraft_annotations")
OUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = 512  # RarePlanes tiles are always 512×512


# ── RarePlanes: GeoTransform parser ────────────────────────────────────────────

def parse_geotransform(aux_xml_path: Path) -> tuple[float, ...] | None:
    """
    Parse the 6-element GDAL GeoTransform from a .png.aux.xml sidecar.

    GeoTransform = [origin_lon, px_width_deg, 0,
                    origin_lat, 0,            px_height_deg (negative)]

    Returns None if the sidecar is missing or malformed.
    """
    if not aux_xml_path.exists():
        return None
    tree = ET.parse(aux_xml_path)
    gt_elem = tree.find("GeoTransform")
    if gt_elem is None or not gt_elem.text:
        return None
    return tuple(float(v) for v in gt_elem.text.split(","))


def geo_to_pixel(lon: float, lat: float, gt: tuple) -> tuple[int, int]:
    """
    Convert a WGS84 lon/lat coordinate to pixel (col, row) using the
    affine GeoTransform from the sidecar.

    col = (lon - origin_lon) / px_width_deg
    row = (lat - origin_lat) / px_height_deg   (px_height_deg is negative)
    """
    col = (lon - gt[0]) / gt[1]
    row = (lat - gt[3]) / gt[5]
    return int(round(col)), int(round(row))


def polygon_to_pixel_bbox(coords: list, gt: tuple) -> tuple[int, int, int, int]:
    """
    Convert a list of [lon, lat] polygon vertices to an axis-aligned
    pixel bounding box [x1, y1, x2, y2].
    """
    pixel_pts = [geo_to_pixel(c[0], c[1], gt) for c in coords]
    cols = [p[0] for p in pixel_pts]
    rows = [p[1] for p in pixel_pts]
    return min(cols), min(rows), max(cols), max(rows)


def bbox_is_valid(x1: int, y1: int, x2: int, y2: int,
                  img_w: int = IMG_SIZE, img_h: int = IMG_SIZE,
                  min_size: int = 8) -> bool:
    """
    Reject bboxes that fall outside the image or are too small to be useful.
    min_size: minimum side length in pixels.
    """
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        return False
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return False
    return True


# ── RarePlanes: build manifest ─────────────────────────────────────────────────

def process_rareplanes(split: str) -> list[dict]:
    """
    Process one split ('train' or 'test') of RarePlanes.
    Returns list of record dicts with pixel bboxes.
    """
    img_dir = RP_TRAIN_IMG if split == "train" else RP_TEST_IMG
    geo_dir = RP_TRAIN_GEO if split == "train" else RP_TEST_GEO

    records       = []
    skipped_noaux = 0
    skipped_qual  = 0
    skipped_bbox  = 0
    skipped_prop  = 0

    geo_files = sorted(geo_dir.glob("*.geojson"))

    for geo_path in geo_files:
        img_path = img_dir / (geo_path.stem + ".png")
        aux_path = img_dir / (geo_path.stem + ".png.aux.xml")

        gt = parse_geotransform(aux_path)
        if gt is None:
            skipped_noaux += 1
            continue

        with open(geo_path) as f:
            data = json.load(f)

        for feat in data["features"]:
            p = feat["properties"]

            # Keep only unambiguously labelled, clean annotations
            if p.get("is_plane", 1) != 1:
                continue
            if p.get("truncated", 0) == 1:
                skipped_qual += 1
                continue
            if p.get("partialDec", 1.0) < 1.0:
                skipped_qual += 1
                continue

            # Map faa_wingspan_class → large/small label
            # Class 3 = narrowbody jets (737/A320 size) → counted as large
            wc = p.get("faa_wingspan_class")
            if wc in (1, 2):
                label = 2  # small
            elif wc in (3, 4, 5, 6):
                label = 1  # large
            else:
                skipped_prop += 1
                continue

            coords = feat["geometry"]["coordinates"][0]
            x1, y1, x2, y2 = polygon_to_pixel_bbox(coords, gt)

            # Clamp to image bounds before validation check
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(IMG_SIZE, x2); y2 = min(IMG_SIZE, y2)

            if not bbox_is_valid(x1, y1, x2, y2):
                skipped_bbox += 1
                continue

            records.append({
                "image_path"        : str(img_path),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "label"             : label,
                "faa_wingspan_class": wc,
                "propulsion"        : p.get("propulsion"),
                "role"              : p.get("role"),
                "num_engines"       : p.get("num_engines"),
                "source"            : f"rareplanes_{split}",
            })

    print(f"  RarePlanes {split}")
    print(f"    GeoJSON files       : {len(geo_files):,}")
    print(f"    Valid records       : {len(records):,}")
    print(f"    Skipped (no aux.xml): {skipped_noaux:,}")
    print(f"    Skipped (quality)   : {skipped_qual:,}")
    print(f"    Skipped (bbox OOB)  : {skipped_bbox:,}")
    print(f"    Skipped (propulsion): {skipped_prop:,}")
    print()

    return records


# ── xView: build manifest ──────────────────────────────────────────────────────

# Aircraft type_ids we keep. Fixed-wing (11) is intentionally dropped —
# too ambiguous to map to jet or propeller reliably.
XVIEW_KEEP = {
    12: "small_aircraft",   # → propeller (high confidence)
    13: "cargo_plane",      # → jet       (high confidence)
    # 11: fixed_wing — ambiguous, excluded
    # 15: helicopter — no RarePlanes equivalent, excluded
}

def process_xview() -> list[dict]:
    with open(XV_GEO) as f:
        data = json.load(f)

    records      = []
    skipped_cls  = 0
    skipped_img  = 0
    skipped_bbox = 0

    for feat in data["features"]:
        p = feat["properties"]

        if p["type_id"] not in XVIEW_KEEP:
            skipped_cls += 1
            continue

        img_path = XV_IMG_DIR / p["image_id"]
        if not img_path.exists():
            skipped_img += 1
            continue

        x1, y1, x2, y2 = map(int, p["bounds_imcoords"].split(","))

        # xView images are large GeoTIFFs — get actual size for bbox validation
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(img_w, x2); y2 = min(img_h, y2)

        if not bbox_is_valid(x1, y1, x2, y2, img_w=img_w, img_h=img_h):
            skipped_bbox += 1
            continue

        records.append({
            "image_path" : str(img_path),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "label"      : 1 if p["type_id"] == 13 else 2,  # cargo=large, small aircraft=small
            "xview_class": XVIEW_KEEP[p["type_id"]],
            "type_id"    : p["type_id"],
            "source"     : "xview",
        })

    print(f"  xView")
    print(f"    Total features      : {len(data['features']):,}")
    print(f"    Valid records       : {len(records):,}")
    print(f"    Skipped (class)     : {skipped_cls:,}")
    print(f"    Skipped (image MIA) : {skipped_img:,}")
    print(f"    Skipped (bbox OOB)  : {skipped_bbox:,}")
    print()

    return records


# ── Sanity check: verify a few RarePlanes bboxes look sensible ─────────────────

def sanity_check_rareplanes(records: list, n: int = 5) -> None:
    """
    Print bbox stats for a sample of RarePlanes records so you can eyeball
    whether the geo→pixel conversion produced reasonable numbers.
    """
    print("── Sanity check: RarePlanes bbox sample ─────────────────────")
    for r in records[:n]:
        w = r["x2"] - r["x1"]
        h = r["y2"] - r["y1"]
        print(f"  {Path(r['image_path']).name}  "
              f"bbox=({r['x1']},{r['y1']},{r['x2']},{r['y2']})  "
              f"size={w}×{h}px  {r['propulsion']}")
    print()

    widths  = [r["x2"] - r["x1"] for r in records]
    heights = [r["y2"] - r["y1"] for r in records]
    print(f"  Width  (px): mean={np.mean(widths):.1f}  "
          f"min={np.min(widths)}  max={np.max(widths)}")
    print(f"  Height (px): mean={np.mean(heights):.1f}  "
          f"min={np.min(heights)}  max={np.max(heights)}")
    print()


# ── Save manifests ─────────────────────────────────────────────────────────────

def save_manifest(records: list, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"  Saved {len(records):,} records → {path}")


# ── Main ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("BOUNDING BOX PREPROCESSING")
    print("=" * 60)
    print()

    # ── RarePlanes ──
    print("── RarePlanes ────────────────────────────────────────────────")
    rp_train = process_rareplanes("train")
    rp_test  = process_rareplanes("test")
    sanity_check_rareplanes(rp_train)
    save_manifest(rp_train, OUT_DIR / "rareplanes_train_manifest.json")
    save_manifest(rp_test,  OUT_DIR / "rareplanes_test_manifest.json")
    print()

    # ── xView ──
    print("── xView ─────────────────────────────────────────────────────")
    xv_records = process_xview()
    save_manifest(xv_records, OUT_DIR / "xview_manifest.json")
    print()

    # ── Combined summary ──
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_rp = rp_train + rp_test
    from collections import Counter
    LABEL_NAMES = {1: "large", 2: "small"}
    rp_labels = Counter(r["label"] for r in all_rp)
    xv_labels = Counter(r["label"] for r in xv_records)
    combined  = Counter(r["label"] for r in all_rp + xv_records)

    print(f"  RarePlanes train : {len(rp_train):,} aircraft")
    print(f"  RarePlanes test  : {len(rp_test):,} aircraft")
    print(f"  xView            : {len(xv_records):,} aircraft")
    print()
    print("  RarePlanes label split:")
    for k, v in sorted(rp_labels.items()):
        print(f"    {LABEL_NAMES[k]:<8} (label={k})  {v:>6,}")
    print()
    print("  xView label split:")
    for k, v in sorted(xv_labels.items()):
        print(f"    {LABEL_NAMES[k]:<8} (label={k})  {v:>6,}")
    print()
    print("  Combined (train) label split:")
    for k, v in sorted(combined.items()):
        total_combined = sum(combined.values())
        print(f"    {LABEL_NAMES[k]:<8} (label={k})  {v:>6,}  ({100*v/total_combined:.1f}%)")
    print()
    print("  Manifests saved to: aircraft_annotations/")
    print("  Next step: apply classification label mapping and extract chips.")

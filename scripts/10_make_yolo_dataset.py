#!/usr/bin/env python
"""Phase 1: convert packet component boxes into a YOLO-format single-class dataset.

Reads existing boxes from data_build/crops.csv (or falls back to src/localize.py
for any packet image missing from crops.csv) and reuses the frozen packet-level
splits in data_build/splits.json:
    test  = fold 0 (frozen test packets)
    val   = cv_fold == --val-fold (default 0 -> fold 1)
    train = remaining CV folds

Outputs under --out (default data_build/yolo):
    images/{train,val,test}/<packet>.jpg   (EXIF-transposed RGB)
    labels/{train,val,test}/<packet>.txt   (class 0 'component', normalised xywh)
    classes.txt                            (for Label Studio / Roboflow import)
    dataset.yaml                           (for Ultralytics YOLO)

Run from the repo root:
    python scripts/10_make_yolo_dataset.py
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.localize import grid_components, solid_background_present  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def find_image(images_dir: Path, packet: str) -> Path:
    """Locate the original image file for a packet stem."""
    for ext in IMG_EXT:
        cand = images_dir / f"{packet}{ext}"
        if cand.exists():
            return cand
        cand_upper = images_dir / f"{packet}{ext.upper()}"
        if cand_upper.exists():
            return cand_upper
    matches = [p for p in images_dir.iterdir() if p.stem == packet and p.suffix.lower() in IMG_EXT]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No image found for packet '{packet}' in {images_dir}")


def boxes_from_crops_df(df: pd.DataFrame) -> Dict[str, List[Tuple[float, float, float, float]]]:
    """Extract normalised 0-1000 [x1, y1, x2, y2] boxes per packet from crops.csv."""
    required = {"packet", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
    if not required.issubset(df.columns):
        return {}
    out: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for pkt, g in df.groupby("packet", sort=False):
        out[str(pkt)] = [
            (float(r["bbox_x1"]), float(r["bbox_y1"]), float(r["bbox_x2"]), float(r["bbox_y2"]))
            for _, r in g.iterrows()
        ]
    return out


def to_yolo_line(box_1000: Tuple[float, float, float, float]) -> str:
    """Convert [x1, y1, x2, y2] in 0-1000 coords to YOLO '0 xc yc w h' in [0, 1]."""
    x1, y1, x2, y2 = [max(0.0, min(1000.0, v)) for v in box_1000]
    xc = ((x1 + x2) * 0.5) / 1000.0
    yc = ((y1 + y2) * 0.5) / 1000.0
    w = max(0.0, (x2 - x1) / 1000.0)
    h = max(0.0, (y2 - y1) / 1000.0)
    return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def split_name(fold: int, val_fold: int) -> str:
    """Map fold index from splits.json (0=test, 1..K=cv) to train/val/test."""
    if fold == 0:
        return "test"
    if fold == val_fold + 1:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", default="images", help="Directory with original packet photos")
    ap.add_argument("--crops", default="data_build/crops.csv", help="CSV with bbox_x1..bbox_y2")
    ap.add_argument("--splits", default="data_build/splits.json", help="Frozen packet->fold mapping")
    ap.add_argument("--val-fold", type=int, default=0, help="CV fold (0-4) to hold out as YOLO val")
    ap.add_argument("--out", default="data_build/yolo", help="Output YOLO dataset directory")
    args = ap.parse_args()

    images_dir = ROOT / args.images
    crops_path = ROOT / args.crops
    splits_path = ROOT / args.splits
    out_dir = ROOT / args.out

    if not splits_path.exists():
        sys.exit(f"Missing {splits_path}. Never regenerate splits.json; check repo state.")
    fold_of: Dict[str, int] = json.loads(splits_path.read_text(encoding="utf-8"))

    box_map: Dict[str, List[Tuple[float, float, float, float]]] = {}
    if crops_path.exists():
        box_map = boxes_from_crops_df(pd.read_csv(crops_path))

    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts = {"train": {"packets": 0, "boxes": 0}, "val": {"packets": 0, "boxes": 0}, "test": {"packets": 0, "boxes": 0}}
    fallback_packets: List[str] = []

    for pkt, fold in sorted(fold_of.items()):
        sp = split_name(int(fold), args.val_fold)
        img_path = find_image(images_dir, pkt)
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")

        boxes = box_map.get(pkt)
        if not boxes:
            table = solid_background_present(img)
            comps, _ = grid_components(img, 2, 5, 0.72, split="mid", col_overlap=0.08, reject_solid=table)
            boxes = [tuple(float(v) for v in c["bbox"]) for c in comps]
            fallback_packets.append(pkt)

        dst_img = out_dir / "images" / sp / f"{pkt}.jpg"
        dst_lbl = out_dir / "labels" / sp / f"{pkt}.txt"
        img.save(dst_img, format="JPEG", quality=95)
        dst_lbl.write_text("\n".join(to_yolo_line(b) for b in boxes) + "\n", encoding="utf-8")

        counts[sp]["packets"] += 1
        counts[sp]["boxes"] += len(boxes)

    # classes.txt for Label Studio / Roboflow import
    (out_dir / "classes.txt").write_text("component\n", encoding="utf-8")

    # dataset.yaml for Ultralytics YOLO
    dataset_yaml = {
        "path": str(out_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "component"},
    }
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    print(f"YOLO dataset written to {out_dir}")
    if fallback_packets:
        print(f"Re-localised {len(fallback_packets)} packet(s) missing from crops.csv: {fallback_packets}")
    for sp in ("train", "val", "test"):
        p, b = counts[sp]["packets"], counts[sp]["boxes"]
        print(f"  {sp:5s}: {p:2d} packets, {b:3d} boxes ({b / max(p, 1):.1f} boxes/packet)")


if __name__ == "__main__":
    main()

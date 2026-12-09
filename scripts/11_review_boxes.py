#!/usr/bin/env python
"""Phase 1: visually review YOLO boxes and flag suspicious pseudo-labels.

Reads data_build/yolo/{images,labels}/{train,val,test} and checks every box for:
  1. Extreme aspect ratio compared to the dataset median.
  2. High overlap (>30% of smaller box area) with a neighbouring box.
  3. Box centre far from any yellow-belt pixels (via src/localize.belt_mask).

Saves contact sheets and a flagged-box report to data_build/yolo_review/.

Run from the repo root:
    python scripts/11_review_boxes.py
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.localize import belt_mask, solid_background_present  # noqa: E402


def load_font(size: int) -> ImageFont.ImageFont:
    """Load a readable TrueType font with fallback to default."""
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def parse_yolo_labels(lbl_path: Path, img_w: int, img_h: int) -> List[Dict]:
    """Parse YOLO normalised xywh lines into pixel boxes and metadata."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    for idx, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines()):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - w * 0.5) * img_w
        y1 = (yc - h * 0.5) * img_h
        x2 = (xc + w * 0.5) * img_w
        y2 = (yc + h * 0.5) * img_h
        bw_px = max(x2 - x1, 1e-6)
        bh_px = max(y2 - y1, 1e-6)
        boxes.append({
            "idx": idx,
            "cls": cls_id,
            "xc": xc,
            "yc": yc,
            "w": w,
            "h": h,
            "px": (x1, y1, x2, y2),
            "ar": bw_px / bh_px,
            "area": bw_px * bh_px,
            "flags": [],
        })
    return boxes


def overlap_fraction(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Intersection area divided by min(area_a, area_b)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    ab = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / min(aa, ab)


def render_packet_thumb(img: Image.Image, boxes: List[Dict], title: str, max_side: int = 720) -> Image.Image:
    """Draw YOLO boxes on a thumbnail copy of the packet image."""
    scale = min(1.0, max_side / max(img.size))
    thumb = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(thumb)
    font = load_font(max(13, thumb.height // 45))

    for b in boxes:
        x1, y1, x2, y2 = [v * scale for v in b["px"]]
        flagged = bool(b["flags"])
        col = "#ff3b30" if flagged else "#28cd41"
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3 if flagged else 2)
        lbl = f"#{b['idx']}" + (" !" if flagged else "")
        tb = draw.textbbox((x1 + 3, y1 + 2), lbl, font=font)
        draw.rectangle(tb, fill=col)
        draw.text((x1 + 3, y1 + 2), lbl, fill="white", font=font)

    # Top title bar
    bar_h = max(24, thumb.height // 22)
    out = Image.new("RGB", (thumb.width, thumb.height + bar_h), (24, 24, 28))
    out.paste(thumb, (0, bar_h))
    od = ImageDraw.Draw(out)
    has_flag = any(b["flags"] for b in boxes)
    od.text((8, 4), title, fill="#ff6b6b" if has_flag else "#eef1f4", font=load_font(15))
    return out


def save_contact_sheets(thumbs: List[Image.Image], out_dir: Path, prefix: str, cols: int = 3, rows: int = 2) -> List[Path]:
    """Tile thumbnails into contact sheets and save as JPEGs."""
    if not thumbs:
        return []
    per_sheet = cols * rows
    cw = max(t.width for t in thumbs)
    ch = max(t.height for t in thumbs)
    saved = []
    for s_idx in range(0, len(thumbs), per_sheet):
        chunk = thumbs[s_idx:s_idx + per_sheet]
        r_count = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cw, r_count * ch), (18, 18, 22))
        for i, t in enumerate(chunk):
            x = (i % cols) * cw
            y = (i // cols) * ch
            sheet.paste(t, (x, y))
        fp = out_dir / f"{prefix}_sheet_{s_idx // per_sheet + 1:02d}.jpg"
        sheet.save(fp, quality=90)
        saved.append(fp)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--yolo", default="data_build/yolo", help="YOLO dataset directory")
    ap.add_argument("--labels", default="labels", help="Labels subfolder inside --yolo (e.g. labels or labels_proposed)")
    ap.add_argument("--out", default="data_build/yolo_review", help="Output review directory")
    ap.add_argument("--overlap-thr", type=float, default=0.30, help="Flag neighbour overlap above this fraction")
    ap.add_argument("--ar-low-frac", type=float, default=0.60, help="Flag aspect ratio < frac * median")
    ap.add_argument("--ar-high-frac", type=float, default=1.50, help="Flag aspect ratio > frac * median")
    ap.add_argument("--belt-dist-frac", type=float, default=0.35,
                    help="Flag if centre distance to nearest yellow pixel > frac * min(box_w, box_h)")
    ap.add_argument("--blob-offset-frac", type=float, default=0.45,
                    help="Flag if box centre distance to local component-blob centroid > frac * min(box_w, box_h)")
    args = ap.parse_args()

    yolo_dir = ROOT / args.yolo
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    all_ars = []

    for sp in ("train", "val", "test"):
        img_dir = yolo_dir / "images" / sp
        lbl_dir = yolo_dir / args.labels / sp
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            with Image.open(img_path) as im:
                w, h = im.size
            boxes = parse_yolo_labels(lbl_dir / f"{img_path.stem}.txt", w, h)
            all_ars.extend(b["ar"] for b in boxes)
            records.append({"split": sp, "packet": img_path.stem, "img_path": img_path, "w": w, "h": h, "boxes": boxes})

    if not records:
        sys.exit(f"No images found in {yolo_dir}/images/")

    med_ar = float(np.median(all_ars)) if all_ars else 2.0
    ar_lo = args.ar_low_frac * med_ar
    ar_hi = args.ar_high_frac * med_ar

    flagged_rows = []
    split_thumbs: Dict[str, List[Image.Image]] = {"train": [], "val": [], "test": []}
    flagged_thumbs: List[Image.Image] = []

    for rec in records:
        img = Image.open(rec["img_path"]).convert("RGB")
        table = solid_background_present(img)
        mask = belt_mask(img, max_side=1000, reject_solid=table)
        mh, mw = mask.shape
        # Distance from any pixel to nearest True pixel in mask
        dist_map = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)

        boxes = rec["boxes"]
        for i, b in enumerate(boxes):
            # 1. Extreme aspect ratio
            if b["ar"] < ar_lo or b["ar"] > ar_hi:
                b["flags"].append(f"extreme_ar={b['ar']:.2f} (med={med_ar:.2f})")

            # 2. Neighbour overlap > threshold
            max_ov = 0.0
            ov_idx = -1
            for j, nb in enumerate(boxes):
                if i == j:
                    continue
                ov = overlap_fraction(b["px"], nb["px"])
                if ov > max_ov:
                    max_ov = ov
                    ov_idx = j
            if max_ov > args.overlap_thr:
                b["flags"].append(f"overlap={max_ov:.2f}_with_#{ov_idx}")

            # 3. Centre far from yellow-belt pixels
            cx_m = min(mw - 1, max(0, round(b["xc"] * mw)))
            cy_m = min(mh - 1, max(0, round(b["yc"] * mh)))
            dist_px = float(dist_map[cy_m, cx_m])
            min_dim_m = max(1.0, min(b["w"] * mw, b["h"] * mh))
            if dist_px > args.belt_dist_frac * min_dim_m:
                b["flags"].append(f"far_from_belt={dist_px / min_dim_m:.2f}x")

            # 4. Box centre far from local component-blob centroid
            mx1 = max(0, int((b["xc"] - b["w"] * 0.5) * mw))
            my1 = max(0, int((b["yc"] - b["h"] * 0.5) * mh))
            mx2 = min(mw, int((b["xc"] + b["w"] * 0.5) * mw))
            my2 = min(mh, int((b["yc"] + b["h"] * 0.5) * mh))
            sub = mask[my1:my2, mx1:mx2]
            if sub.sum() > 0:
                ys, xs = np.nonzero(sub)
                blob_cx = mx1 + float(xs.mean())
                blob_cy = my1 + float(ys.mean())
                offset_px = float(np.hypot(b["xc"] * mw - blob_cx, b["yc"] * mh - blob_cy))
                if offset_px > args.blob_offset_frac * min_dim_m:
                    b["flags"].append(f"off_centre_blob={offset_px / min_dim_m:.2f}x")

            if b["flags"]:
                flagged_rows.append({
                    "split": rec["split"],
                    "packet": rec["packet"],
                    "box_idx": b["idx"],
                    "aspect_ratio": round(b["ar"], 3),
                    "reasons": "; ".join(b["flags"]),
                })

        n_flag = sum(1 for b in boxes if b["flags"])
        title = f"[{rec['split']}] {rec['packet']} ({len(boxes)} boxes" + (f", {n_flag} flagged)" if n_flag else ")")
        thumb = render_packet_thumb(img, boxes, title)
        split_thumbs[rec["split"]].append(thumb)
        if n_flag > 0:
            flagged_thumbs.append(thumb)

    saved_sheets = []
    for sp in ("train", "val", "test"):
        saved_sheets.extend(save_contact_sheets(split_thumbs[sp], out_dir, sp))
    if flagged_thumbs:
        saved_sheets.extend(save_contact_sheets(flagged_thumbs, out_dir, "flagged"))

    flagged_df = pd.DataFrame(flagged_rows)
    flagged_csv = out_dir / "flagged_boxes.csv"
    flagged_df.to_csv(flagged_csv, index=False)

    summary = {
        "total_packets": len(records),
        "total_boxes": sum(len(r["boxes"]) for r in records),
        "median_aspect_ratio": round(med_ar, 3),
        "ar_bounds": [round(ar_lo, 3), round(ar_hi, 3)],
        "overlap_threshold": args.overlap_thr,
        "flagged_boxes_count": len(flagged_rows),
        "flagged_packets_count": len(flagged_thumbs),
        "sheets_written": [p.name for p in saved_sheets],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Reviewed {summary['total_packets']} packets, {summary['total_boxes']} boxes (median AR={med_ar:.2f}, bounds=[{ar_lo:.2f}, {ar_hi:.2f}]).")
    print(f"Flagged {summary['flagged_boxes_count']} box(es) across {summary['flagged_packets_count']} packet(s) -> {flagged_csv}")
    if not flagged_df.empty:
        print("\nFlagged boxes:")
        print(flagged_df.to_string(index=False))
    print(f"\nSaved {len(saved_sheets)} contact sheet(s) in {out_dir}")


if __name__ == "__main__":
    main()

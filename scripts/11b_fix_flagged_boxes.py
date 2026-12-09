#!/usr/bin/env python
"""Fix the 8 flagged packets using per-belt connected-component localisation.

Does NOT overwrite data_build/yolo/labels/ directly; writes proposed labels to
data_build/yolo/labels_proposed/ and renders Before/After comparison images to
data_build/yolo_review/before_after/ for visual confirmation.

Run from the repo root:
    python scripts/11b_fix_flagged_boxes.py
"""
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.belt_localize import localize_per_belt  # noqa: E402


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def to_yolo_line(box_1000: Tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = [max(0.0, min(1000.0, v)) for v in box_1000]
    xc = ((x1 + x2) * 0.5) / 1000.0
    yc = ((y1 + y2) * 0.5) / 1000.0
    w = max(0.0, (x2 - x1) / 1000.0)
    h = max(0.0, (y2 - y1) / 1000.0)
    return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def draw_boxes(img: Image.Image, yolo_lines: List[str], color: str, header: str, max_side: int = 800) -> Image.Image:
    scale = min(1.0, max_side / max(img.size))
    out = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(out)
    font = load_font(max(13, out.height // 45))
    for i, ln in enumerate(yolo_lines):
        _, xc, yc, w, h = map(float, ln.split())
        x1 = (xc - w * 0.5) * out.width
        y1 = (yc - h * 0.5) * out.height
        x2 = (xc + w * 0.5) * out.width
        y2 = (yc + h * 0.5) * out.height
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        lbl = f"#{i}"
        tb = draw.textbbox((x1 + 3, y1 + 2), lbl, font=font)
        draw.rectangle(tb, fill=color)
        draw.text((x1 + 3, y1 + 2), lbl, fill="white", font=font)

    bar_h = 30
    canvas = Image.new("RGB", (out.width, out.height + bar_h), (24, 24, 28))
    canvas.paste(out, (0, bar_h))
    cd = ImageDraw.Draw(canvas)
    cd.text((8, 6), header, fill=color, font=load_font(16))
    return canvas


def main() -> None:
    yolo_dir = ROOT / "data_build" / "yolo"
    flagged_csv = ROOT / "data_build" / "yolo_review" / "flagged_boxes.csv"
    if not flagged_csv.exists():
        sys.exit(f"Missing {flagged_csv}. Run scripts/11_review_boxes.py first.")

    flagged_df = pd.read_csv(flagged_csv)
    flagged_pkts = flagged_df[["split", "packet"]].drop_duplicates()

    # Mirror existing labels to labels_proposed/ (leaving labels/ untouched)
    prop_dir = yolo_dir / "labels_proposed"
    if prop_dir.exists():
        shutil.rmtree(prop_dir)
    shutil.copytree(yolo_dir / "labels", prop_dir)

    ba_dir = ROOT / "data_build" / "yolo_review" / "before_after"
    ba_dir.mkdir(parents=True, exist_ok=True)

    bad_packets: List[str] = []
    for _, row in flagged_pkts.iterrows():
        sp, pkt = str(row["split"]), str(row["packet"])
        img_path = yolo_dir / "images" / sp / f"{pkt}.jpg"
        old_lbl_path = yolo_dir / "labels" / sp / f"{pkt}.txt"
        prop_lbl_path = prop_dir / sp / f"{pkt}.txt"

        img = Image.open(img_path).convert("RGB")
        old_lines = old_lbl_path.read_text(encoding="utf-8").splitlines()

        comps, info = localize_per_belt(img)
        new_lines = [to_yolo_line(tuple(float(v) for v in c["bbox"])) for c in comps]
        prop_lbl_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        before_im = draw_boxes(img, old_lines, "#ff3b30", f"BEFORE [{sp}] {pkt} ({len(old_lines)} boxes)")
        after_im = draw_boxes(img, new_lines, "#28cd41", f"AFTER  [{sp}] {pkt} ({len(new_lines)} boxes)")

        comb = Image.new("RGB", (before_im.width + after_im.width, max(before_im.height, after_im.height)), (18, 18, 22))
        comb.paste(before_im, (0, 0))
        comb.paste(after_im, (before_im.width, 0))
        comb.save(ba_dir / f"{sp}_{pkt}_before_after.jpg", quality=90)

        if len(new_lines) != 10:
            bad_packets.append(f"{sp}/{pkt} (got {len(new_lines)} boxes)")

    print(f"Proposed labels written to {prop_dir} (original {yolo_dir / 'labels'} untouched).")
    print(f"Rendered {len(flagged_pkts)} before/after comparison image(s) to {ba_dir}.")
    if bad_packets:
        print("Packets needing manual correction:", bad_packets)
    else:
        print("All 8 packets produced exactly 10 boxes.")


if __name__ == "__main__":
    main()

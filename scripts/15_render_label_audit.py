#!/usr/bin/env python
"""Label audit, part 1-3: render image-only review material (no model predictions).

Produces, under --out (default data_build/label_audit):
    1. five packet overviews: full packet with all 10 dataset_fixed boxes
       (each box labelled RrCc + count, count-0 highlighted) beside a 5x2
       crop table in row/column order;
    2. contact sheets of EVERY crop labelled 1, 2, 3 and 5, grouped by label;
    3. one contact sheet of 50 random label-4 crops (seed 0).

The script only renders images; it never changes labels or runs inference.

Run from the repo root:
    python scripts/15_render_label_audit.py
"""
import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The five packets whose dataset_fixed count-0 label is being reviewed.
ZERO_PACKETS = [
    ("110712_36FC", 1, 2),
    ("110735_C425", 2, 2),
    ("110846_420C", 5, 2),
    ("110908_87B1", 5, 1),
    ("111055_88F7", 1, 1),
]


def load_font(size: int) -> ImageFont.ImageFont:
    """Load a readable TrueType font with a default fallback."""
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


_IMG_CACHE: Dict[str, Image.Image] = {}


def crop_path(row: pd.Series) -> Path:
    """Return the generated crop image path for a dataset_fixed row.

    `crop_path` in the CSV is relative to data_build/ (e.g. 'crops/...png').
    NOTE: those PNGs are STALE for the 8 re-boxed packets; this function is kept
    only for reference. Tiles are rendered from the YOLO image + CSV bbox.
    """
    return ROOT / "data_build" / str(row["crop_path"])


def crop_from_bbox(row: pd.Series) -> Image.Image:
    """Crop the EXIF-transposed packet image at the dataset_fixed bbox (0-1000)."""
    key = str(row["packet"])
    if key not in _IMG_CACHE:
        _IMG_CACHE[key] = Image.open(packet_image(row)).convert("RGB")
    im = _IMG_CACHE[key]
    x1 = int(round(im.width * float(row["bbox_x1"]) / 1000.0))
    y1 = int(round(im.height * float(row["bbox_y1"]) / 1000.0))
    x2 = int(round(im.width * float(row["bbox_x2"]) / 1000.0))
    y2 = int(round(im.height * float(row["bbox_y2"]) / 1000.0))
    return im.crop((x1, y1, x2, y2))


def packet_image(row: pd.Series) -> Path:
    """Return the EXIF-transposed packet image used for the YOLO boxes.

    dataset_fixed.csv's `split` is 'cv'/'test'; the YOLO dataset uses
    train/val/test. `fold` is 0 for test, 1 for YOLO val, 2..5 for YOLO train
    (see scripts/10_make_yolo_dataset.py).
    """
    fold = int(row["fold"])
    folder = "test" if fold == 0 else ("val" if fold == 1 else "train")
    return ROOT / "data_build/yolo/images" / folder / f"{row['packet']}.jpg"


def render_crop_tile(row: pd.Series, size: Tuple[int, int], highlight: bool = False) -> Image.Image:
    """Render one labelled crop tile: image plus caption 'packet RrCc label=N'."""
    tw, th = size
    cap_h = 34
    tile = Image.new("RGB", (tw, th + cap_h), (245, 245, 245))
    thumb = crop_from_bbox(row).resize((tw, th), Image.Resampling.LANCZOS)
    tile.paste(thumb, (0, 0))

    short = str(row["packet"]).replace("PKT_20261027_", "")
    text = f"{short} R{int(row['row'])}C{int(row['col'])}  label={int(row['strand_count'])}"
    d = ImageDraw.Draw(tile)
    d.rectangle([0, th, tw, th + cap_h], fill="#ffd9d9" if highlight else "#20242b")
    d.text((5, th + 7), text, fill="#8b0000" if highlight else "white", font=load_font(15))
    if highlight:
        d.rectangle([0, 0, tw - 1, th + cap_h - 1], outline="#e00", width=4)
    return tile


def render_packet_overview(df: pd.DataFrame, packet_suffix: str, zero_rc: Tuple[int, int],
                           out_dir: Path) -> Path:
    """Render one packet: boxed full image + 5x2 crop table, count-0 highlighted."""
    pkt = f"PKT_20261027_{packet_suffix}"
    rows = df[df["packet"] == pkt].sort_values(["row", "col"])
    if len(rows) != 10:
        raise ValueError(f"{pkt}: expected 10 crops, got {len(rows)}")

    img_path = packet_image(rows.iloc[0])
    with Image.open(img_path) as im:
        packet = im.convert("RGB")
    pw = 720
    ph = round(packet.height * pw / packet.width)
    packet = packet.resize((pw, ph), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(packet)
    for _, r in rows.iterrows():
        x1, y1 = pw * float(r["bbox_x1"]) / 1000.0, ph * float(r["bbox_y1"]) / 1000.0
        x2, y2 = pw * float(r["bbox_x2"]) / 1000.0, ph * float(r["bbox_y2"]) / 1000.0
        is_zero = (int(r["row"]), int(r["col"])) == zero_rc
        col = "#ff2020" if is_zero else "#28c8ff"
        d.rectangle([x1, y1, x2, y2], outline=col, width=5 if is_zero else 2)
        label = f"R{int(r['row'])}C{int(r['col'])} n={int(r['strand_count'])}"
        d.rectangle([x1, y1 - 18, x1 + 8 * len(label), y1], fill=col)
        d.text((x1 + 2, y1 - 17), label, fill="white", font=load_font(12))

    # 5x2 crop table in row/column order, same geometry as the physical grid.
    tw, th = 300, 167
    table = Image.new("RGB", (tw * 2, th * 5 + 40), (18, 18, 22))
    td = ImageDraw.Draw(table)
    td.text((8, 8), f"{pkt} | highlighted = R{zero_rc[0]}C{zero_rc[1]} count=0",
            fill="#ff8a8a", font=load_font(17))
    for _, r in rows.iterrows():
        tile = render_crop_tile(r, (tw, th), highlight=(int(r["row"]), int(r["col"])) == zero_rc)
        x = (int(r["col"]) - 1) * tw
        y = 40 + (int(r["row"]) - 1) * th
        table.paste(tile, (x, y))

    header_h = 30
    total_w = pw + table.width
    total_h = max(ph, table.height) + header_h
    out = Image.new("RGB", (total_w, total_h), (16, 16, 20))
    d = ImageDraw.Draw(out)
    d.text((8, 6), f"LABEL AUDIT: {pkt} (left: boxes from dataset_fixed.csv | right: crops by row/col)",
           fill="#eef1f4", font=load_font(18))
    out.paste(packet, (0, header_h))
    out.paste(table, (pw, header_h))
    fp = out_dir / f"overview_{packet_suffix}.jpg"
    out.save(fp, quality=92)
    return fp


def render_group_sheets(df: pd.DataFrame, count: int, out_dir: Path,
                        cols: int = 3, per_sheet: int = 12, sample: int = None,
                        seed: int = 0) -> List[Path]:
    """Render contact sheets for all crops of one label (or a fixed random sample)."""
    grp = df[df["strand_count"] == count].copy()
    grp = grp.sort_values(["packet", "row", "col"])
    if sample is not None:
        grp = grp.sample(n=min(sample, len(grp)), random_state=seed).sort_values(["packet", "row", "col"])
    tw, th = 320, 178
    saved = []
    for s_idx in range(0, len(grp), per_sheet):
        chunk = grp.iloc[s_idx:s_idx + per_sheet]
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, 34 + rows_n * (th + 34)), (18, 18, 22))
        d = ImageDraw.Draw(sheet)
        kind = f"sample {len(grp)} (seed {seed})" if sample else f"all {len(grp)}"
        d.text((8, 8), f"LABEL {count}: {kind} | sheet {s_idx // per_sheet + 1}",
               fill="#eef1f4", font=load_font(18))
        for i, (_, r) in enumerate(chunk.iterrows()):
            tile = render_crop_tile(r, (tw, th))
            x = (i % cols) * tw
            y = 34 + (i // cols) * (th + 34)
            sheet.paste(tile, (x, y))
        fp = out_dir / f"label{count}_sheet_{s_idx // per_sheet + 1:02d}.jpg"
        sheet.save(fp, quality=92)
        saved.append(fp)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", default="data_build/dataset_fixed.csv")
    ap.add_argument("--out", default="data_build/label_audit")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / args.csv)

    for suffix, r, c in ZERO_PACKETS:
        fp = render_packet_overview(df, suffix, (r, c), out_dir)
        print(f"wrote {fp.relative_to(ROOT)}")

    for count in (1, 2, 3, 5):
        sheets = render_group_sheets(df, count, out_dir)
        print(f"label {count}: {len(sheets)} sheet(s) -> {out_dir.relative_to(ROOT)}")

    sheets = render_group_sheets(df, 4, out_dir, cols=5, per_sheet=50, sample=50, seed=0)
    print(f"label 4 sample of 50 (seed 0): {len(sheets)} sheet(s)")


if __name__ == "__main__":
    main()

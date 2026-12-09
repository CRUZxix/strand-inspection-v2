#!/usr/bin/env python
"""Render one review image per proposed label correction + a single overview sheet.

For each row of data_build/label_corrections_proposed.csv, shows (left to right):
    target crop (built from the corrected bbox on the EXIF-transposed YOLO image),
    a reference crop with the CURRENT label, a reference crop with the PROPOSED label.
All crops are drawn at the same size (2x the audit contact-sheet tile size).
The frozen-test correction is rendered first.

Run from the repo root:
    python scripts/16_render_correction_reviews.py
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# Curated, visually verified examples (packet suffix, row, col) per label.
REFERENCES: Dict[int, List[Tuple[str, int, int]]] = {
    # No genuine count-0 example exists: all 5 labelled-0 crops are themselves
    # proposed corrections. These are used only as "currently labelled 0" refs.
    0: [("110735_C425", 2, 2), ("110846_420C", 5, 2), ("110908_87B1", 5, 1)],
    1: [("110153_0DD0", 2, 2), ("110358_7217", 5, 2)],
    2: [("105611_8086", 1, 2), ("130941_4DA4", 4, 2)],
    3: [("104818_D90F", 1, 2)],
    4: [("104437_B734", 1, 2), ("105404_FEE6", 2, 2)],
}

TILE_W, TILE_H = 640, 356  # 2x the 320x178 audit tile
CAP_H = 74
IMG_CACHE: Dict[str, Image.Image] = {}


def load_font(size: int) -> ImageFont.ImageFont:
    """Load a readable TrueType font with a fallback."""
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def packet_image(row: pd.Series) -> Image.Image:
    """Load the EXIF-transposed packet image for a dataset_fixed row."""
    key = str(row["packet"])
    if key not in IMG_CACHE:
        fold = int(row["fold"])
        folder = "test" if fold == 0 else ("val" if fold == 1 else "train")
        IMG_CACHE[key] = Image.open(
            ROOT / "data_build/yolo/images" / folder / f"{key}.jpg"
        ).convert("RGB")
    return IMG_CACHE[key]


def crop_for(row: pd.Series) -> Image.Image:
    """Crop the packet image at the dataset_fixed bbox (0-1000 coords)."""
    im = packet_image(row)
    box = (
        int(round(im.width * float(row["bbox_x1"]) / 1000.0)),
        int(round(im.height * float(row["bbox_y1"]) / 1000.0)),
        int(round(im.width * float(row["bbox_x2"]) / 1000.0)),
        int(round(im.height * float(row["bbox_y2"]) / 1000.0)),
    )
    return im.crop(box)


def reference_for(df: pd.DataFrame, count: int, exclude: Tuple[str, int, int]) -> Tuple[pd.Series, bool]:
    """Pick a curated reference row for a label, avoiding the target crop.

    Returns (row, is_placeholder) where is_placeholder flags a count-0 ref.
    """
    for suffix, r, c in REFERENCES.get(count, []):
        pkt = f"PKT_20261027_{suffix}"
        sub = df[(df["packet"] == pkt) & (df["row"] == r) & (df["col"] == c)
                 & (df["strand_count"] == count)]
        if len(sub) and (pkt, r, c) != exclude:
            return sub.iloc[0], count == 0
    sub = df[(df["strand_count"] == count)
             & ~((df["packet"] == exclude[0]) & (df["row"] == exclude[1]) & (df["col"] == exclude[2]))]
    if sub.empty:
        raise ValueError(f"No reference crop found for label {count}")
    return sub.iloc[0], count == 0


def panel(row: pd.Series, crop: Image.Image, title: str, sub: str, accent: str) -> Image.Image:
    """Render one labelled crop panel."""
    panel_im = Image.new("RGB", (TILE_W, TILE_H + CAP_H), (20, 20, 24))
    panel_im.paste(crop.resize((TILE_W, TILE_H), Image.Resampling.LANCZOS), (0, 0))
    d = ImageDraw.Draw(panel_im)
    d.rectangle([0, TILE_H, TILE_W, TILE_H + CAP_H], fill=(28, 28, 34))
    d.text((8, TILE_H + 4), title, fill=accent, font=load_font(20))
    d.text((8, TILE_H + 32), sub, fill="#d8dce2", font=load_font(16))
    d.rectangle([0, 0, TILE_W - 1, TILE_H + CAP_H - 1], outline=accent, width=3)
    return panel_im


def short_pkt(pkt: str) -> str:
    return str(pkt).replace("PKT_20261027_", "")


def render_review(corr: pd.Series, df: pd.DataFrame, out_dir: Path) -> Path:
    """Render one correction review image (target + current-label + proposed-label refs)."""
    pkt, r, c = str(corr["packet"]), int(corr["row"]), int(corr["col"])
    old, new = int(corr["old_count"]), int(corr["proposed_count"])
    sub = df[(df["packet"] == pkt) & (df["row"] == r) & (df["col"] == c)]
    if sub.empty:
        raise ValueError(f"Correction row not in dataset_fixed: {pkt} R{r}C{c}")
    target = sub.iloc[0]
    ref_old, ph_old = reference_for(df, old, (pkt, r, c))
    ref_new, ph_new = reference_for(df, new, (pkt, r, c))

    head_h = 46
    title = (f"PROPOSED CORRECTION | {short_pkt(pkt)} R{r}C{c} | split={corr['split']} "
             f"| CURRENT label={old}  ->  PROPOSED label={new}")
    panels = [
        panel(target, crop_for(target), f"TARGET: {short_pkt(pkt)} R{r}C{c}  (split {corr['split']})",
              f"dataset_fixed label = {old}  |  PROPOSED = {new}  |  crop from corrected YOLO bbox", "#ff5a4d"),
        panel(ref_old, crop_for(ref_old), f"REFERENCE for CURRENT label {old}",
              f"{short_pkt(ref_old.packet)} R{int(ref_old.row)}C{int(ref_old.col)} | label={int(ref_old.strand_count)}"
              + (" | NOTE: no genuine count-0 example exists; this crop is itself flagged" if ph_old else ""), "#ffd166"),
        panel(ref_new, crop_for(ref_new), f"REFERENCE for PROPOSED label {new}",
              f"{short_pkt(ref_new.packet)} R{int(ref_new.row)}C{int(ref_new.col)} | label={int(ref_new.strand_count)}"
              + (" | NOTE: no genuine count-0 example exists" if ph_new else ""), "#5be27a"),
    ]
    width = TILE_W * len(panels)
    out = Image.new("RGB", (width, head_h + TILE_H + CAP_H), (14, 14, 18))
    d = ImageDraw.Draw(out)
    d.text((10, 12), title, fill="#eef1f4", font=load_font(26))
    for i, p in enumerate(panels):
        out.paste(p, (i * TILE_W, head_h))
    fp = out_dir / f"correction_{short_pkt(pkt)}_R{r}C{c}.jpg"
    out.save(fp, quality=93)
    return fp


def render_overview(images: List[Path], out_dir: Path) -> Path:
    """Tile all review images (thumbnail) into one overview sheet, order preserved."""
    cols = 2
    thumb_w = 760
    with Image.open(images[0]) as first:
        thumb_h = round(first.height * thumb_w / first.width)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, 50 + rows * thumb_h), (12, 12, 16))
    d = ImageDraw.Draw(sheet)
    d.text((10, 12), f"CORRECTIONS OVERVIEW ({len(images)} proposals; frozen-test first)",
           fill="#eef1f4", font=load_font(26))
    for i, fp in enumerate(images):
        with Image.open(fp) as im:
            thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, ((i % cols) * thumb_w, 50 + (i // cols) * thumb_h))
    out = out_dir / "corrections_overview.jpg"
    sheet.save(out, quality=90)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", default="data_build/label_corrections_proposed.csv")
    ap.add_argument("--fixed", default="data_build/dataset_fixed.csv")
    ap.add_argument("--out", default="data_build/label_audit/corrections_review")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / args.fixed)
    corr = pd.read_csv(ROOT / args.csv)
    # Frozen-test correction first, then the rest in packet order.
    corr["_sort"] = (corr["split"] != "test").astype(int)
    corr = corr.sort_values(["_sort", "packet", "row", "col"]).reset_index(drop=True)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [render_review(row, df, out_dir) for _, row in corr.iterrows()]
    overview = render_overview(images, out_dir.parent)
    print(f"Overview sheet: {overview}")
    print(f"Review folder:  {out_dir}")
    for fp in images:
        print(f"  {fp}")


if __name__ == "__main__":
    main()

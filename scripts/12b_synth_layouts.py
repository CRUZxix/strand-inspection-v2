#!/usr/bin/env python
"""Phase 2: generate synthetic multi-layout training images from TRAIN-split packets only.

Cuts individual component boxes from real TRAIN images (never val or test) and
pastes them onto varied backgrounds (yellow table, wood, white, dark, cluttered)
in random layouts (1xN, 2x5, 3x3, 4x3, scattered, rotated, partly filled,
4-20 components) with matching YOLO labels.

Also supports generating 90/180-degree rotated + randomly cropped copies of real
TRAIN images (dropping any box with <60% remaining visible area) so the detector
does not memorise upright 5x2 packets.

Run from the repo root:
    python scripts/12b_synth_layouts.py --count 60 --seed 42
"""
import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def load_train_components(yolo_dir: Path) -> List[Image.Image]:
    """Extract all individual component crops from TRAIN-split packets only."""
    img_dir = yolo_dir / "images" / "train"
    lbl_dir = yolo_dir / "labels" / "train"
    crops: List[Image.Image] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = map(float, parts[:5])
            x1 = max(0, int((xc - w * 0.5) * W))
            y1 = max(0, int((yc - h * 0.5) * H))
            x2 = min(W, int((xc + w * 0.5) * W))
            y2 = min(H, int((yc + h * 0.5) * H))
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                crops.append(img.crop((x1, y1, x2, y2)))
    return crops


def make_background(kind: str, w: int, h: int, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Synthesise a background texture (yellow_table, wood, white, dark, cluttered)."""
    if kind == "yellow_table":
        base = np.array([rng.randint(175, 215), rng.randint(145, 185), rng.randint(65, 105)], dtype=np.float32)
        arr = np.tile(base, (h, w, 1))
        grain = np_rng.normal(0, 8, (h, 1, 3)).astype(np.float32)
        arr = np.clip(arr + grain + np_rng.normal(0, 5, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if kind == "wood":
        base = np.array([rng.randint(105, 150), rng.randint(75, 110), rng.randint(45, 75)], dtype=np.float32)
        arr = np.tile(base, (h, w, 1))
        grain = np_rng.normal(0, 12, (1, w, 3)).astype(np.float32)
        arr = np.clip(arr + grain + np_rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if kind == "white":
        v = rng.randint(215, 245)
        arr = np.full((h, w, 3), v, dtype=np.float32) + np_rng.normal(0, 5, (h, w, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "dark":
        v = rng.randint(25, 55)
        arr = np.full((h, w, 3), v, dtype=np.float32) + np_rng.normal(0, 6, (h, w, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # cluttered
    bg = make_background(rng.choice(["wood", "white", "dark", "yellow_table"]), w, h, rng, np_rng)
    draw = ImageDraw.Draw(bg)
    for _ in range(rng.randint(6, 16)):
        x0, y0 = rng.randint(0, w - 1), rng.randint(0, h - 1)
        x1, y1 = x0 + rng.randint(-200, 200), y0 + rng.randint(-200, 200)
        col = tuple(rng.randint(20, 230) for _ in range(3))
        if rng.random() < 0.5:
            draw.line([x0, y0, x1, y1], fill=col, width=rng.randint(2, 10))
        else:
            rx0, rx1 = min(x0, x1), max(x0, x1)
            ry0, ry1 = min(y0, y1), max(y0, y1)
            draw.rectangle([rx0, ry0, rx1, ry1], fill=col)
    return bg.filter(ImageFilter.GaussianBlur(radius=1.0))


def _paste_soft(canvas: Image.Image, patch: Image.Image, x: int, y: int) -> None:
    """Paste patch onto canvas with slightly feathered edges to avoid harsh seams."""
    pw, ph = patch.size
    mask = Image.new("L", (pw, ph), 255)
    d = ImageDraw.Draw(mask)
    border = max(2, min(pw, ph) // 18)
    d.rectangle([0, 0, pw - 1, ph - 1], outline=0, width=border)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, border // 2)))
    canvas.paste(patch, (x, y), mask)


def generate_synthetic_sample(
    pool: List[Image.Image],
    rng: random.Random,
    np_rng: np.random.Generator,
    canvas_size: Tuple[int, int] = (960, 720),
) -> Tuple[Image.Image, List[Tuple[float, float, float, float]]]:
    """Create one synthetic layout image + normalised YOLO boxes."""
    cw, ch = canvas_size
    bg_kind = rng.choice(["yellow_table", "wood", "white", "dark", "cluttered"])
    canvas = make_background(bg_kind, cw, ch, rng, np_rng)

    layout = rng.choice(["1xN", "2x5", "3x3", "4x3", "scattered", "partly_filled"])
    boxes_px: List[Tuple[float, float, float, float]] = []

    if layout == "scattered":
        n = rng.randint(4, 16)
        bw = rng.randint(int(cw * 0.14), int(cw * 0.24))
        bh = int(bw / rng.uniform(1.75, 2.3))
        placed: List[Tuple[int, int, int, int]] = []
        for _ in range(n * 8):
            if len(placed) >= n:
                break
            x = rng.randint(10, max(11, cw - bw - 10))
            y = rng.randint(10, max(11, ch - bh - 10))
            # Avoid heavy overlap
            ok = True
            for px1, py1, px2, py2 in placed:
                ix = max(0, min(x + bw, px2) - max(x, px1))
                iy = max(0, min(y + bh, py2) - max(y, py1))
                if ix * iy > 0.20 * bw * bh:
                    ok = False
                    break
            if not ok:
                continue
            patch = rng.choice(pool).resize((bw, bh), Image.Resampling.LANCZOS)
            patch = ImageEnhance.Brightness(patch).enhance(rng.uniform(0.85, 1.15))
            _paste_soft(canvas, patch, x, y)
            placed.append((x, y, x + bw, y + bh))
            boxes_px.append((float(x), float(y), float(x + bw), float(y + bh)))
    else:
        if layout == "1xN":
            n_rows, n_cols = (rng.randint(4, 8), 1) if rng.random() < 0.5 else (1, rng.randint(4, 6))
        elif layout == "2x5":
            n_rows, n_cols = (5, 2) if rng.random() < 0.7 else (2, 5)
        elif layout == "3x3":
            n_rows, n_cols = 3, 3
        elif layout == "4x3":
            n_rows, n_cols = (4, 3) if rng.random() < 0.5 else (3, 4)
        else:  # partly_filled
            n_rows, n_cols = rng.choice([(5, 2), (3, 3), (4, 3), (4, 4), (4, 5)])

        margin_x = rng.uniform(0.06, 0.14) * cw
        margin_y = rng.uniform(0.06, 0.14) * ch
        avail_w = cw - 2 * margin_x
        avail_h = ch - 2 * margin_y
        cell_w = avail_w / n_cols
        cell_h = avail_h / n_rows
        bw = min(cell_w * rng.uniform(0.88, 1.02), cell_h * 2.2)
        bh = bw / rng.uniform(1.85, 2.25)
        if bh > cell_h * 1.15:
            bh = cell_h * 1.05
            bw = bh * rng.uniform(1.85, 2.20)

        slots = [(r, c) for r in range(n_rows) for c in range(n_cols)]
        if layout == "partly_filled" and len(slots) > 4:
            drop_n = rng.randint(1, max(1, len(slots) // 3))
            keep_set = set(rng.sample(slots, len(slots) - drop_n))
        else:
            keep_set = set(slots)

        for r, c in slots:
            if (r, c) not in keep_set:
                continue
            jx = rng.uniform(-0.04, 0.04) * bw
            jy = rng.uniform(-0.04, 0.04) * bh
            cx = margin_x + (c + 0.5) * cell_w + jx
            cy = margin_y + (r + 0.5) * cell_h + jy
            x1 = int(max(0, cx - bw * 0.5))
            y1 = int(max(0, cy - bh * 0.5))
            pw = int(min(cw - x1, bw))
            ph = int(min(ch - y1, bh))
            if pw < 16 or ph < 16:
                continue
            patch = rng.choice(pool).resize((pw, ph), Image.Resampling.LANCZOS)
            patch = ImageEnhance.Brightness(patch).enhance(rng.uniform(0.85, 1.15))
            _paste_soft(canvas, patch, x1, y1)
            boxes_px.append((float(x1), float(y1), float(x1 + pw), float(y1 + ph)))

    # Optional global 90/180/270 or +/-25 deg rotation
    rot = rng.choice([0, 0, 90, 180, 270, rng.uniform(-25, 25)])
    if rot != 0:
        canvas, boxes_px = rotate_image_and_boxes(canvas, boxes_px, rot)

    W, H = canvas.size
    yolo_boxes = []
    for x1, y1, x2, y2 in boxes_px:
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(float(W), x2), min(float(H), y2)
        if x2c - x1c < 10 or y2c - y1c < 10:
            continue
        yolo_boxes.append((
            ((x1c + x2c) * 0.5) / W,
            ((y1c + y2c) * 0.5) / H,
            (x2c - x1c) / W,
            (y2c - y1c) / H,
        ))
    return canvas, yolo_boxes


def rotate_image_and_boxes(
    img: Image.Image,
    boxes_px: List[Tuple[float, float, float, float]],
    angle_deg: float,
) -> Tuple[Image.Image, List[Tuple[float, float, float, float]]]:
    """Rotate image around centre (no cropping) and compute axis-aligned bounding boxes."""
    W, H = img.size
    rad = np.deg2rad(-angle_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    cx, cy = W * 0.5, H * 0.5
    new_w = int(round(abs(W * cos_a) + abs(H * sin_a)))
    new_h = int(round(abs(W * sin_a) + abs(H * cos_a)))

    rot_img = img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=(40, 40, 40))
    rw, rh = rot_img.size
    ncx, ncy = rw * 0.5, rh * 0.5

    out_boxes: List[Tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in boxes_px:
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        rx = [ncx + (px - cx) * cos_a - (py - cy) * sin_a for px, py in corners]
        ry = [ncy + (px - cx) * sin_a + (py - cy) * cos_a for px, py in corners]
        out_boxes.append((min(rx), min(ry), max(rx), max(ry)))
    return rot_img, out_boxes


def random_crop_and_filter(
    img: Image.Image,
    boxes_px: List[Tuple[float, float, float, float]],
    rng: random.Random,
    min_vis: float = 0.60,
) -> Tuple[Image.Image, List[Tuple[float, float, float, float]]]:
    """Randomly crop image and drop any box with < min_vis fraction remaining."""
    W, H = img.size
    cw = int(W * rng.uniform(0.65, 0.90))
    ch = int(H * rng.uniform(0.65, 0.90))
    x0 = rng.randint(0, max(0, W - cw))
    y0 = rng.randint(0, max(0, H - ch))
    cropped = img.crop((x0, y0, x0 + cw, y0 + ch))

    kept: List[Tuple[float, float, float, float]] = []
    for bx1, by1, bx2, by2 in boxes_px:
        area = max((bx2 - bx1) * (by2 - by1), 1e-6)
        ix1, iy1 = max(bx1, x0), max(by1, y0)
        ix2, iy2 = min(bx2, x0 + cw), min(by2, y0 + ch)
        if ix2 > ix1 and iy2 > iy1:
            vis = ((ix2 - ix1) * (iy2 - iy1)) / area
            if vis >= min_vis:
                kept.append((ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0))
    return cropped, kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--yolo", default="data_build/yolo", help="Real YOLO dataset directory")
    ap.add_argument("--out", default="data_build/yolo_synth", help="Output directory for synthetic train images")
    ap.add_argument("--count", type=int, default=45, help="Number of synthetic layout images to generate")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    yolo_dir = ROOT / args.yolo
    out_dir = ROOT / args.out
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    pool = load_train_components(yolo_dir)
    if not pool:
        sys.exit(f"No train components found in {yolo_dir}/images/train")
    print(f"Loaded {len(pool)} component crops from TRAIN split only.")

    total_boxes = 0
    for i in range(args.count):
        img, yboxes = generate_synthetic_sample(pool, rng, np_rng)
        if not yboxes:
            continue
        stem = f"synth_{i:04d}"
        img.save(out_dir / "images" / f"{stem}.jpg", format="JPEG", quality=92)
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for xc, yc, w, h in yboxes]
        (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        total_boxes += len(yboxes)

    print(f"Generated {args.count} synthetic layout images ({total_boxes} boxes) -> {out_dir}")


if __name__ == "__main__":
    main()

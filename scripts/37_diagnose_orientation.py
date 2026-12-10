#!/usr/bin/env python
"""A1 diagnosis only: orientation choice, detector frame, raw boxes, box rendering.

Uses the CURRENT code (no fixes). The 5 new-layout photos are regression examples,
not held-out evidence; nothing is tuned here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_io import load_image  # noqa: E402
from src.pipeline import _downscale, _get_detector, inspect_packet_v2, load_product  # noqa: E402

OUT = ROOT / "runs/layout_eval/diagnose_orientation"
OUT.mkdir(parents=True, exist_ok=True)
DET_CFG = yaml.safe_load((ROOT / "configs/detector_infer.yaml").read_text())


def letterbox_boxes(boxes, size, imgsz=640):
    """YOLO-style letterbox transform of boxes from image coords to input array."""
    sw, sh = size
    r = min(imgsz / sw, imgsz / sh)
    nw, nh = int(sw * r), int(sh * r)
    dw, dh = (imgsz - nw) / 2, (imgsz - nh) / 2
    mapped = [(b[0] * r + dw, b[1] * r + dh, b[2] * r + dw, b[3] * r + dh) for b in boxes]
    return mapped, (nw, nh, dw, dh)


def draw(image, boxes, colour="#39ff14"):
    im = image.copy()
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle(b, outline=colour, width=3)
    return im


def main():
    det = _get_detector(str(ROOT / DET_CFG["weights"]))
    product = dict(load_product("default"), expected_layout=None)
    rows = []
    for p in sorted((ROOT / "images/new_random_oreintations").glob("*.jpeg")):
        raw = Image.open(p)
        image = load_image(p)
        result = inspect_packet_v2(image, product=product)
        deg = result["rotation_deg"]
        small = _downscale(image)
        rotated = small.rotate(deg, expand=True) if deg else small
        res = det.predict(rotated, imgsz=int(DET_CFG["imgsz"]), conf=float(DET_CFG["conf"]),
                          iou=float(DET_CFG["nms_iou"]), verbose=False)[0]
        boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []
        lb, (nw, nh, dw, dh) = letterbox_boxes(boxes, rotated.size)
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(rotated.resize((nw, nh), Image.Resampling.BILINEAR), (int(dw), int(dh)))
        draw(canvas, lb).save(OUT / f"{p.stem}_detector_input.png")
        draw(rotated, boxes).save(OUT / f"{p.stem}_detector_frame.png")
        draw(image, boxes).save(OUT / f"{p.stem}_boxes_on_original.png")
        row = {
            "photo": p.name, "size": list(raw.size), "exif_orientation": raw.getexif().get(274),
            "detector_input_size": [640, 640], "letterbox_inner": [nw, nh, round(dw, 1), round(dh, 1)],
            "chosen_rotation_deg": deg, "scores": result["orientation_scores"],
            "n_raw_boxes": len(boxes), "raw_boxes_detector_frame": [[round(v, 1) for v in b] for b in boxes],
            "layout": result["layout"], "verdict": result["packet_verdict"], "reasons": result["reasons"],
        }
        rows.append(row)
        print(f"{p.name}: size={row['size']} exif={row['exif_orientation']} chosen={deg} "
              f"n_boxes={len(boxes)} layout={row['layout']} verdict={row['verdict']}")
        print(f"  scores={row['scores']}")
        print(f"  first raw box={row['raw_boxes_detector_frame'][:1]}")
    fp = OUT / "diagnosis.json"
    fp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {fp}")


if __name__ == "__main__":
    main()

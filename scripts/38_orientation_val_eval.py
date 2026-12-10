#!/usr/bin/env python
"""A3 calibration: rotation-choice accuracy on 11 real VAL photos x rotations x EXIF."""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import inspect_packet_v2, load_product  # noqa: E402
from src.image_io import load_image  # noqa: E402

OUT = ROOT / "runs/val_eval/orientation_v2.json"
INV = {1: None, 3: Image.Transpose.ROTATE_180,
       6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}


def tagged(img, rotation, tag):
    """Stored pixels which load_image() turns into `img` rotated by `rotation`."""
    stored = img.rotate(rotation, expand=True) if rotation else img
    if INV[tag] is not None:
        stored = stored.transpose(INV[tag])
    exif = stored.getexif(); exif[274] = tag
    buf = io.BytesIO(); stored.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


def main():
    product = dict(load_product("default"), expected_layout=None)
    rows = []
    for p in sorted((ROOT / "data_build/yolo/images/val").glob("*.jpg")):
        upright = load_image(p)
        for rotation in (0, 90, 180, 270):
            for tag in (1, 3, 6, 8):
                data = tagged(upright, rotation, tag)
                r = inspect_packet_v2(load_image(data), product=product)
                expected = (360 - rotation) % 360
                rows.append({"packet": p.stem, "applied_rotation": rotation, "exif_tag": tag,
                             "expected_rotation": expected, "chosen_rotation": r["rotation_deg"],
                             "correct": r["rotation_deg"] == expected, "margin": r["orientation_margin"],
                             "ambiguous": r["orientation_ambiguous"],
                             "scores": r["orientation_scores"]})
            print(f"{p.stem[-12:]} rot={rotation:3d} done", flush=True)
    correct = np.array([r["correct"] for r in rows])
    margins_ok = [r["margin"] for r in rows if r["correct"]]
    margins_bad = [r["margin"] for r in rows if not r["correct"]]
    upright_rows = [r for r in rows if r["applied_rotation"] == 0]
    report = {
        "n": len(rows), "accuracy": round(float(correct.mean()), 4),
        "errors": [r for r in rows if not r["correct"]][:20],
        "margin_correct": {"median": round(float(np.median(margins_ok)), 4) if margins_ok else None,
                           "p05": round(float(np.percentile(margins_ok, 5)), 4) if margins_ok else None},
        "margin_wrong": {"median": round(float(np.median(margins_bad)), 4) if margins_bad else None},
        "chosen_ambiguous_margin": float(product.get("orientation_ambiguous_margin", 0.02)),
        "upright_ambiguous_share": round(float(np.mean([r["ambiguous"] for r in upright_rows])), 4),
        "all_ambiguous_share": round(float(np.mean([r["ambiguous"] for r in rows])), 4),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"report": report, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

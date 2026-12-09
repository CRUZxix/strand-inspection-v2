#!/usr/bin/env python
"""Phase 4: measure detector box error on REAL val for classifier GT-jitter.

Matches predictions to val GT boxes (IoU >= 0.5) at the chosen detector settings
and saves empirical centre-offset (normalised by min GT side) and width/height
scale ratios. Used by src.dataset.JitterDataset to sample realistic crop boxes.

Run from the repo root:
    python scripts/18_measure_box_error.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_detector_val", ROOT / "scripts" / "12c_eval_detector_val.py")
_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval)
parse_yolo_px = _eval.parse_yolo_px


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/detector_infer.yaml").read_text())
    model = YOLO(str(ROOT / cfg["weights"]))
    img_dir = ROOT / "data_build/yolo/images/val"
    lbl_dir = ROOT / "data_build/yolo/labels/val"
    offsets: list = []
    ratios_w: list = []
    ratios_h: list = []
    ious: list = []

    for p in sorted(img_dir.glob("*.jpg")):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        gt = parse_yolo_px(lbl_dir / f"{p.stem}.txt", W, H)
        res = model.predict(im, imgsz=int(cfg["imgsz"]), conf=float(cfg["conf"]),
                            iou=float(cfg["nms_iou"]), agnostic_nms=bool(cfg["agnostic_nms"]),
                            verbose=False)[0]
        preds = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []
        pairs = []
        for gi, gb in enumerate(gt):
            for pi, pb in enumerate(preds):
                ix1, iy1 = max(gb[0], pb[0]), max(gb[1], pb[1])
                ix2, iy2 = min(gb[2], pb[2]), min(gb[3], pb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0:
                    continue
                aa = max((gb[2] - gb[0]) * (gb[3] - gb[1]), 1e-6)
                bb = max((pb[2] - pb[0]) * (pb[3] - pb[1]), 1e-6)
                v = inter / max(aa + bb - inter, 1e-6)
                if v >= 0.5:
                    pairs.append((v, gi, pi))
        pairs.sort(reverse=True)
        used_g, used_p = set(), set()
        for v, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            gb, pb = gt[gi], preds[pi]
            gc = ((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2)
            pc = ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)
            min_dim = max(1.0, min(gb[2] - gb[0], gb[3] - gb[1]))
            offsets.append(round(float(np.hypot(pc[0] - gc[0], pc[1] - gc[1]) / min_dim), 5))
            ratios_w.append(round(float((pb[2] - pb[0]) / max(gb[2] - gb[0], 1e-6)), 5))
            ratios_h.append(round(float((pb[3] - pb[1]) / max(gb[3] - gb[1], 1e-6)), 5))
            ious.append(round(v, 5))

    out = ROOT / "runs/detector/v2_n_final/val_diag/box_error_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "source": "REAL val, chosen detector settings (tuned on val)",
        "n_matched": len(offsets),
        "offset_norm": {"median": float(np.median(offsets)), "p95": float(np.percentile(offsets, 95)),
                        "max": float(max(offsets))},
        "iou": {"mean": float(np.mean(ious)), "p05": float(np.percentile(ious, 5))},
        "offsets": offsets, "ratios_w": ratios_w, "ratios_h": ratios_h,
    }
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Matched {len(offsets)} val boxes; offset median {stats['offset_norm']['median']:.4f}, "
          f"p95 {stats['offset_norm']['p95']:.4f}; IoU mean {stats['iou']['mean']:.4f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Phase 2b-d: ONE final detector evaluation on real val and real test.

Reads the chosen inference settings from configs/detector_infer.yaml (selected
on val only). Test is evaluated exactly once, with aggregates only — no
per-packet test failures are printed. Never tune on the result.

Run from the repo root:
    python scripts/12d_eval_detector_final.py
"""
import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module():
    """Load the val-sweep helpers from 12c (single source of truth)."""
    spec = importlib.util.spec_from_file_location("eval_detector_val", ROOT / "scripts" / "12c_eval_detector_val.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/detector_infer.yaml")
    ap.add_argument("--out", default="runs/detector/final_eval.json")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    ev = _load_eval_module()
    model = YOLO(str(ROOT / cfg["weights"]))
    yolo_dir = ROOT / "data_build/yolo"
    imgsz = int(cfg["imgsz"])

    report: Dict = {"config": cfg, "note": "tuned on val; second look at test (no changes after this)"}
    for split in ("val", "test"):
        img_dir, lbl_dir = yolo_dir / "images" / split, yolo_dir / "labels" / split
        m = model.val(data=str(yolo_dir / "dataset.yaml"), split=split, imgsz=imgsz,
                      device="cpu", verbose=False)
        counts = ev.evaluate_split(
            model, img_dir, lbl_dir, imgsz,
            conf=float(cfg["conf"]), nms_iou=float(cfg["nms_iou"]),
            agnostic_nms=bool(cfg["agnostic_nms"]),
            containment_thr=float(cfg.get("containment_thr", 0.70)),
            use_containment=bool(cfg.get("use_containment", False)),
        )
        report[split] = {
            "mAP50": round(float(m.box.map50), 4),
            "mAP50_95": round(float(m.box.map), 4),
            **counts,
        }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

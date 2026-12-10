#!/usr/bin/env python
"""Real rotated-photo check: 5 real VAL photos rotated with PIL (editor-style).

Frozen test is closed. This is separate from, and more honest than, the earlier
augmented rotate_90 stress test (which used training augmentation code).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_io import load_image
from src.pipeline import inspect_packet_v2

OUT = ROOT / "runs/phase4/det_final/rotated_photos_val.json"


def main():
    photos = sorted((ROOT / "data_build/yolo/images/val").glob("*.jpg"))[:5]
    rows = []
    for p in photos:
        base = load_image(p)
        for rot in (0, 90, 180, 270):
            img = base.rotate(rot, expand=True) if rot else base
            r = inspect_packet_v2(img)
            rows.append({
                "packet": p.stem, "applied_rotation_deg": rot,
                "image_size": list(img.size),
                "detected_count": r["detected_count"], "layout": r["layout"],
                "chosen_rotation_deg": r["rotation_deg"],
                "verdict": r["packet_verdict"], "reasons": r["reasons"],
                "orientation_scores": r["orientation_scores"],
            })
            print(f"{p.stem[-16:]} applied={rot:3d} chosen={r['rotation_deg']:3d} "
                  f"n={r['detected_count']:2d} layout={r['layout']:8s} verdict={r['packet_verdict']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

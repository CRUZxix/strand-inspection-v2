#!/usr/bin/env python
"""Save zoomed annotated crops for visually flagged components (reporting only)."""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/layout_eval/new_orientations/zooms"
OUT.mkdir(parents=True, exist_ok=True)
recs = json.loads((ROOT / "runs/layout_eval/new_orientations/results.json").read_text())
for r in recs:
    if r["run"] != "v2_auto":
        continue
    im = Image.open(ROOT / r["annotated"]).convert("RGB")
    for c in r["components"]:
        if c["status"] not in ("DEFECT", "UNCERTAIN") and c["box_confidence"] >= 0.6:
            continue
        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
        pad = 60
        crop = im.crop((max(0, x1 - pad), max(0, y1 - pad),
                        min(im.width, x2 + pad), min(im.height, y2 + pad)))
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
        stem = f"{r['photo'].replace('.jpeg','')}_{c['id']}_{c['position']}_{c['status']}_clf{c['classifier_confidence']:.2f}"
        fp = OUT / f"{stem}.png"
        crop.save(fp)
        print(fp.relative_to(ROOT))

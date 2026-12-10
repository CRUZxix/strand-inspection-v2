#!/usr/bin/env python
"""Real-VAL crop rotation study for the fold-0 classifier (no test).

Compares raw, canonicalised (tall -> 90 CCW) and 180-flip-averaged crop
classification for crops rotated by 0/90/180/270 degrees.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.pipeline import canonicalise_crop  # noqa: E402

TF = make_transform(False, (160, 288))


def main():
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(ROOT / "runs/phase4/enh_v2_val0/model.pt", map_location="cpu"))
    m.eval()
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    val = fx[fx.fold == 1]
    crops = [Image.open(ROOT / "data_build" / p).convert("RGB") for p in val.path_enh]
    y = val.strand_count.values

    def predict(imgs):
        x = torch.stack([TF(c) for c in imgs])
        with torch.no_grad():
            return torch.softmax(m(x), 1).numpy()

    report = {"split": "real val only (fold 0 model)", "n": len(y)}
    for rot in (0, 90, 180, 270):
        rot_crops = [c.rotate(rot, expand=True) if rot else c for c in crops]
        raw = predict(rot_crops).argmax(1)
        canon = predict([canonicalise_crop(c) for c in rot_crops]).argmax(1)
        p = predict(rot_crops)
        p_flip = predict([c.rotate(180, expand=True) for c in rot_crops])
        flipavg = ((p + p_flip) / 2).argmax(1)
        report[f"rot{rot}"] = {
            "raw": round(float((raw == y).mean()), 4),
            "canonicalised": round(float((canon == y).mean()), 4),
            "flip_averaged": round(float((flipavg == y).mean()), 4),
        }
    out = ROOT / "runs/phase4/det_final/crop_rotation_eval.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

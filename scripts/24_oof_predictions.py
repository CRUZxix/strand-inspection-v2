#!/usr/bin/env python
"""Phase 4: out-of-fold predictions from the 5-fold v2 CV.

Every CV crop is predicted by the fold model that did NOT train on its packet.
Saves probabilities, confidence and top-2 margin for threshold analysis.
"""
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

TF = make_transform(False, (160, 288))


def load_net(path):
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def main():
    df = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    cv = df[df.split == "cv"].copy()
    rows = []
    for fold in range(5):
        sub = cv[cv.cv_fold == fold]
        net = load_net(ROOT / f"runs/phase4/enh_v2_val{fold}/model.pt")
        x = torch.stack([TF(Image.open(ROOT / "data_build" / p).convert("RGB"))
                         for p in sub.path_enh])
        with torch.no_grad():
            probs = torch.softmax(net(x), 1).numpy()
        order = np.argsort(probs, 1)
        top1, top2 = order[:, -1], order[:, -2]
        for i, (_, r) in enumerate(sub.iterrows()):
            rows.append({
                "packet": r.packet, "row": int(r.row), "col": int(r.col),
                "strand_count": int(r.strand_count), "label_uncertain": int(r.label_uncertain),
                "cv_fold": fold, "pred": int(top1[i]),
                "maxprob": round(float(probs[i, top1[i]]), 6),
                "top2": int(top2[i]),
                "top2prob": round(float(probs[i, top2[i]]), 6),
                "margin": round(float(probs[i, top1[i]] - probs[i, top2[i]]), 6),
            })
    out = ROOT / "runs/phase4/det_final/oof_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"OOF predictions: {len(rows)} crops -> {out}")
    print(pd.DataFrame(rows).head(3).to_string(index=False))


if __name__ == "__main__":
    main()

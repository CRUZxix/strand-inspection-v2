#!/usr/bin/env python
"""B1: evaluate the 5-model disagreement UNCERTAIN rule on real val (fold 0).

PROXY caveat: only the fold-0 model is truly held out for these crops; models
1-4 were trained on fold 0, so their disagreement is an optimistic proxy for
production ensemble disagreement. No test data is used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402

TF = make_transform(False, (160, 288))
GOOD, THR = 4, 0.70


def ci(k, n):
    if n == 0:
        return (None, None)
    return (round(float(beta.ppf(0.025, k, n - k + 1)), 4) if k else 0.0,
            round(float(beta.ppf(0.975, k + 1, n - k)), 4) if k < n else 1.0)


def met(y, pred, conf, review):
    d, g = y != GOOD, y == GOOD
    passed = (~review) & (pred == GOOD)
    caught = review | (pred != GOOD)
    return {"defects": int(d.sum()), "good": int(g.sum()),
            "passed_good": int((passed & d).sum()), "flagged_good": int((caught & g).sum()),
            "far": round(float((passed & d).sum() / max(d.sum(), 1)), 4),
            "defect_recall": round(float((caught & d).sum() / max(d.sum(), 1)), 4),
            "frr": round(float((caught & g).sum() / max(g.sum(), 1)), 4),
            "review_rate": round(float(review.mean()), 4)}


def main():
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    val = fx[fx.fold == 1]
    from PIL import Image
    x = torch.stack([TF(Image.open(ROOT / "data_build" / p).convert("RGB")) for p in val.path_enh])
    probs = []
    for i in range(5):
        m = models.resnet18(); m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
        m.load_state_dict(torch.load(ROOT / f"runs/phase4/enh_v2_val{i}/model.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            probs.append(torch.softmax(m(x), 1).numpy())
    p = np.array(probs)          # (5, N, 6)
    y = val.strand_count.values
    pred0 = p[0].argmax(1); conf0 = p[0].max(1)
    votes = p.argmax(2)
    agree = np.array([max(np.bincount(v).max() for v in [votes[:, j]]) for j in range(len(y))])
    report = {
        "note": "PROXY: models 1-4 trained on val fold 0; disagreement is optimistic",
        "n": len(y), "threshold": THR,
        "baseline_fold0_only": met(y, pred0, conf0, conf0 < THR),
        "with_disagreement_rule": met(y, pred0, conf0, (conf0 < THR) | (agree < 4)),
        "disagree_crops": int((agree < 4).sum()),
        "ci_far_baseline": ci(int(((~ (conf0 < THR)) & (pred0 == GOOD) & (y != GOOD)).sum()),
                              int((y != GOOD).sum())),
        "ci_far_disagree": ci(int(((~((conf0 < THR) | (agree < 4))) & (pred0 == GOOD) & (y != GOOD)).sum()),
                              int((y != GOOD).sum())),
    }
    out = ROOT / "runs/val_eval/disagreement_rule.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

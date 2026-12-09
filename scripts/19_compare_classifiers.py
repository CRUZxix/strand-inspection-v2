#!/usr/bin/env python
"""Phase 4: three-way old-vs-new classifier comparison on frozen TEST (aggregates).

Ways:
  1. old model + ORIGINAL labels/crops (data_build/dataset.csv)
  2. old model + CORRECTED labels/crops (dataset_fixed_v2.csv)
  3. new model + CORRECTED labels/crops

Each way is reported on: full test, without PKT_20261027_110245_4F29, without the
corrected test crop 111055_88F7 R1C1, and without both. No per-packet failures
are printed. No changes are made based on the result.

Run from the repo root:
    python scripts/19_compare_classifiers.py
"""
import argparse
import importlib.util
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
_spec = importlib.util.spec_from_file_location("train_classifier", ROOT / "scripts" / "03_train.py")
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)
metrics = _train.metrics

TF = make_transform(False, (160, 288))
BAD_PKT = "PKT_20261027_110245_4F29"
CORRECTED_PKT, CORRECTED_RC = "PKT_20261027_111055_88F7", (1, 1)


def load_net(paths):
    nets = []
    for p in paths:
        m = models.resnet18()
        m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        nets.append(m.eval())
    return nets


def predict(nets, paths):
    x = torch.stack([TF(Image.open(p).convert("RGB")) for p in paths])
    with torch.no_grad():
        probs = torch.stack([torch.softmax(n(x), 1) for n in nets]).mean(0)
    return probs.argmax(1).numpy()


def subset_mask(df, drop_bad, drop_corrected):
    m = np.ones(len(df), bool)
    if drop_bad:
        m &= df.packet.values != BAD_PKT
    if drop_corrected:
        m &= ~((df.packet.values == CORRECTED_PKT) &
               (df.row.values == CORRECTED_RC[0]) & (df.col.values == CORRECTED_RC[1]))
    return m


def run_way(nets, df, out):
    paths = [str(out / p) for p in df["path"]]
    preds = predict(nets, paths)
    labels = df.strand_count.astype(int).values
    res = {}
    for name, drop_bad, drop_corr in [
        ("full", False, False), ("without_110245", True, False),
        ("without_corrected_88F7_Crop", False, True), ("without_both", True, True),
    ]:
        m = subset_mask(df, drop_bad, drop_corr)
        y, p = labels[m], preds[m]
        keep = y != 0
        res[name] = {
            "all_labels": metrics(y, p),
            "excluding_class_0": metrics(y[keep], p[keep]),
        }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--old-model", default="runs/phase4/enh_final/model.pt")
    ap.add_argument("--new-models", nargs="+", default=None,
                    help="new v2 models; default = 5 fold models (ensemble)")
    ap.add_argument("--out", default="runs/phase4/classifier_comparison.json")
    a = ap.parse_args()
    new_models = a.new_models or [f"runs/phase4/enh_v2_val{i}/model.pt" for i in range(5)]
    old = load_net([ROOT / a.old_model])
    new = load_net([ROOT / p for p in new_models])

    old_df = pd.read_csv(ROOT / "data_build/dataset.csv")
    old_df = old_df[old_df.split == "test"].copy()
    old_df["path"] = old_df["path_enh"].map(lambda p: str(ROOT / "data_build" / p))

    v2_df = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    v2_df = v2_df[v2_df.split == "test"].copy()
    v2_df["path"] = v2_df["path_enh"].map(lambda p: str(ROOT / "data_build" / p))
    assert set(old_df.packet) == set(v2_df.packet), "test packet set changed"

    report = {
        "note": "frozen test, aggregates only; no changes based on result",
        "ways": {
            "old_model_original_labels": run_way(old, old_df, ROOT),
            "old_model_corrected_labels": run_way(old, v2_df, ROOT),
            "new_model_corrected_labels": run_way(new, v2_df, ROOT),
        },
    }
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({w: {s: {part: {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in m.items() if k in
                                     ("accuracy", "macro_f1", "defect_recall",
                                      "false_acceptance_rate", "n")}
                                 for part, m in sub.items()}
                           for s, sub in ways.items()}
                      for w, ways in report["ways"].items()}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

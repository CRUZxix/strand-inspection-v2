#!/usr/bin/env python
"""Compare exported fp32 vs INT8 v2 ensembles on out-of-fold CV crops."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import make_transform  # noqa: E402

TF = make_transform(False, (160, 288))
THR = 0.70
GOOD = 4


def load_sessions(kind):
    return [ort.InferenceSession(str(ROOT / f"runs/phase4/det_final/ensemble/fold{i}_{kind}.onnx"),
                                 providers=["CPUExecutionProvider"]) for i in range(5)]


def probs(sessions, x):
    logits = np.stack([s.run(None, {"input": x.numpy()})[0] for s in sessions]).mean(0)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def heldout_probs(x, fold):
    """Score a crop with ONLY the model that did not train on its fold."""
    out = []
    for kind in ("fp32", "int8"):
        s = ort.InferenceSession(str(ROOT / f"runs/phase4/det_final/ensemble/fold{fold}_{kind}.onnx"),
                                 providers=["CPUExecutionProvider"])
        logits = s.run(None, {"input": x.numpy()})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        out.append(e / e.sum(1, keepdims=True))
    return out[0], out[1]


def measure(y, p, conf):
    flagged = (p != GOOD) | (conf < THR)
    passed = (p == GOOD) & (conf >= THR)
    d, g = y != GOOD, y == GOOD
    return {
        "defects": int(d.sum()), "good": int(g.sum()),
        "passed_good": int((passed & d).sum()), "flagged_good": int((flagged & g).sum()),
        "far": round(float((passed & d).sum() / max(d.sum(), 1)), 4),
        "defect_recall": round(float((flagged & d).sum() / max(d.sum(), 1)), 4),
        "frr": round(float((flagged & g).sum() / max(g.sum(), 1)), 4),
        "uncertain_rate": round(float((conf < THR).mean()), 4),
        "flagged_rate": round(float(flagged.mean()), 4),
    }


def main():
    oof = pd.read_csv(ROOT / "runs/phase4/det_final/oof_predictions.csv")
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    fx["key"] = fx.packet + "|" + fx.row.astype(str) + "|" + fx.col.astype(str)
    path_of = dict(zip(fx["key"], fx.path_enh))
    oof["key"] = oof.packet + "|" + oof.row.astype(str) + "|" + oof.col.astype(str)
    oof = oof[oof.label_uncertain == 0].reset_index(drop=True)
    fp = np.zeros((len(oof), 6), dtype=float)
    iq = np.zeros((len(oof), 6), dtype=float)
    # Group by fold so every crop is scored by the model that held out its fold.
    for fold in range(5):
        idx = np.where(oof.cv_fold.values == fold)[0]
        xs = torch.stack([TF(Image.open(ROOT / "data_build" / path_of[k]).convert("RGB"))
                          for k in oof["key"].iloc[idx]])
        fp[idx], iq[idx] = heldout_probs(xs, fold)
    y = oof.strand_count.values
    pf, pi = fp.argmax(1), iq.argmax(1)
    report = {
        "n_crops": len(y), "threshold": THR,
        "split": "OOF CV only (no test); each crop scored by its held-out fold model",
        "argmax_agreement": round(float((pf == pi).mean()), 4),
        "fp32": measure(y, pf, fp.max(1)),
        "int8": measure(y, pi, iq.max(1)),
        "max_abs_prob_diff": round(float(np.abs(fp - iq).max()), 4),
    }
    report["far_changed"] = report["fp32"]["far"] != report["int8"]["far"]
    out = ROOT / "runs/phase4/det_final/onnx_compare.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Summarise the 5-fold v2 jitter CV: main and with-uncertain metrics."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLI = ["accuracy", "macro_f1", "defect_recall", "false_acceptance_rate", "false_rejection_rate"]


def load(fold, key="result"):
    p = ROOT / f"runs/phase4/enh_v2_val{fold}/metrics.json"
    return json.loads(p.read_text())[key]


def aggregate(fold_results, keys):
    usable = [k for k in keys if all(k in r for r in fold_results)]
    out = {k: float(np.mean([r[k] for r in fold_results])) for k in usable}
    if all("confusion_matrix" in r for r in fold_results):
        cm = np.zeros((6, 6), int)
        for r in fold_results:
            cm += np.array(r["confusion_matrix"], int)
        out["per_class_recall"] = [float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None
                                   for i in range(6)]
        out["per_class_sample_counts"] = cm.sum(1).tolist()
    return out


def main():
    main_res = [load(f) for f in range(5)]
    wu = [load(f)["with_uncertain"] for f in range(5) if load(f)["with_uncertain"] is not None]
    summary = {
        "note": "v2 GT-jitter CV, class 0 absent; uncertain excluded from training",
        "folds_main": [{k: r[k] for k in CLI} for r in main_res],
        "main": aggregate(main_res, CLI),
        "with_uncertain_in_eval": aggregate(wu, CLI),
        "folds_with_uncertain": [load(f)["with_uncertain"] for f in range(5)],
    }
    out = ROOT / "runs/phase4/det_final/cv_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MAIN (uncertain excluded):")
    for k in CLI:
        print(f"  {k}: {summary['main'][k]:.4f}")
    print("  per-class recall / counts:", list(zip(summary["main"]["per_class_recall"],
                                                   summary["main"]["per_class_sample_counts"])))
    print("WITH UNCERTAIN INCLUDED IN EVAL:")
    for k, v in summary["with_uncertain_in_eval"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
    if "per_class_recall" in summary["with_uncertain_in_eval"]:
        print("  per-class recall / counts:", list(zip(summary["with_uncertain_in_eval"]["per_class_recall"],
                                                       summary["with_uncertain_in_eval"]["per_class_sample_counts"])))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

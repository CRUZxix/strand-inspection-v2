#!/usr/bin/env python
"""Reconcile the two frozen-test results and add defect/good counts.

Reads only already-saved outputs (runs/phase4/det_final/metrics.json and
classifier_comparison.json). Performs NO new predictions and no tuning.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOOD = 4


def counts(cm):
    cm = np.array(cm, int)
    defect_rows = [i for i in range(6) if i != GOOD]
    defects = int(cm[defect_rows].sum())
    good = int(cm[GOOD].sum())
    passed = int(cm[defect_rows, GOOD].sum())
    rejected = int(cm[GOOD].sum() - cm[GOOD, GOOD])
    caught = defects - passed
    return {
        "n": int(cm.sum()), "defects": defects, "good": good,
        "defects_passed_good": passed, "good_rejected": rejected,
        "defects_caught": caught,
        "far": round(passed / max(defects, 1), 4),
        "defect_recall": round(caught / max(defects, 1), 4),
        "frr": round(rejected / max(good, 1), 4),
    }


def main():
    single = json.loads((ROOT / "runs/phase4/det_final/metrics.json").read_text())["result"]
    comp = json.loads((ROOT / "runs/phase4/classifier_comparison.json").read_text())
    report = {
        "note": "No new test evaluation; counts derived from saved confusion matrices",
        "final_single_checkpoint": counts(single["confusion_matrix"]),
        "three_way": {},
    }
    for way, subsets in comp["ways"].items():
        report["three_way"][way] = {
            name: counts(sub["all_labels"]["confusion_matrix"]) for name, sub in subsets.items()
        }
    out = ROOT / "runs/phase4/test_reconciliation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("FINAL SINGLE CHECKPOINT (last epoch, all-CV model):", report["final_single_checkpoint"])
    print("\nTHREE-WAY (ensemble of 5 best-epoch fold models):")
    for way, subsets in report["three_way"].items():
        for name, c in subsets.items():
            print(f"  {way:28s} {name:30s} n={c['n']:3d} defects={c['defects']:2d} "
                  f"passed={c['defects_passed_good']:2d} good={c['good']:2d} "
                  f"rejected={c['good_rejected']:2d} FAR={c['far']:.4f} REC={c['defect_recall']:.4f} FRR={c['frr']:.4f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

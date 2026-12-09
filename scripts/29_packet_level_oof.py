#!/usr/bin/env python
"""Packet-level v2 rule analysis from OOF predictions (no detector, no test).

Uses ground-truth boxes for all 67 packets to count good/defective packets;
OOF predictions cover the 56 CV packets (test is closed).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
THR = 0.70
GOOD = 4


def ci(k, n):
    if n == 0:
        return (None, None)
    return (round(float(beta.ppf(0.025, k, n - k + 1)), 4) if k else 0.0,
            round(float(beta.ppf(0.975, k + 1, n - k)), 4) if k < n else 1.0)


def main():
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    pkt_good = {p: bool((g.strand_count == GOOD).all()) for p, g in fx.groupby("packet")}
    good_all = sum(pkt_good.values())
    defect_all = len(pkt_good) - good_all

    oof = pd.read_csv(ROOT / "runs/phase4/det_final/oof_predictions.csv")
    outcomes = {}
    for pkt, g in oof.groupby("packet"):
        conf = g.maxprob.values
        pred = g.pred.values
        y = g.strand_count.values
        uncertain = conf < THR
        defect = (pred != GOOD) & (~uncertain)
        if defect.any():
            verdict = "FAIL"
        elif uncertain.any() or (y != GOOD).any() and (pred == GOOD).all() and uncertain.any():
            verdict = "REVIEW"
        else:
            verdict = "PASS"
        outcomes[pkt] = {"verdict": verdict, "good": pkt_good[pkt],
                         "any_uncertain": bool(uncertain.any()), "any_defect_pred": bool(defect.any())}

    cv_good = [p for p in outcomes if outcomes[p]["good"]]
    cv_defect = [p for p in outcomes if not outcomes[p]["good"]]
    pass_defect = [p for p in cv_defect if outcomes[p]["verdict"] == "PASS"]
    review_good = [p for p in cv_good if outcomes[p]["verdict"] == "REVIEW"]
    fail_good = [p for p in cv_good if outcomes[p]["verdict"] == "FAIL"]

    # Detector count/layout mismatches on REAL val only fold-0 model (no leak, no test).
    e2e = json.loads((ROOT / "runs/phase4/end_to_end_val_fold0.json").read_text())
    det_per = e2e["per_packet"]
    det_mismatch_good = [p["packet"] for p in det_per if p["good_packet"]
                         and (p["gt_boxes"] != p["pred_boxes"] or p["layout"] != "5x2")]
    good_val = [p["packet"] for p in det_per if p["good_packet"]]
    p_det = len(det_mismatch_good) / max(len(good_val), 1)
    p_clf = len(review_good) / max(len(cv_good), 1)
    combined = 1 - (1 - p_clf) * (1 - p_det)  # independent-ish first-order estimate

    report = {
        "threshold": THR,
        "note": "test closed; OOF predictions cover CV packets only",
        "all_67_packets": {"good": good_all, "defective": defect_all},
        "cv_oof_packets": len(outcomes),
        "cv_good": len(cv_good), "cv_defective": len(cv_defect),
        "defective_packets_pass": {
            "k": len(pass_defect), "n": len(cv_defect), "ci": ci(len(pass_defect), len(cv_defect)),
            "ids": pass_defect,
        },
        "good_packets_review": {
            "k": len(review_good), "n": len(cv_good), "ci": ci(len(review_good), len(cv_good)),
            "ids": review_good,
        },
        "good_packets_fail": {
            "k": len(fail_good), "n": len(cv_good), "ci": ci(len(fail_good), len(cv_good)),
            "ids": fail_good,
        },
        "detector_val_good_packet_mismatch": {
            "k": len(det_mismatch_good), "n": len(good_val),
            "rate": round(p_det, 4), "ci": ci(len(det_mismatch_good), len(good_val)),
            "ids": det_mismatch_good,
        },
        "good_packet_review_estimate": {
            "classifier_only": round(p_clf, 4),
            "detector_only_val": round(p_det, 4),
            "combined_first_order": round(combined, 4),
            "note": "defect prevalence is far higher in this dataset than in production; "
                    "good-packet review rate is the prevalence-independent part",
        },
    }
    out = ROOT / "runs/phase4/det_final/packet_level_oof.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

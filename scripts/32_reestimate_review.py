#!/usr/bin/env python
"""Re-estimate good-packet REVIEW rate from OOF CV + ALL 11 real val packets.

Test is closed: its aggregate mismatch rate is used descriptively only.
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
    oof = pd.read_csv(ROOT / "runs/phase4/det_final/oof_predictions.csv")
    good_pkts = {}
    for pkt, g in oof.groupby("packet"):
        if (g.strand_count == GOOD).all():
            uncertain = (g.maxprob < THR).any()
            defect_pred = ((g.pred != GOOD) & (g.maxprob >= THR)).any()
            good_pkts[pkt] = {"uncertain": bool(uncertain), "fail": bool(defect_pred),
                              "review_or_fail": bool(uncertain or defect_pred)}
    k_crop = sum(v["review_or_fail"] for v in good_pkts.values())
    n_crop = len(good_pkts)
    k_unc = sum(v["uncertain"] for v in good_pkts.values())
    k_fail = sum(v["fail"] for v in good_pkts.values())

    e2e = json.loads((ROOT / "runs/phase4/end_to_end_val_fold0.json").read_text())
    per = e2e["per_packet"]
    k_det = sum(1 for p in per if p["gt_boxes"] != p["pred_boxes"] or p["layout"] != "5x2")
    n_det = len(per)

    final = json.loads((ROOT / "runs/detector/final_eval.json").read_text())
    test_exact = final["test"]["exact_count_acc"]
    k_test_desc = round((1 - test_exact) * final["test"]["packets"])
    n_test_desc = final["test"]["packets"]

    report = {
        "threshold": THR,
        "note": "OOF CV and real val only; frozen test aggregate is descriptive only",
        "a_classifier_good_packets": {
            "source": "OOF predictions, 12 good CV packets",
            "n": n_crop, "uncertain": k_unc, "fail": k_fail,
            "review_or_fail": k_crop, "rate": round(k_crop / max(n_crop, 1), 4),
            "ci": ci(k_crop, n_crop),
            "uncertain_ci": ci(k_unc, n_crop), "fail_ci": ci(k_fail, n_crop),
        },
        "b_detector_real_val": {
            "source": "fold-0-only end-to-end, ALL 11 real val packets",
            "n": n_det, "mismatch": k_det, "rate": round(k_det / n_det, 4),
            "ci": ci(k_det, n_det),
        },
        "b_test_descriptive_only": {
            "source": "already-seen aggregate detector test eval (no new evaluation)",
            "n": n_test_desc, "mismatch": k_test_desc,
            "rate": round(k_test_desc / n_test_desc, 4), "ci": ci(k_test_desc, n_test_desc),
        },
        "c_combined": {
            "first_order_review_or_fail": round(
                1 - (1 - k_crop / max(n_crop, 1)) * (1 - k_det / n_det), 4),
            "note": "combines (a) and (b); each part has its own interval above",
        },
        "prevalence_note": "Good-packet review/fail is the prevalence-independent cost. In production, "
                           "where defect prevalence is far below this dataset's 54/67, almost all "
                           "packets are good, so the overall review rate approaches the good-packet "
                           "rate above; the small good-packet samples make it very uncertain.",
    }
    out = ROOT / "runs/phase4/det_final/review_rate_reestimate.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

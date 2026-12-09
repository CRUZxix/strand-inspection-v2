#!/usr/bin/env python
"""Phase 4: threshold analysis on out-of-fold CV predictions + Clopper-Pearson CIs.

REVIEW is triggered when maxprob < conf threshold (or margin < margin threshold).
FAR counts only defects actually passed as GOOD; REVIEW defects are not passes.
No frozen-test predictions are recomputed here — test counts come from saved files.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
GOOD = 4


def ci(k, n, alpha=0.05):
    """Clopper-Pearson exact 95% interval for a binomial proportion k/n."""
    if n == 0:
        return (None, None)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def evaluate(y, pred, mp, mg, conf_thr, margin_thr):
    review = (mp < conf_thr) | (mg < margin_thr)
    is_good, is_def = y == GOOD, y != GOOD
    passed = (~review) & (pred == GOOD)
    flagged = review | (pred != GOOD)
    d, g = is_def.sum(), is_good.sum()
    return {
        "defects": int(d), "good": int(g),
        "defects_passed_good": int((passed & is_def).sum()),
        "defects_caught_or_review": int((flagged & is_def).sum()),
        "good_rejected_or_review": int((flagged & is_good).sum()),
        "review_crops": int(review.sum()), "total_crops": int(len(y)),
        "far": round(float((passed & is_def).sum() / max(d, 1)), 4),
        "defect_recall": round(float((flagged & is_def).sum() / max(d, 1)), 4),
        "review_rate": round(float(review.mean()), 4),
        "frr": round(float((flagged & is_good).sum() / max(g, 1)), 4),
    }


def main():
    oof = pd.read_csv(ROOT / "runs/phase4/det_final/oof_predictions.csv")
    keep = oof.label_uncertain == 0
    o = oof[keep]
    y, pred = o.strand_count.values, o.pred.values
    mp, mg = o.maxprob.values, o.margin.values

    conf_rows = [dict(kind="conf", threshold=round(t, 2),
                      **evaluate(y, pred, mp, mg, t, 0.0))
                 for t in np.arange(0.30, 0.96, 0.05)]
    margin_rows = [dict(kind="margin", threshold=round(t, 2),
                        **evaluate(y, pred, mp, mg, 0.0, t))
                   for t in np.arange(0.0, 0.65, 0.05)]

    # Selection rule: among settings with <=10% crop review rate, lowest FAR;
    # tie-break by lower review rate. FAR is the safety-critical metric.
    eligible = [r for r in conf_rows if r["review_rate"] <= 0.10]
    chosen = min(eligible, key=lambda r: (r["far"], r["review_rate"], r["threshold"])) \
        if eligible else min(conf_rows, key=lambda r: (r["far"], r["review_rate"]))
    thr = chosen["threshold"]

    # Good val packets sent to REVIEW at the chosen threshold (fold-0-only model,
    # no leakage into val).
    e2e = json.loads((ROOT / "runs/phase4/end_to_end_val_fold0.json").read_text())
    good_pkts = [p for p in e2e["per_packet"] if p["good_packet"]]
    good_review = [p for p in good_pkts if p["min_confidence"] is not None
                   and p["min_confidence"] < thr]

    rec = json.loads((ROOT / "runs/phase4/test_reconciliation.json").read_text())
    test_ens = rec["three_way"]["new_model_corrected_labels"]["full"]
    test_single = rec["final_single_checkpoint"]

    report = {
        "note": "thresholds chosen on out-of-fold CV only; test counts from saved files",
        "conf_threshold_grid": conf_rows, "margin_grid": margin_rows,
        "chosen_conf_threshold": thr,
        "chosen_cv_metrics": chosen,
        "good_val_packets": len(good_pkts),
        "good_val_packets_review_at_chosen_threshold": len(good_review),
        "confidence_intervals_95": {
            "cv_oof_FAR": {"k": chosen["defects_passed_good"], "n": chosen["defects"],
                           "ci": ci(chosen["defects_passed_good"], chosen["defects"])},
            "cv_oof_defect_recall": {"k": chosen["defects_caught_or_review"], "n": chosen["defects"],
                                     "ci": ci(chosen["defects_caught_or_review"], chosen["defects"])},
            "test_ensemble_FAR": {"k": test_ens["defects_passed_good"], "n": test_ens["defects"],
                                  "ci": ci(test_ens["defects_passed_good"], test_ens["defects"])},
            "test_ensemble_defect_recall": {"k": test_ens["defects_caught"], "n": test_ens["defects"],
                                            "ci": ci(test_ens["defects_caught"], test_ens["defects"])},
            "test_single_FAR": {"k": test_single["defects_passed_good"], "n": test_single["defects"],
                                "ci": ci(test_single["defects_passed_good"], test_single["defects"])},
            "test_single_defect_recall": {"k": test_single["defects_caught"], "n": test_single["defects"],
                                          "ci": ci(test_single["defects_caught"], test_single["defects"])},
        },
    }
    out = ROOT / "runs/phase4/det_final/threshold_analysis.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("CONF GRID: threshold  FAR   recall  review_rate (defects/good)")
    for r in conf_rows:
        print(f"  {r['threshold']:.2f}  {r['far']:.4f}  {r['defect_recall']:.4f}  "
              f"{r['review_rate']:.4f}  ({r['defects']}/{r['good']})")
    print("\nMARGIN GRID:")
    for r in margin_rows:
        print(f"  {r['threshold']:.2f}  {r['far']:.4f}  {r['defect_recall']:.4f}  {r['review_rate']:.4f}")
    print(f"\nCHOSEN CONF THRESHOLD = {thr} -> {chosen}")
    print(f"Good val packets sent to REVIEW: {len(good_review)}/{len(good_pkts)}")
    print("\nClopper-Pearson 95% CIs:")
    for k, v in report["confidence_intervals_95"].items():
        print(f"  {k}: {v['k']}/{v['n']} -> {v['ci']}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

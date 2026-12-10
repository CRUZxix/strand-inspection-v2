#!/usr/bin/env python
"""D4: one validation table from saved val/OOF outputs. Test is closed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p, default=None):
    f = ROOT / p
    return json.loads(f.read_text()) if f.exists() else default


def main():
    det = load("runs/detector/final_eval.json", {})
    thr = load("runs/phase4/det_final/threshold_analysis.json", {})
    cv = load("runs/phase4/det_final/cv_summary.json", {})
    packet = load("runs/phase4/det_final/review_rate_reestimate.json", {})
    orient = load("runs/val_eval/orientation_v2.json", {})
    lat = load("runs/phase4/det_final/latency_optimized.json", {})
    dis = load("runs/val_eval/disagreement_rule.json", {})

    rows = [
        ("Detector val exact-count (conf .45/iou .5)",
         det.get("val", {}).get("exact_count_acc"), "real val", "not tuned on test"),
        ("Detector val mAP50-95", det.get("val", {}).get("mAP50_95"), "real val", ""),
        ("Classifier CV OOF FAR", thr.get("confidence_intervals_95", {}).get("cv_oof_FAR", {}).get("k"),
         "OOF CV", "threshold 0.70 selected on same OOF data -> optimistic"),
        ("Classifier CV OOF defect recall", thr.get("confidence_intervals_95", {}).get("cv_oof_defect_recall", {}).get("k"),
         "OOF CV", "optimistic"),
        ("Classifier CV OOF FRR", None, "OOF CV", "see threshold_analysis.json"),
        ("Packet good REVIEW-or-FAIL estimate", packet.get("c_combined", {}).get("first_order_review_or_fail"),
         "OOF CV + real val", "12 good CV, 11 val packets"),
        ("Rotation-choice accuracy", orient.get("report", {}).get("accuracy"),
         "real val x rotations x EXIF", "optimistic only if threshold/margin tuned on same data"),
        ("Upright val flagged ambiguous", orient.get("report", {}).get("upright_ambiguous_share"),
         "real val", "target near 0%"),
        ("v2 latency median (single / ensemble ms)",
         f"{lat.get('total_ms', {}).get('single', {}).get('median')} / "
         f"{lat.get('total_ms', {}).get('ensemble', {}).get('median')}",
         "real val CPU", "optimised pipeline"),
        ("Disagreement rule FAR with proxy", dis.get("with_disagreement_rule", {}).get("far"),
         "real val (proxy)", "models 1-4 trained on val fold 0"),
    ]
    print("| Metric | Value | Data | Caveat |")
    print("|---|---:|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    out = ROOT / "docs/FINAL_VALIDATION.md"
    out.write_text("# Final validation (val + OOF only; test closed)\n\n"
                   "| Metric | Value | Data | Caveat |\n|---|---:|---|---|\n" +
                   "\n".join(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows) +
                   "\n\nAll figures are from saved outputs; no new test evaluation was performed.\n",
                   encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

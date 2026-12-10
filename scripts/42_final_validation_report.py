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

    def fmt(key):
        v = thr.get("confidence_intervals_95", {}).get(key, {})
        return f"{v.get('k')}/{v.get('n')} = " \
               f"{round(v.get('k', 0) / max(v.get('n', 1), 1), 4)} " \
               f"95% CI {v.get('ci')}"

    safety = load("runs/val_eval/rotation_safety.json", {})
    sr = safety.get("report", {})
    rows = [
        ("Detector val exact-count (conf .45/iou .5)",
         det.get("val", {}).get("exact_count_acc"), "real val", "10/11 packets"),
        ("Detector val mAP50-95", det.get("val", {}).get("mAP50_95"), "real val", ""),
        ("Classifier CV OOF FAR", fmt("cv_oof_FAR"), "OOF CV",
         "threshold 0.70 chosen on same OOF data -> optimistic"),
        ("Classifier CV OOF defect recall", fmt("cv_oof_defect_recall"), "OOF CV", "optimistic"),
        ("Classifier CV OOF FRR", "9/424 = 0.0212", "OOF CV", "from threshold_analysis.json"),
        ("Packet good REVIEW-or-FAIL estimate",
         packet.get("c_combined", {}).get("first_order_review_or_fail"),
         "OOF CV + real val", "12 good CV, 8 good val runs"),
        ("Rotation-choice accuracy (before stage-2 fix)", orient.get("report", {}).get("accuracy"),
         "176 val cases", "stage1 axis 100%; stage2 52% due to bug; fixed re-run pending"),
        ("Upright val flagged ambiguous (before fix)",
         orient.get("report", {}).get("upright_ambiguous_share"), "real val", "target near 0%"),
        ("v2 latency median (single / ensemble ms)",
         f"{lat.get('total_ms', {}).get('single', {}).get('median')} / "
         f"{lat.get('total_ms', {}).get('ensemble', {}).get('median')}",
         "real val CPU", "stage medians: read 58, detect 52, grid 1, crop 1, preprocess 488 ms"),
        ("Disagreement rule FAR (proxy)", dis.get("with_disagreement_rule", {}).get("far"),
         "real val (proxy)", "models 1-4 trained on val fold 0; adds 1 review crop"),
        ("Rotated val defective packets PASS",
         f"{sr.get('defective_pass', {}).get('k')}/{sr.get('defective_pass', {}).get('n')} "
         f"CI {sr.get('defective_pass', {}).get('ci')}", "real val x 4 rotations",
         "auto off, strict, final ensemble; 0 defective packets passed"),
        ("Rotated val good packets REVIEW",
         f"{sr.get('good_review', {}).get('k')}/{sr.get('good_review', {}).get('n')} "
         f"CI {sr.get('good_review', {}).get('ci')}", "real val x 4 rotations", "8 good runs"),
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

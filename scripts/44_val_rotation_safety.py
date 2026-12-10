#!/usr/bin/env python
"""Safety evidence: 11 real val photos x 4 rotations, auto off, strict, ensemble.

No test data. Reports defective-packet PASS and good-packet PASS/REVIEW with
Clopper-Pearson intervals.
"""
import json
import sys
from pathlib import Path

from PIL import Image
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import inspect_packet_v2, load_product  # noqa: E402


def ci(k, n):
    if n == 0:
        return (None, None)
    return (round(float(beta.ppf(0.025, k, n - k + 1)), 4) if k else 0.0,
            round(float(beta.ppf(0.975, k + 1, n - k)), 4) if k < n else 1.0)


def main():
    import pandas as pd
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    good_pkt = {p: bool((g.strand_count == 4).all()) for p, g in fx.groupby("packet")}
    product = dict(load_product("default"), auto_orient=False)
    rows = []
    for p in sorted((ROOT / "data_build/yolo/images/val").glob("*.jpg")):
        base = Image.open(p).convert("RGB")
        for rot in (0, 90, 180, 270):
            im = base.rotate(rot, expand=True) if rot else base
            r = inspect_packet_v2(im, product=product)
            rows.append({"packet": p.stem, "rotation": rot, "good_packet": good_pkt[p.stem],
                         "detected": r["detected_count"], "layout": r["layout"],
                         "rotation_deg": r["rotation_deg"], "orientation_ambiguous": r["orientation_ambiguous"],
                         "verdict": r["packet_verdict"], "reasons": r["reasons"]})
            print(f"{p.stem[-12:]} rot={rot:3d} n={r['detected_count']:2d} {r['layout']:8s} "
                  f"{r['packet_verdict']:6s} {r['reasons']}", flush=True)
    defects = [r for r in rows if not r["good_packet"]]
    goods = [r for r in rows if r["good_packet"]]
    d_pass = [r for r in defects if r["verdict"] == "PASS"]
    g_pass = [r for r in goods if r["verdict"] == "PASS"]
    g_review = [r for r in goods if r["verdict"] == "REVIEW"]
    report = {
        "note": "real val only, auto_orient off, strict mode, final ensemble; test closed",
        "n_runs": len(rows), "defective_runs": len(defects), "good_runs": len(goods),
        "defective_pass": {"k": len(d_pass), "n": len(defects), "ci": ci(len(d_pass), len(defects)),
                           "cases": [f"{r['packet']} rot{r['rotation']}" for r in d_pass]},
        "good_pass": {"k": len(g_pass), "n": len(goods), "ci": ci(len(g_pass), len(goods))},
        "good_review": {"k": len(g_review), "n": len(goods), "ci": ci(len(g_review), len(goods))},
        "verdicts_by_rotation": {
            str(rot): {v: sum(1 for r in rows if r["rotation"] == rot and r["verdict"] == v)
                       for v in ("PASS", "FAIL", "REVIEW")} for rot in (0, 90, 180, 270)},
        "detected_count_by_rotation": {
            str(rot): [r["detected"] for r in rows if r["rotation"] == rot] for rot in (0, 90, 180, 270)},
    }
    out = ROOT / "runs/val_eval/rotation_safety.json"
    out.write_text(json.dumps({"report": report, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

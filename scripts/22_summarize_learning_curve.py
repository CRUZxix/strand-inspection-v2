#!/usr/bin/env python
"""Summarise the 25/50/75/100% training-packet learning curve (val fold 0)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = []
for pct in (25, 50, 75, 100):
    # frac=1.0 is tagged without a suffix (same model/seed as CV fold 0).
    name = f"enh_v2_val0_f{pct:02d}" if pct < 100 else "enh_v2_val0"
    p = ROOT / f"runs/phase4/{name}/metrics.json"
    if not p.exists():
        print(f"missing {p}")
        continue
    r = json.loads(p.read_text())["result"]
    ROWS.append({
        "frac": pct / 100,
        "packets": pct / 100 * 44,
        "accuracy": round(r["accuracy"], 4),
        "macro_f1": round(r["macro_f1"], 4),
        "defect_recall": round(r["defect_recall"], 4),
        "far": round(r["false_acceptance_rate"], 4),
        "epoch": r["epoch"],
    })
print(f"{'frac':>5} {'packets':>8} {'accuracy':>9} {'macro_f1':>9} {'def recall':>10} {'FAR':>7} {'epoch':>5}")
for r in ROWS:
    print(f"{r['frac']:>5.2f} {r['packets']:>8.0f} {r['accuracy']:>9.4f} {r['macro_f1']:>9.4f} "
          f"{r['defect_recall']:>10.4f} {r['far']:>7.4f} {r['epoch']:>5}")
out = ROOT / "runs/phase4/det_final/learning_curve.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(ROWS, indent=2), encoding="utf-8")
print(f"Wrote {out}")

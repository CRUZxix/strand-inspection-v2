#!/usr/bin/env python
"""Diagnose the 52% orientation accuracy: confusion matrix, stage 1 vs stage 2.

Reads saved val calibration rows. No new inference and no tuning.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "runs/val_eval/orientation_v2.json").read_text())["rows"]
ROT = (0, 90, 180, 270)

conf = np.zeros((4, 4), int)
for r in rows:
    conf[ROT.index(r["expected_rotation"]), ROT.index(r["chosen_rotation"])] += 1
print("Confusion matrix (rows=true inverse rotation, cols=chosen):")
print(f"{'':>8}" + "".join(f"{c:>8}" for c in ROT))
for i, t in enumerate(ROT):
    print(f"{t:>8}" + "".join(f"{v:>8}" for v in conf[i]))

# Stage 1: did it pick the right axis group?
axis_ok = []
stage2_ok = []
for r in rows:
    exp_axis = 0 if r["expected_rotation"] in (0, 180) else 1
    got_axis = 0 if r["chosen_rotation"] in (0, 180) else 1
    axis_ok.append(exp_axis == got_axis)
    if exp_axis == got_axis:
        # Within-axis accuracy: correct exact rotation among the two candidates.
        stage2_ok.append(r["correct"])
print(f"\nstage1 (axis) accuracy: {np.mean(axis_ok):.4f} ({sum(axis_ok)}/{len(axis_ok)})")
print(f"stage2 (exact choice given correct axis): {np.mean(stage2_ok):.4f} "
      f"({sum(stage2_ok)}/{len(stage2_ok)})")
ok = [r["margin"] for r in rows if r["correct"]]
bad = [r["margin"] for r in rows if not r["correct"]]
print(f"margin correct: median {np.median(ok):.4f} p05 {np.percentile(ok,5):.4f} n {len(ok)}")
print(f"margin wrong:   median {np.median(bad):.4f} p95 {np.percentile(bad,95):.4f} n {len(bad)}")
print("chosen rotations:", dict(Counter(r["chosen_rotation"] for r in rows)))
print("expected rotations:", dict(Counter(r["expected_rotation"] for r in rows)))

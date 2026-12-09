"""Order-agnostic grid assignment for detected component boxes (Phase 3).

Takes arbitrary [x1, y1, x2, y2] boxes, estimates the dominant orientation,
clusters centres into rows (gaps relative to median box size), sorts within
each row, and infers the grid dimensions (e.g. '5x2', '3x3', '1x10', or
'irregular' for scattered layouts).
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _estimate_orientation(centres: np.ndarray, med_size: float) -> float:
    """Estimate dominant grid angle in degrees within [-45, 45]."""
    n = len(centres)
    if n < 3:
        return 0.0
    angles: List[float] = []
    max_dist = 3.0 * med_size
    for i in range(n):
        diffs = centres - centres[i]
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        order = np.argsort(dists)
        # Use up to 3 nearest neighbours within local neighbourhood
        for j in order[1:4]:
            if dists[j] < 1e-3 or dists[j] > max_dist:
                continue
            ang = float(np.degrees(np.arctan2(diffs[j, 1], diffs[j, 0])))
            # Fold modulo 90 deg into [-45, 45)
            ang = ((ang + 45.0) % 90.0) - 45.0
            angles.append(ang)
    if not angles:
        return 0.0
    # Circular median on 4x angle (90-deg periodicity -> 360-deg circle)
    rad4 = np.deg2rad(np.array(angles) * 4.0)
    mean_ang = float(np.degrees(np.arctan2(np.sin(rad4).mean(), np.cos(rad4).mean()))) / 4.0
    return mean_ang


def _cluster_1d(values: np.ndarray, gap_thr: float) -> List[List[int]]:
    """Cluster indices by 1D coordinate using consecutive gaps > gap_thr."""
    order = np.argsort(values)
    clusters: List[List[int]] = [[int(order[0])]]
    for idx in order[1:]:
        idx = int(idx)
        if values[idx] - values[clusters[-1][-1]] > gap_thr:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)
    return clusters


def assign_grid(boxes: Sequence[Sequence[float]]) -> Dict:
    """Assign (row, col) 1-indexed grid coordinates to detected boxes.

    Args:
        boxes: Sequence of [x1, y1, x2, y2] bounding boxes.

    Returns:
        dict with:
            assignments: list of {index, bbox, row, col, position} in input order
            rows: int
            cols: int
            layout: str (e.g. '5x2', '3x3', '1x10', or 'irregular')
            angle_deg: float
    """
    n = len(boxes)
    if n == 0:
        return {"assignments": [], "rows": 0, "cols": 0, "layout": "0x0", "angle_deg": 0.0}
    if n == 1:
        b = [float(v) for v in boxes[0][:4]]
        return {
            "assignments": [{"index": 0, "bbox": b, "row": 1, "col": 1, "position": "R1C1"}],
            "rows": 1,
            "cols": 1,
            "layout": "1x1",
            "angle_deg": 0.0,
        }

    arr = np.array([b[:4] for b in boxes], dtype=float)
    cx = (arr[:, 0] + arr[:, 2]) * 0.5
    cy = (arr[:, 1] + arr[:, 3]) * 0.5
    bw = np.maximum(arr[:, 2] - arr[:, 0], 1e-6)
    bh = np.maximum(arr[:, 3] - arr[:, 1], 1e-6)
    centres = np.column_stack([cx, cy])

    med_w = float(np.median(bw))
    med_h = float(np.median(bh))
    angle_deg = _estimate_orientation(centres, max(med_w, med_h))

    # Rotate centres by -angle_deg so grid axes align with (u, v)
    rad = np.deg2rad(-angle_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    u = cx * c - cy * s
    v = cx * s + cy * c

    # Effective box dimensions along u and v axes
    eff_u = abs(c) * med_w + abs(s) * med_h
    eff_v = abs(s) * med_w + abs(c) * med_h

    row_clusters = _cluster_1d(v, gap_thr=0.45 * eff_v)
    col_clusters = _cluster_1d(u, gap_thr=0.45 * eff_u)

    # Cluster columns first. Real detector boxes overlap heavily, so global row
    # clustering merges staggered rows; rows must be clustered per column.
    gap_u = 0.45 * eff_u
    gap_v = 0.45 * eff_v
    col_of_idx: Dict[int, int] = {}
    for c_idx, grp in enumerate(col_clusters, start=1):
        for idx in grp:
            col_of_idx[idx] = c_idx

    per_col = []
    for c_idx, grp in enumerate(col_clusters, start=1):
        # _cluster_1d returns positions within the subset; map back to originals.
        groups = [[int(grp[pos]) for pos in g] for g in _cluster_1d(v[grp], gap_thr=gap_v)]
        centres = [float(np.median(v[g])) for g in groups]
        u_centre = float(np.median(u[grp]))
        per_col.append({"col": c_idx, "groups": groups, "centres": centres, "u_centre": u_centre})

    # Reference column = the one with the most rows; other columns are aligned
    # to its row centres by nearest position (tolerates staggered columns and
    # a missing slot in one column).
    ref = max(per_col, key=lambda x: len(x["centres"]))
    ref_centres = ref["centres"]
    pitch = float(np.median(np.diff(sorted(ref_centres)))) if len(ref_centres) > 1 else eff_v
    tol = max(0.7 * pitch, 0.45 * eff_v)

    assignments_by_idx: Dict[int, Dict] = {}
    has_collision = False
    for pc in per_col:
        used_rows = set()
        for gi, (grp, centre) in enumerate(zip(pc["groups"], pc["centres"])):
            if ref_centres:
                dists = [abs(centre - rc) for rc in ref_centres]
                best = int(np.argmin(dists))
                row = best + 1 if dists[best] <= tol else len(ref_centres) + 1
            else:
                row = gi + 1
            if row in used_rows:
                has_collision = True
            used_rows.add(row)
            for idx in grp:
                assignments_by_idx[int(idx)] = {
                    "index": int(idx),
                    "bbox": [float(val) for val in arr[idx]],
                    "row": row,
                    "col": pc["col"],
                    "position": f"R{row}C{pc['col']}",
                }

    n_rows = len(ref_centres)
    n_cols = len(col_clusters)

    # Scattered layouts have highly uneven gaps BETWEEN column centres (not an
    # even 1xN grid). Gaps within a column are zero and must not be counted.
    col_centres = np.sort([pc["u_centre"] for pc in per_col])
    gaps_u = np.diff(col_centres)
    uneven = bool(len(gaps_u) >= 3 and np.std(gaps_u) > 0.6 * max(float(np.mean(gaps_u)), 1e-6))
    occupancy = n / max(n_rows * n_cols, 1)
    is_irregular = (has_collision or uneven or n_rows < 1 or
                    (n >= 4 and occupancy < 0.50 and n_rows > 1))

    layout_str = "irregular" if is_irregular else f"{n_rows}x{n_cols}"
    assignments = [assignments_by_idx.get(i, {
        "index": i, "bbox": [float(val) for val in arr[i]],
        "row": 0, "col": 0, "position": "?",
    }) for i in range(n)]
    return {
        "assignments": assignments,
        "rows": n_rows,
        "cols": n_cols,
        "layout": layout_str,
        "angle_deg": round(angle_deg, 2),
    }

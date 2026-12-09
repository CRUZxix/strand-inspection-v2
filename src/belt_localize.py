"""Per-belt connected-component localiser (helper for fixing grid failures).

Keeps src/localize.py untouched. Finds connected belt blobs per column,
drops stray background blobs (e.g. clips/wires separated by a large gap),
and builds the 5x2 boxes over the true extent of all component blobs.
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.localize import _extent, belt_mask, solid_background_present


def _filter_column_blobs(
    mask_col: np.ndarray,
    mh: int,
    min_area_frac: float = 0.002,
    max_gap_frac: float = 0.18,
) -> List[Tuple[int, int, int]]:
    """Find belt blobs in one column and drop isolated stray background blobs.

    Returns list of (y_top, y_bottom, area) sorted top-to-bottom.
    """
    cw = mask_col.shape[1]
    kx = max(5, int(cw * 0.15))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3))
    closed = cv2.morphologyEx(mask_col.astype(np.uint8), cv2.MORPH_CLOSE, ker)

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    min_area = min_area_frac * mh * cw
    blobs = [
        (int(stats[i, 1]), int(stats[i, 1] + stats[i, 3]), int(stats[i, 4]))
        for i in range(1, n_lbl)
        if stats[i, 4] >= min_area
    ]
    if not blobs:
        return []
    blobs.sort(key=lambda b: b[0])

    # Group blobs into clusters separated by > max_gap_frac * mh; keep largest-area cluster
    max_gap = max_gap_frac * mh
    clusters: List[List[Tuple[int, int, int]]] = [[blobs[0]]]
    for b in blobs[1:]:
        prev_bottom = max(x[1] for x in clusters[-1])
        if b[0] - prev_bottom > max_gap:
            clusters.append([b])
        else:
            clusters[-1].append(b)

    best_cluster = max(clusters, key=lambda cl: sum(x[2] for x in cl))
    return best_cluster


def localize_per_belt(
    image: Image.Image,
    n_cols: int = 2,
    n_rows: int = 5,
    overlap: float = 0.72,
    col_overlap: float = 0.08,
    trim: float = 0.01,
) -> Tuple[List[Dict], Dict]:
    """Localise components using per-column connected belt blobs.

    Returns (components, info) in the same format as src/localize.grid_components
    with 0-1000 normalised [x1, y1, x2, y2] boxes.
    """
    table = solid_background_present(image)
    mask = belt_mask(image, max_side=1000, reject_solid=table).astype(np.uint8)
    mh, mw = mask.shape
    coverage = float(mask.mean())
    if coverage < 0.01:
        raise ValueError("could not find yellow belts (check lighting/rotation)")

    col_profile = mask.sum(0).astype(float)
    x0, x1 = _extent(col_profile, trim, 1.0 - trim)
    if x1 - x0 < 50:
        raise ValueError("belt region too narrow")

    edges = [x0 + (x1 - x0) * i / n_cols for i in range(n_cols + 1)]
    components: List[Dict] = []
    col_y_ranges: List[List[float]] = []

    for c in range(n_cols):
        bx0, bx1 = int(edges[c]), int(edges[c + 1])
        bw = bx1 - bx0
        # Use inner 80% of column width to avoid staggered-neighbour overlap when finding y extent
        inner_pad = max(1, int(0.10 * bw))
        inner_col = mask[:, bx0 + inner_pad : max(bx0 + inner_pad + 1, bx1 - inner_pad)]
        blobs = _filter_column_blobs(inner_col, mh)

        if blobs:
            y0 = min(b[0] for b in blobs)
            y1 = max(b[1] for b in blobs)
        else:
            rp = mask[:, bx0:bx1].sum(1).astype(float)
            y0, y1 = _extent(rp)

        col_y_ranges.append([round(1000 * y0 / mh, 1), round(1000 * y1 / mh, 1)])

        cx0, cx1 = bx0, bx1
        if c > 0:
            cx0 = max(0, int(cx0 - col_overlap * bw))
        if c < n_cols - 1:
            cx1 = min(mw, int(cx1 + col_overlap * bw))

        height_total = max(1, y1 - y0)
        h = height_total / (1 + (n_rows - 1) * overlap)
        pitch = h * overlap
        for r in range(n_rows):
            top = y0 + r * pitch
            bbox = [
                1000.0 * cx0 / mw,
                1000.0 * top / mh,
                1000.0 * cx1 / mw,
                1000.0 * (top + h) / mh,
            ]
            bbox = [max(0.0, min(1000.0, v)) for v in bbox]
            components.append({
                "bbox": bbox,
                "row": r + 1,
                "col": c + 1,
                "position": f"R{r + 1}C{c + 1}",
            })

    info = {
        "table_mode": table,
        "belt_coverage": round(coverage, 4),
        "column_y_ranges": col_y_ranges,
    }
    return components, info

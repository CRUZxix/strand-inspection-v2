"""Match detected boxes to crop labels by inferred (row, col), never by list index.

YOLO label files in this repo are written COLUMN-major (C1 rows 1-5, then C2
rows 1-5), while dataset CSVs are ROW-major (R1C1, R1C2, ...). Matching by index
silently swaps positions; this module always uses the inferred grid coordinates.
"""
from typing import Dict, List, Sequence

from src.layout import assign_grid


def match_boxes_to_labels(
    boxes: Sequence[Sequence[float]],
    labels: Sequence[Dict],
) -> Dict:
    """Match detector boxes to label rows on (row, col).

    Args:
        boxes: pixel [x1, y1, x2, y2] detections (any input order).
        labels: rows with at least 'row' and 'col' keys (any input order).

    Returns:
        dict with matches (box_index, row, col, bbox, label), extra_boxes and
        missing_labels, plus the inferred layout string.
    """
    grid = assign_grid(boxes)
    by_rc: Dict[tuple, Dict] = {}
    for lab in labels:
        key = (int(lab["row"]), int(lab["col"]))
        if key in by_rc:
            raise ValueError(f"duplicate label position {key}")
        by_rc[key] = lab

    used: set = set()
    matches, extra = [], []
    for a in grid["assignments"]:
        key = (int(a["row"]), int(a["col"]))
        if key in by_rc and key not in used:
            used.add(key)
            matches.append({
                "box_index": int(a["index"]), "row": key[0], "col": key[1],
                "bbox": list(a["bbox"]), "label": by_rc[key],
            })
        else:
            extra.append(a)
    missing = [lab for key, lab in by_rc.items() if key not in used]
    return {
        "matches": matches, "extra_boxes": extra, "missing_labels": missing,
        "layout": grid["layout"], "angle_deg": grid["angle_deg"],
    }

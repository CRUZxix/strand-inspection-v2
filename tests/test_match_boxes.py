"""Guard: match boxes to labels by (row, col), not by list order.

The YOLO labels are column-major (C1R1..C1R5, C2R1..C2R5); the CSV is row-major
(R1C1, R1C2, ...). A regression here would silently feed the wrong strand-count
labels to the classifier.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.match_boxes import match_boxes_to_labels  # noqa: E402


def grid_boxes(rows=5, cols=2, bw=180.0, bh=90.0, px=210.0, py=110.0, column_major=False):
    """Build boxes and labels; boxes in column-major order like YOLO labels."""
    boxes = []
    labels = []
    order = [(r, c) for c in range(1, cols + 1) for r in range(1, rows + 1)] if column_major \
        else [(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)]
    for r, c in order:
        cx, cy = c * px, r * py
        boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        labels.append({"packet": "PKT", "row": r, "col": c, "position": f"R{r}C{c}"})
    return boxes, labels


class TestMatchBoxes(unittest.TestCase):
    def test_column_major_boxes_row_major_labels(self):
        """The exact failure mode: YOLO order C1R1..C2R5 vs CSV order R1C1..R5C2."""
        boxes, labels = grid_boxes(column_major=True)
        out = match_boxes_to_labels(boxes, labels)
        self.assertEqual(len(out["matches"]), 10)
        self.assertEqual(out["extra_boxes"], [])
        self.assertEqual(out["missing_labels"], [])
        self.assertEqual(out["layout"], "5x2")
        for m in out["matches"]:
            self.assertEqual((m["row"], m["col"]), (m["label"]["row"], m["label"]["col"]))
            self.assertEqual(m["label"]["position"], f"R{m['row']}C{m['col']}")

    def test_row_major_boxes_row_major_labels(self):
        boxes, labels = grid_boxes(column_major=False)
        out = match_boxes_to_labels(boxes, labels)
        self.assertEqual([(m["row"], m["col"]) for m in out["matches"]],
                         [(l["row"], l["col"]) for l in labels])

    def test_missing_box_keeps_true_position(self):
        boxes, labels = grid_boxes(column_major=True)
        del boxes[2]  # C1R3 (row 3, col 1) missing
        out = match_boxes_to_labels(boxes, labels)
        self.assertEqual(len(out["matches"]), 9)
        self.assertEqual([(int(l["row"]), int(l["col"])) for l in out["missing_labels"]], [(3, 1)])

    def test_extra_box_reported(self):
        boxes, labels = grid_boxes(column_major=True)
        boxes.append([50, 50, 230, 140])  # far from the grid
        out = match_boxes_to_labels(boxes, labels)
        self.assertEqual(len(out["matches"]), 10)
        self.assertEqual(len(out["extra_boxes"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

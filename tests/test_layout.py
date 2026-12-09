"""Unit tests for src/layout.py assign_grid()."""
import random
import sys
import unittest
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.layout import assign_grid


def make_grid_boxes(
    rows: int,
    cols: int,
    bw: float = 180.0,
    bh: float = 90.0,
    pitch_x: float = 210.0,
    pitch_y: float = 110.0,
    angle_deg: float = 0.0,
    jitter: float = 0.0,
    drop_indices: Tuple[int, ...] = (),
    seed: int = 42,
) -> Tuple[List[List[float]], List[Tuple[int, int]]]:
    """Generate synthetic [x1, y1, x2, y2] boxes and their expected (row, col)."""
    rng = random.Random(seed)
    rad = np.deg2rad(angle_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))

    boxes: List[List[float]] = []
    expected_rc: List[Tuple[int, int]] = []
    idx = 0
    for r in range(rows):
        for col in range(cols):
            if idx in drop_indices:
                idx += 1
                continue
            x0 = col * pitch_x + rng.uniform(-jitter, jitter)
            y0 = r * pitch_y + rng.uniform(-jitter, jitter)
            rx = x0 * c - y0 * s + 500.0
            ry = x0 * s + y0 * c + 500.0
            boxes.append([rx - bw * 0.5, ry - bh * 0.5, rx + bw * 0.5, ry + bh * 0.5])
            expected_rc.append((r + 1, col + 1))
            idx += 1

    # Shuffle input order to test order-agnostic assignment
    paired = list(zip(boxes, expected_rc))
    rng.shuffle(paired)
    return [p[0] for p in paired], [p[1] for p in paired]


class TestAssignGrid(unittest.TestCase):
    def _assert_matches(self, boxes, expected_rc, expected_layout):
        out = assign_grid(boxes)
        self.assertEqual(out["layout"], expected_layout)
        got_rc = [(a["row"], a["col"]) for a in out["assignments"]]
        self.assertEqual(got_rc, expected_rc)

    def test_5x2(self):
        boxes, exp = make_grid_boxes(5, 2)
        self._assert_matches(boxes, exp, "5x2")

    def test_2x5(self):
        boxes, exp = make_grid_boxes(2, 5)
        self._assert_matches(boxes, exp, "2x5")

    def test_3x3(self):
        boxes, exp = make_grid_boxes(3, 3)
        self._assert_matches(boxes, exp, "3x3")

    def test_1x10(self):
        boxes, exp = make_grid_boxes(1, 10)
        self._assert_matches(boxes, exp, "1x10")

    def test_rotated_10_deg(self):
        boxes, exp = make_grid_boxes(5, 2, angle_deg=10.0)
        self._assert_matches(boxes, exp, "5x2")

    def test_rotated_30_deg(self):
        boxes, exp = make_grid_boxes(3, 3, angle_deg=-28.0, pitch_x=220.0, pitch_y=130.0)
        self._assert_matches(boxes, exp, "3x3")

    def test_missing_box(self):
        # 5x2 with R3C2 (idx=5) missing -> still 5x2 and R3C1 stays col=1, R4C2 stays (4,2)
        boxes, exp = make_grid_boxes(5, 2, drop_indices=(5,))
        self._assert_matches(boxes, exp, "5x2")

    def test_jittered_centres(self):
        boxes, exp = make_grid_boxes(4, 3, jitter=12.0, pitch_x=220.0, pitch_y=120.0)
        self._assert_matches(boxes, exp, "4x3")

    def test_staggered_columns(self):
        """Real detector boxes: columns offset vertically by ~40% of row pitch."""
        boxes, exp = make_grid_boxes(5, 2, pitch_x=220.0, pitch_y=120.0)
        # offset column 2 downward (centres are per box in row-major order)
        for i, b in enumerate(boxes):
            if i % 2 == 1:
                boxes[i] = [b[0], b[1] + 48.0, b[2], b[3] + 48.0]
        out = assign_grid(boxes)
        self.assertEqual(out["layout"], "5x2")
        got = [(a["row"], a["col"]) for a in out["assignments"]]
        self.assertEqual(got, exp)

    def test_scattered_irregular(self):
        rng = random.Random(7)
        boxes = []
        for _ in range(10):
            cx, cy = rng.uniform(100, 1400), rng.uniform(100, 1400)
            boxes.append([cx - 80, cy - 40, cx + 80, cy + 40])
        out = assign_grid(boxes)
        self.assertEqual(out["layout"], "irregular")


if __name__ == "__main__":
    unittest.main(verbosity=2)

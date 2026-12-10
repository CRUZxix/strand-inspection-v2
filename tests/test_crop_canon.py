"""Crop canonicalisation: tall crops are rotated so the long side is horizontal."""
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import canonicalise_crop  # noqa: E402


class TestCanonicaliseCrop(unittest.TestCase):
    def test_wide_crop_unchanged(self):
        c = Image.new("RGB", (200, 100), (10, 20, 30))
        out = canonicalise_crop(c)
        self.assertEqual(out.size, (200, 100))

    def test_tall_crop_rotated(self):
        c = Image.new("RGB", (100, 200), (10, 20, 30))
        c.putpixel((5, 5), (255, 0, 0))
        out = canonicalise_crop(c)
        self.assertEqual(out.size, (200, 100))
        # 90 CCW: the original top-left corner moves to the bottom-left.
        self.assertEqual(out.getpixel((5, 94)), (255, 0, 0))

    def test_square_unchanged(self):
        c = Image.new("RGB", (120, 120))
        self.assertEqual(canonicalise_crop(c).size, (120, 120))


if __name__ == "__main__":
    unittest.main(verbosity=2)

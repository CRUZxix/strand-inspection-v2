"""EXIF loading: orientations 1/3/6/8 must all give the same upright pixels."""
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_io import load_image  # noqa: E402


def original():
    """Small asymmetric upright RGB image (orientation matters)."""
    a = np.zeros((60, 100, 3), dtype=np.uint8)
    a[5:20, 10:40] = (255, 0, 0)
    a[30:55, 60:90] = (0, 255, 0)
    return Image.fromarray(a)


def stored_for(upright, orientation):
    """Rotate the upright image so that exif_transpose restores it."""
    t = Image.Transpose
    inv = {1: None, 3: t.ROTATE_180, 6: t.ROTATE_90, 8: t.ROTATE_270}
    return upright if inv[orientation] is None else upright.transpose(inv[orientation])


def with_orientation(img, orientation):
    exif = img.getexif()
    exif[274] = orientation
    buf = io.BytesIO()
    img.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


class TestLoadImage(unittest.TestCase):
    def test_orientations(self):
        up = original()
        expected = np.asarray(up)
        for o in (1, 3, 6, 8):
            data = with_orientation(stored_for(up, o), o)
            got = np.asarray(load_image(data))
            self.assertEqual(got.shape, expected.shape, f"orientation {o}: shape")
            self.assertTrue(np.array_equal(got, expected), f"orientation {o}: pixel mismatch")

    def test_idempotent(self):
        """A second pass must not rotate again (orientation tag was consumed)."""
        up = original()
        data = with_orientation(stored_for(up, 6), 6)
        once = load_image(data)
        twice = load_image(once)
        self.assertTrue(np.array_equal(np.asarray(once), np.asarray(twice)))

    def test_rgb(self):
        data = with_orientation(stored_for(original(), 8), 8)
        self.assertEqual(load_image(data).mode, "RGB")


if __name__ == "__main__":
    unittest.main(verbosity=2)

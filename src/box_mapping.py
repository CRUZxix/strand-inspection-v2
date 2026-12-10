"""Single source of truth for mapping detector boxes between image frames.

Frames:
  displayed  = photo after load_image() (EXIF applied once), size (W, H)
  rotated    = displayed rotated by `rotation_deg` CCW with expand=True
  processing = rotated downscaled by a uniform factor (YOLO input preparation)

Detector boxes are returned in the processing frame. `map_boxes_to_display`
rescales and inverse-rotates them into the displayed frame, so crops and annotated
images always use the same coordinates.
"""
from typing import List, Sequence, Tuple

Box = Tuple[float, float, float, float]


def rotated_size(size: Tuple[int, int], rotation_deg: int) -> Tuple[int, int]:
    """Size after PIL rotate(rotation_deg, expand=True)."""
    w, h = int(size[0]), int(size[1])
    return (h, w) if rotation_deg % 180 == 90 else (w, h)


def map_boxes_to_display(
    boxes: Sequence[Sequence[float]],
    processing_size: Tuple[int, int],
    rotation_deg: int,
    display_size: Tuple[int, int],
) -> List[Box]:
    """Map xyxy boxes from the processing frame to the displayed frame.

    Args:
        boxes: xyxy boxes in processing-frame pixels.
        processing_size: (w, h) of the image the detector actually saw.
        rotation_deg: CCW degrees applied from displayed -> rotated frame.
        display_size: (w, h) of the displayed image.
    """
    deg = int(rotation_deg) % 360
    W, H = int(display_size[0]), int(display_size[1])
    rw, rh = rotated_size((W, H), deg)
    pw, ph = float(processing_size[0]), float(processing_size[1])
    sx, sy = (rw / pw if pw else 1.0), (rh / ph if ph else 1.0)

    out: List[Box] = []
    for b in boxes:
        x1, y1, x2, y2 = (float(v) * sx for v in b[:4])  # now in rotated frame
        if deg == 0:
            mapped = (x1, y1, x2, y2)
        elif deg == 180:
            mapped = (W - x2, H - y2, W - x1, H - y1)
        elif deg == 90:      # rotated(x', y') = (y, W - x)
            mapped = (W - y2, x1, W - y1, x2)
        elif deg == 270:     # rotated(x', y') = (H - y, x)
            mapped = (y1, H - x2, y2, H - x1)
        else:
            raise ValueError(f"unsupported rotation {rotation_deg}")
        out.append((mapped[0], mapped[1], mapped[2], mapped[3]))
    return out


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    bb = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    return inter / (aa + bb - inter)

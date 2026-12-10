"""Single shared image loading path: apply EXIF orientation exactly once.

Every entry point (app, scripts, server, both pipelines) must load photos through
this helper. `ImageOps.exif_transpose` removes the orientation tag, so calling
the helper again on an already-loaded image is a no-op — no double rotation.
"""
import io
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps

Source = Union[str, Path, bytes, bytearray, Image.Image]


def load_image(source: Source) -> Image.Image:
    """Return an RGB image with EXIF orientation applied once.

    Accepts a path, encoded bytes (e.g. a WebSocket frame or upload), or an
    already-open PIL image. OpenCV consumers should use `np.asarray(result)`;
    never re-open the file with cv2, which would see the original EXIF tag.
    """
    if isinstance(source, Image.Image):
        im = source
    elif isinstance(source, (bytes, bytearray)):
        im = Image.open(io.BytesIO(source))
    else:
        im = Image.open(source)
    return ImageOps.exif_transpose(im).convert("RGB")

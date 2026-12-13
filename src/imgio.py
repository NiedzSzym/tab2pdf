"""Image saving that works with non-ASCII paths on Windows."""
from pathlib import Path

import cv2
import numpy as np


def save_image(path, image):
    """Save image to path (PNG), creating parent folders if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode image for {path}")
    buffer.tofile(str(path))

def load_image(path):
    """Read an image (also from non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

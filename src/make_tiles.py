"""Cut the tablature strip into small images (tiles) for YOLO.

Tiles are cut at bar lines, so no symbol is ever split in two.
Before cutting, the strip is normalized (string gap = 24 px), so every
recording gives tiles of the same height (8 string gaps = 192 px).
Colours are normalized too: grayscale, dark ink on a white background.

Usage: python src/make_tiles.py outputs/rec01/strip.png
Result: outputs/rec01/tiles/rec01_t000.png, ... and tiles.csv
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from bars import scaled_bars
from dataset import write_tiles
from imgio import load_image, save_image
from normalize import normalize
from strings import find_strip_strings

MAX_WIDTH = 640  # px; YOLO's usual input size, so tiles are never shrunk


def normalize_look(image):
    """Make every style look alike: grayscale, dark ink on white paper.
    Not a hard black/white threshold: soft (anti-aliased) edges are kept,
    because thin arcs and slides would break apart after thresholding."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if np.median(gray) < 128:  # dark background (like rec02): invert
        gray = 255 - gray
    ink = np.percentile(gray, 1)  # the darkest 1% of pixels = ink
    paper = np.median(gray)       # most pixels are background
    out = (gray.astype(np.float32) - ink) * 255 / max(1.0, paper - ink)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)  # YOLO expects 3 channels


def tile_ranges(cuts, ink=None, max_width=MAX_WIDTH):
    """Group neighbouring measures into tiles no wider than max_width.
    cuts: sorted x positions where we may cut (bar lines + both ends).
    ink: amount of ink in every column; a measure wider than a tile is cut
    in the emptiest column of the right half of the tile (between symbols)."""
    ranges = []
    start = cuts[0]
    for previous, x in zip(cuts, cuts[1:]):
        if x - start > max_width and previous > start:
            ranges.append((start, previous))  # close the tile before this measure
            start = previous
        while x - start > max_width:  # one measure wider than a tile: split it
            end = start + max_width
            if ink is not None:
                low = start + max_width // 2
                end = low + int(np.argmin(ink[low:end + 1]))
            ranges.append((start, end))
            start = end
    if cuts[-1] - start > 0:
        ranges.append((start, cuts[-1]))
    return ranges


def cut_tiles(image, bars):
    """Cut a normalized image (strip or single view) into tiles.
    The image is already the tablature band: the ROI keeps 2 gaps above
    string 1 and 1 gap below string 6 (see roi.py), so after normalize()
    it is 8 * 24 = 192 px high. Gives it the common look, cuts at bar lines.
    bars: bar line x positions in this image (see bars.scaled_bars).
    Returns (image with the common look, [(x0, x1), ...])."""
    look = normalize_look(image)
    ink = (255 - look[:, :, 0].astype(np.int64)).sum(axis=0)  # string lines add
    cuts = sorted(set([0] + [round(x) for x in bars] + [image.shape[1]]))
    return look, tile_ranges(cuts, ink)


def main(strip_path):
    strip_path = Path(strip_path)
    name = strip_path.parent.name  # e.g. rec01
    out = strip_path.parent / "tiles"

    strip = load_image(strip_path)
    strings = find_strip_strings(strip)
    if strings is None:
        print("no strings found, stopping")
        return
    original = strip, strings  # bars are found before resizing
    strip, strings, scale = normalize(strip, strings)
    bars = scaled_bars(*original, scale)
    print(f"strip {strip.shape[1]}x{strip.shape[0]} px after scale {scale:.3f}")

    band, ranges = cut_tiles(strip, bars)
    print(f"{len(ranges)} tiles")

    rows = []
    for number, (x0, x1) in enumerate(ranges):
        file_name = f"{name}_t{number:03d}.png"
        save_image(out / file_name, band[:, x0:x1])
        rows.append([file_name, x0, x1])
    write_tiles(out, scale, strings, rows)
    widths = [x1 - x0 for x0, x1 in ranges]
    print(f"tile width: min {min(widths)}, max {max(widths)}, height {band.shape[0]}")
    print(f"done, tiles in {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rec01/strip.png")

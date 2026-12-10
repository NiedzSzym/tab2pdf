"""Cut the tablature strip into small images (tiles) for YOLO.
 
Tiles are cut at bar lines, so no symbol is ever split in two.
Before cutting, the strip is normalized (string gap = 24 px), so every
recording gives tiles of the same height (8 string gaps = 192 px).
Colours are normalized too: grayscale, dark ink on a white background.
 
Usage: python src/make_tiles.py outputs/rec01/strip.png
Result: outputs/rec01/tiles/rec01_t000.png, ... and tiles.csv
"""
import csv
import sys
from pathlib import Path
 
import cv2
import numpy as np
 
from bars import find_bars
from imgio import load_image, save_image
from normalize import normalize
from strings import find_strings
 
MAX_WIDTH = 640  # px; YOLO's usual input size
 
 
def find_strip_strings(strip, window=1600):
    """String ys for a long strip: median of find_strings over windows.
    (One pass over the whole strip fails: the strings are broken too often.)"""
    found = []
    for x in range(0, max(1, strip.shape[1] - window), window // 2):
        ys = find_strings(strip[:, x:x + window])
        if ys is not None:
            found.append(ys)
    if not found:
        return None
    return [float(y) for y in np.median(found, axis=0)]
 
 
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
 
 
def tile_ranges(cuts, max_width=MAX_WIDTH):
    """Group neighbouring measures into tiles no wider than max_width.
    cuts: sorted x positions where we may cut (bar lines + both ends)."""
    ranges = []
    start = cuts[0]
    for previous, x in zip(cuts, cuts[1:]):
        if x - start > max_width and previous > start:
            ranges.append((start, previous))  # close the tile before this measure
            start = previous
        while x - start > max_width:  # one measure wider than a tile: split it
            ranges.append((start, start + max_width))
            start += max_width
    if cuts[-1] - start > 0:
        ranges.append((start, cuts[-1]))
    return ranges
 
 
def main(strip_path):
    strip_path = Path(strip_path)
    name = strip_path.parent.name  # e.g. rec01
    out = strip_path.parent / "tiles"
 
    strip = load_image(strip_path)
    strings = find_strip_strings(strip)
    if strings is None:
        print("no strings found, stopping")
        return
    strip, strings, scale = normalize(strip, strings)
    gap = (strings[-1] - strings[0]) / 5
    print(f"strip {strip.shape[1]}x{strip.shape[0]} px after scale {scale:.3f}")
 
    # The same vertical band as the ROI: 2 gaps above string 1, 1 gap below 6.
    top = max(0, round(strings[0] - 2 * gap))
    bottom = min(strip.shape[0], round(strings[-1] + gap))
    band = normalize_look(strip[top:bottom])
    strings = [y - top for y in strings]
 
    bars = [round(x) for x, _ in find_bars(strip, [y + top for y in strings])]
    cuts = sorted(set([0] + bars + [band.shape[1]]))
    ranges = tile_ranges(cuts)
    print(f"{len(bars)} bar lines -> {len(ranges)} tiles")
 
    rows = []
    for number, (x0, x1) in enumerate(ranges):
        file_name = f"{name}_t{number:03d}.png"
        save_image(out / file_name, band[:, x0:x1])
        rows.append([file_name, x0, x1])
    with open(out / "tiles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # Enough to map a box in a tile back onto the strip later.
        writer.writerow(["# scale", f"{scale:.6f}", "top", top,
                         "strings", " ".join(f"{y:.1f}" for y in strings)])
        writer.writerow(["file", "x0", "x1"])
        writer.writerows(rows)
    widths = [x1 - x0 for x0, x1 in ranges]
    print(f"tile width: min {min(widths)}, max {max(widths)}, height {band.shape[0]}")
    print(f"done, tiles in {out}/")
 
 
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rec01/strip.png")
 
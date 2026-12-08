"""Find vertical bar lines (measure boundaries) in a clean view image."""
from pathlib import Path

import cv2
import numpy as np

from roi import binarize

BAR_HEIGHT = 0.9  # a bar line covers at least 90% of the staff height


def find_bars(view_image, strings):
    """Return a list of (x_center, width) of bar lines: vertical lines that
    cover the staff and do NOT continue above string 1 or below string 6."""
    top, bottom = round(strings[0]), round(strings[-1])
    gap = (strings[-1] - strings[0]) / 5
    binary = binarize(view_image)

    # 1) Candidates: long vertical runs inside the staff.
    staff = binary[top:bottom + 1, :]
    kernel_height = int(BAR_HEIGHT * staff.shape[0])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_height))
    mask = cv2.morphologyEx(staff, cv2.MORPH_OPEN, kernel)
    has_line = mask.max(axis=0) > 0
    candidates = []
    start = None
    for x, on in enumerate(has_line):
        if on and start is None:
            start = x
        elif not on and start is not None:
            candidates.append((start, x - 1))
            start = None
    if start is not None:
        candidates.append((start, len(has_line) - 1))

    # 2) Keep only lines that stop at the outer strings.
    above = binary[round(top - 0.3 * gap):top - 1, :]
    below = binary[bottom + 2:round(bottom + 0.3 * gap), :]
    bars = []
    for x0, x1 in candidates:
        fill_above = (above[:, x0:x1 + 1] > 0).mean(axis=0).max()
        fill_below = (below[:, x0:x1 + 1] > 0).mean(axis=0).max()
        if fill_above < 0.5 and fill_below < 0.5:
            bars.append(((x0 + x1) / 2, x1 - x0 + 1))
        # 3) Merge lines closer than half a string gap (e.g. final double bar).
    merged = []
    for x, width in bars:
        if merged and x - merged[-1][0] < 0.5 * gap + merged[-1][1]:
            previous_x, previous_width = merged.pop()
            left = previous_x - previous_width / 2
            right = x + width / 2
            merged.append(((left + right) / 2, right - left))
        else:
            merged.append((x, width))
    return merged

def staff_ink(view_image, strings, x0, x1):
    """Fraction of staff pixels in columns x0..x1 that are ink, string lines removed."""
    gap = (strings[-1] - strings[0]) / 5
    top = max(0, round(strings[0] - 0.5 * gap))
    bottom = round(strings[-1] + 0.5 * gap)
    binary = binarize(view_image)[top:bottom, x0:x1]
    if binary.size == 0:
        return 0.0
    # Strings are long horizontal runs; digits are narrower than one gap.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, round(gap)), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    ink = cv2.subtract(binary, lines)  # what is left: digits, arcs, symbols
    return float((ink > 0).mean())


def split_measures(view_image, strings, bars):
    """Return a list of (kind, x0, x1, ink); kind: 'left', 'full', 'right'."""
    gap = (strings[-1] - strings[0]) / 5
    width = view_image.shape[1]
    xs = [round(x) for x, _ in bars]
    parts = []
    if xs and xs[0] > 0.5 * gap:
        parts.append(("left", 0, xs[0]))
    for x0, x1 in zip(xs, xs[1:]):
        parts.append(("full", x0, x1))
    if xs and width - xs[-1] > 0.5 * gap:
        parts.append(("right", xs[-1], width))
    return [(kind, x0, x1, staff_ink(view_image, strings, x0, x1))
            for kind, x0, x1 in parts]

if __name__ == "__main__":
    from imgio import load_image, save_image

    STRINGS = [53.0, 79.5, 106.0, 132.5, 159.5, 185.5]
    total = 0
    for path in sorted(Path("outputs/stage2/views").glob("view_*.png")):
        image = load_image(path)
        bars = find_bars(image, STRINGS)
        measures = max(0, len(bars) - 1)
        total += measures
        parts = split_measures(image, STRINGS, bars)
        text = "  ".join(f"{kind}[{x0}-{x1}] ink={ink:.3f}" for kind, x0, x1, ink in parts)
        print(f"{path.stem}: {text}")
        preview = image.copy()
        for x, _ in bars:
            cv2.line(preview, (round(x), 0), (round(x), preview.shape[0]), (0, 0, 255), 2)
        save_image(f"outputs/stage2/bars/{path.name}", preview)
    print(f"total measures (with repeats on the last page): {total}")
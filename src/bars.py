"""Find vertical bar lines (measure boundaries) in a clean view image."""
import cv2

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


def scaled_bars(image, strings, scale):
    """Bar line x positions found on the original image, multiplied by the
    normalize() scale. Bars are always found before resizing (as in stage2):
    after shrinking, a bar line that sticks out a little past string 1 or 6
    can look like a line that continues, and would be dropped (rec14)."""
    return [x * scale for x, _ in find_bars(image, strings)]

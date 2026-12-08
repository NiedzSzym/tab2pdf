"""Estimate how far the tablature strip scrolls between consecutive views."""
from pathlib import Path

import cv2

from imgio import load_image

TEMPLATE_WIDTH = 150  # px taken from the left edge of the next view


def view_shift(previous, current, expected=None, template_width=TEMPLATE_WIDTH,
               tolerance=0.02):
    """Return (shift, score): current[:, x] shows previous[:, x + shift].
    If several positions match almost equally well (within tolerance),
    take the one closest to the expected shift."""
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    template = b[:, :template_width]
    result = cv2.matchTemplate(a, template, cv2.TM_CCOEFF_NORMED)[0]  # one row
    best = int(np.argmax(result))
    if expected is not None:
        candidates = np.where(result >= result[best] - tolerance)[0]
        best = int(candidates[np.argmin(np.abs(candidates - expected))])
    return best, float(result[best])


if __name__ == "__main__":
    import numpy as np

    from bars import find_bars
    from imgio import save_image

    STRINGS = [53.0, 79.5, 106.0, 132.5, 159.5, 185.5]
    gap = (STRINGS[-1] - STRINGS[0]) / 5
    paths = sorted(Path("outputs/stage2/views").glob("view_*.png"))
    images = [load_image(p) for p in paths]

    # Pass 1: best match for every pair; pass 2: resolve ties near the median.
    first = [view_shift(a, b)[0] for a, b in zip(images, images[1:])]
    expected = float(np.median(first))
    offsets = [0]
    for i, (a, b) in enumerate(zip(images, images[1:])):
        shift, score = view_shift(a, b, expected)
        if shift != first[i]:
            print(f"view pair {i + 1}->{i + 2}: {first[i]} corrected to {shift}")
        offsets.append(offsets[-1] + shift)

    # Paste all views into one long strip (later views overwrite the overlap).
    height, width = images[0].shape[:2]
    strip = np.full((height, offsets[-1] + width, 3), 255, dtype=np.uint8)
    for offset, image in zip(offsets, images):
        strip[:, offset:offset + width] = image
    save_image("outputs/stage2/strip.png", strip)

    # Bar lines in global coordinates; the same bar seen twice is merged.
        # Bar lines found directly on the stitched strip.
    bars = find_bars(strip, STRINGS)
    xs = [x for x, _ in bars]
    print(f"strip width: {strip.shape[1]} px")
    print(f"bars: {len(xs)}, measures: {len(xs) - 1}")

    widths = np.diff(xs)  # distance between consecutive bars
    median = np.median(widths)
    print(f"first bar at x={xs[0]:.0f}, median measure width={median:.0f}px")
    for number, (x, w) in enumerate(zip(xs, widths), start=1):
        if w > 1.6 * median or w < 0.5 * median:
            print(f"  measure {number}: x={x:.0f}  width={w:.0f}  <- unusual")

    preview = strip.copy()
    for x in xs:
        cv2.line(preview, (round(x), 0), (round(x), preview.shape[0]), (0, 0, 255), 2)
    save_image("outputs/stage2/strip_bars.png", preview)
    print("5 widest measures:")
    order = np.argsort(widths)[::-1][:5]  # indexes of the largest widths
    for i in order:
        print(f"  measure {i + 1}: x={xs[i]:.0f} - {xs[i + 1]:.0f}  width={widths[i]:.0f}")
    print("check points (code measure -> x where it starts):")
    for k in [1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 105, 110]:
        if k <= len(xs):
            print(f"  code measure {k:3d} starts at x={xs[k - 1]:.0f}")
    print(f"  last bar at x={xs[-1]:.0f}, strip ends at x={strip.shape[1]}")
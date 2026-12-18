"""Figures for section 6.3: content image of a view, and two views with their overlap.
Uses the results of stage 2 in outputs/rec01 (run main.py on rec01 first)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pipeline modules

import cv2
import numpy as np

from imgio import load_image, save_image
from stitch import content_image, view_shift
from strings import find_strip_strings

REC = Path("outputs/rec01")
FIRST, SECOND = 1, 2  # two consecutive views
OUT = Path("outputs/figures")

strings = find_strip_strings(load_image(REC / "strip.png"))
a = load_image(REC / "views" / f"view_{FIRST:02d}.png")
b = load_image(REC / "views" / f"view_{SECOND:02d}.png")

# Figure 1: a view and its content image (symbols only), black on white for print
save_image(OUT / "stitch_a_view.png", b)
save_image(OUT / "stitch_b_content.png", 255 - content_image(b, strings))

# Shift between the two views: computed again, and as stored by stage 2
shift, score = view_shift(a, b, strings)
with open(REC / "views.csv") as f:
    offsets = {int(r["view"]): int(r["offset_px"]) for r in csv.DictReader(f)}
print(f"shift {shift} px (score {score:.3f}), in views.csv: "
      f"{offsets[SECOND] - offsets[FIRST]} px")

# Figure 2: the views one above the other, the second moved by the shift;
# the overlap is tinted red in both
height, width = a.shape[:2]
gap = 20
canvas = np.full((2 * height + gap, shift + width, 3), 255, np.uint8)
canvas[:height, :width] = a
canvas[height + gap:, shift:] = b
tint = canvas.copy()
tint[:height, shift:width] = (80, 80, 255)
tint[height + gap:, shift:width] = (80, 80, 255)
canvas = cv2.addWeighted(tint, 0.25, canvas, 0.75, 0)
for x in (shift, width):
    cv2.line(canvas, (x, 0), (x, canvas.shape[0]), (0, 0, 255), 3)
save_image(OUT / "stitch_c_overlap.png", canvas)
print(f"overlap {width - shift} px, saved to {OUT}/")

# Figure 3: the same part of the stitched strip, with the seam (middle of the overlap)
strip = load_image(REC / "strip.png")
part = strip[:, offsets[FIRST]:offsets[FIRST] + shift + width].copy()
seam = shift + (width - shift) // 2
cv2.line(part, (seam, 0), (seam, part.shape[0]), (0, 0, 255), 3)
save_image(OUT / "stitch_d_strip.png", part)
print(f"seam at {seam} px")

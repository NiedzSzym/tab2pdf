"""Figures for section 6.6: playhead detection and the curve "strip x -> time".
Uses data/raw/rec01.mp4 and the results of main.py in outputs/rec01.

timing_a_frame.png - one frame of view 10 (ROI) with the found playhead (red line)
timing_b_diff.png  - pixels that differ from the clean view; the playhead is the
                     narrow band of columns changed over most of the staff height
timing_c_curve.png - strip x of every playhead sample vs time (with the playhead)
                     and the curve without the playhead (views only)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pipeline modules

import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from dataset import read_csv
from frames import read_frame_at
from imgio import load_image, save_image
from playhead import PIXEL_DIFF, find_playhead
from roi import find_video_roi
from strings import crop, find_video_strings
from timing import playhead_curve, views_curve

VIDEO = "data/raw/rec01.mp4"
REC = Path("outputs/rec01")
VIEW = 10
OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

views = read_csv(REC / "views.csv")
playhead = read_csv(REC / "playhead.csv")

# --- a/b: one frame and its difference from the clean view ---------------------
roi = find_video_roi(VIDEO)
strings = find_video_strings(VIDEO, roi)
row = next(v for v in views if int(v["view"]) == VIEW)
t = (float(row["start_s"]) + float(row["end_s"])) / 2
frame = crop(read_frame_at(VIDEO, t), roi)
clean = load_image(REC / "views" / f"view_{VIEW:02d}.png")
x = find_playhead(frame, clean, strings)
print(f"view {VIEW}, t = {t:.1f} s, playhead x = {x}")

diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                   cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)) > PIXEL_DIFF
diff_image = cv2.cvtColor(((~diff) * 255).astype("uint8"), cv2.COLOR_GRAY2BGR)  # black on white
marked = frame.copy()
if x is not None:
    for image in (marked, diff_image):
        cv2.line(image, (round(x), 0), (round(x), image.shape[0]), (0, 0, 220), 2)
save_image(OUT / "timing_a_frame.png", marked)
save_image(OUT / "timing_b_diff.png", diff_image)

# --- c: strip x -> time, with and without the playhead -------------------------
xs, times = playhead_curve(views, playhead)
vx, vt = views_curve(views)
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
plt.figure(figsize=(10, 4))
plt.scatter(times, [v / 1000 for v in xs], s=3, color="black", label="ze znacznikiem")
plt.plot(vt, [v / 1000 for v in vx], color="red", linewidth=1, label="bez znacznika (widoki)")
plt.xlabel("czas [s]")
plt.ylabel("położenie na pasku [tys. px]")
plt.gca().yaxis.set_major_formatter(comma)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "timing_c_curve.png", dpi=200)
print(f"{len(xs)} playhead samples, saved to {OUT}/")

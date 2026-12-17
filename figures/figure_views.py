"""Figures for section 6.2: ROI change over time, and one frame vs the clean view."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pipeline modules

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from frames import read_frame_at
from imgio import save_image
from roi import find_video_roi
from strings import crop
from views import CHANGE_FACTOR, clean_view_images, roi_changes, split_views

VIDEO = "data/raw/rec01.mp4"
VIEW = 10  # which view to show in the second figure
OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

roi = find_video_roi(VIDEO)
changes = roi_changes(VIDEO, roi)
views = split_views(changes)
threshold = CHANGE_FACTOR * np.median([c for _, c in changes])
print(f"{len(views)} views, threshold {threshold:.4f}")

# Figure 1: changed fraction over time with the threshold (labels in Polish)
plt.figure(figsize=(10, 3))
plt.plot([t for t, _ in changes], [c for _, c in changes], color="black", linewidth=0.8)
plt.axhline(threshold, color="red", linestyle="--", linewidth=1, label="próg zmiany")
plt.ylim(0, 0.12)  # entry/exit of the overlay (~0.95) is cut off: say so in the caption
plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
plt.xlabel("czas [s]")
plt.ylabel("ułamek zmienionych pikseli")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(OUT / "views_changes.png", dpi=200)

# Figure 2: a frame from the middle of one view vs the median image of that view
start, end = views[VIEW]
frame = crop(read_frame_at(VIDEO, (start + end) / 2), roi)
for number, image in clean_view_images(VIDEO, roi, views):
    if number == VIEW:
        clean = image
        break
half = frame.shape[1]  # full width: the playhead must be visible
save_image(OUT / "view_a_frame.png", frame[:, :half])
save_image(OUT / "view_b_median.png", clean[:, :half])
print(f"view {VIEW}: {start:.1f}-{end:.1f} s, saved to {OUT}/")

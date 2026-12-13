"""Find the playhead: the narrow vertical band that differs from the clean view."""
from pathlib import Path

import cv2
import numpy as np

PIXEL_DIFF = 25        # grey-level difference that counts as changed
MIN_COLUMN_FILL = 0.6  # changed over 60% of the staff height
MAX_WIDTH = 2.0        # wider than one string gap = not a playhead


def find_playhead(roi_image, clean_image, strings):
    """Return the playhead x in the ROI, or None."""
    top, bottom = round(strings[0]), round(strings[-1])
    gap = (strings[-1] - strings[0]) / 5
    a = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)[top:bottom + 1]
    b = cv2.cvtColor(clean_image, cv2.COLOR_BGR2GRAY)[top:bottom + 1]
    changed = cv2.absdiff(a, b) > PIXEL_DIFF
    column_fill = changed.mean(axis=0)
    columns = np.where(column_fill >= MIN_COLUMN_FILL)[0]
    if len(columns) == 0:
        return None
    # Split into runs of neighbouring columns and keep the widest one.
    runs = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
    run = max(runs, key=len)
    if len(run) > MAX_WIDTH * gap:
        return None
    return float(run.mean())


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from frames import sample_frames
    from imgio import load_image
    from strings import crop
    from views import roi_changes, split_views

    VIDEO = "data/raw/rec01.mp4"
    ROI = (0, 851, 1660, 213)
    STRINGS = [53.0, 79.5, 106.0, 132.5, 159.5, 185.5]

    views = split_views(roi_changes(VIDEO, ROI))
    clean = {}
    for number in range(len(views)):
        path = Path(f"outputs/stage2/views/view_{number:02d}.png")
        if path.exists():
            clean[number] = load_image(path)

    times, xs = [], []
    for _, t, frame in sample_frames(VIDEO, fps_out=5):
        for number, (start, end) in enumerate(views):
            if start <= t <= end and number in clean:
                x = find_playhead(crop(frame, ROI), clean[number], STRINGS)
                if x is not None:
                    times.append(t)
                    xs.append(x)
                break
    print(f"playhead found in {len(xs)} frames")

    plt.figure(figsize=(14, 4))
    plt.scatter(times, xs, s=4)
    plt.xlabel("time [s]")
    plt.ylabel("playhead x in ROI [px]")
    plt.savefig("outputs/stage2/playhead.png", dpi=120)
    print("saved outputs/stage2/playhead.png")

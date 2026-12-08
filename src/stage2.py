"""Run the whole stage 2 (classic CV) on one video and save the results.

Usage: python src/stage2.py data/raw/rec01.mp4
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from bars import find_bars
from frames import sample_frames
from imgio import save_image
from playhead import find_playhead
from roi import find_video_roi
from stitch import view_shift
from strings import crop, find_video_strings
from views import clean_view_images, has_staff, roi_changes, split_views


def stitch_views(images, strings):
    """Return (strip, offsets, scores) for a list of clean view images."""
    width = images[0].shape[1]
    offsets, scores = [0], []
    for a, b in zip(images, images[1:]):
        shift, score = view_shift(a, b, strings)
        if shift is None:
            shift = width  # no overlap: the next view simply follows
        offsets.append(offsets[-1] + shift)
        scores.append(score)
    height = images[0].shape[0]
    strip = np.full((height, offsets[-1] + width, 3), 255, dtype=np.uint8)
    for offset, image in zip(offsets, images):
        strip[:, offset:offset + width] = image
    return strip, offsets, scores


def main(video):
    out = Path("outputs") / Path(video).stem  # e.g. outputs/rec02

    print("1/6 ROI")
    roi = find_video_roi(video)
    if roi is None:
        print("    no tablature found, stopping")
        return
    print(f"    ROI = {roi}")

    print("2/6 strings")
    strings = find_video_strings(video, roi)
    if strings is None:
        print("    no 6 strings found, stopping")
        return
    print(f"    strings y = {[round(y, 1) for y in strings]}")

    print("3/6 views")
    views = split_views(roi_changes(video, roi))
    print(f"    {len(views)} views")

    print("4/6 clean view images")
    kept = {}
    for number, image in clean_view_images(video, roi, views):
        if has_staff(image, strings):
            kept[number] = image
            save_image(out / "views" / f"view_{number:02d}.png", image)
    print(f"    kept {len(kept)} of {len(views)}")
    if not kept:
        return

    print("5/6 strip and bar lines")
    images = [kept[n] for n in sorted(kept)]
    strip, offsets, scores = stitch_views(images, strings)
    save_image(out / "strip.png", strip)
    if scores:
        shifts = np.diff(offsets)
        print(f"    median shift {np.median(shifts):.0f}px, "
              f"lowest match score {min(scores):.3f}")
        if min(scores) < 0.8:
            print("    WARNING: some views may not overlap (page flips?)")
    bars = find_bars(strip, strings)
    print(f"    bars: {len(bars)}, measures: {len(bars) - 1}")
    preview = strip.copy()
    for x, _ in bars:
        cv2.line(preview, (round(x), 0), (round(x), preview.shape[0]), (0, 0, 255), 2)
    save_image(out / "strip_bars.png", preview)

    print("6/6 playhead")
    import matplotlib.pyplot as plt

    times, xs = [], []
    for _, t, frame in sample_frames(video, fps_out=5):
        for number, (start, end) in enumerate(views):
            if start <= t <= end and number in kept:
                x = find_playhead(crop(frame, roi), kept[number], strings)
                if x is not None:
                    times.append(t)
                    xs.append(x)
                break
    print(f"    playhead found in {len(xs)} frames")
    plt.figure(figsize=(14, 4))
    plt.scatter(times, xs, s=4)
    plt.xlabel("time [s]")
    plt.ylabel("playhead x in ROI [px]")
    plt.savefig(out / "playhead.png", dpi=120)
    plt.close()
    print(f"done, results in {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/rec01.mp4")
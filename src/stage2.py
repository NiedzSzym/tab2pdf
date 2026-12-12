"""Run the whole stage 2 (classic CV) on one video and save the results.

Usage: python src/stage2.py data/raw/rec01.mp4
Results in outputs/recXX/: views/, strip.png, strip_bars.png, playhead.png,
views.csv (when each view was on screen and where it sits on the strip)
and playhead.csv (playhead x in every sampled frame) - stage 4 needs both.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from bars import find_bars
from frames import sample_frames
from imgio import save_image
from playhead import find_playhead
from roi import find_video_roi
from stitch import static_mask, view_shift
from strings import crop, find_video_strings
from views import clean_view_images, has_staff, roi_changes, split_views


def stitch_views(images, strings):
    """Return (strip, offsets, scores) for a list of clean view images."""
    width = images[0].shape[1]
    mask = static_mask(images, strings)  # fixed overlay (e.g. "TAB" label), or None
    if mask is not None and mask.any():
        print(f"    static overlay masked: {int((mask > 0).sum())} px")
    offsets, scores, overlaps = [0], [], [False]
    for a, b in zip(images, images[1:]):
        shift, score = view_shift(a, b, strings, mask)
        overlaps.append(shift is not None)
        if shift is None:
            shift = width  # no overlap: the next view simply follows
        offsets.append(offsets[-1] + shift)
        scores.append(score)
    height = images[0].shape[0]
    strip = np.full((height, offsets[-1] + width, 3), 255, dtype=np.uint8)
    previous_end = 0
    for offset, image, overlap in zip(offsets, images, overlaps):
        # Seam in the middle of the overlap: far from both view edges, where a
        # label or a half-cut digit may sit. Both views agree there.
        skip = max(0, (previous_end - offset) // 2) if overlap else 0
        strip[:, offset + skip:offset + width] = image[:, skip:]
        previous_end = offset + width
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
    # Views dropped between kept ones may hide music (e.g. the layout changed
    # and the staff moved). Known limitation: we only warn, nothing is recovered.
    if kept:
        first, last = min(kept), max(kept)
        for number in range(first + 1, last):
            start, end = views[number]
            if number not in kept and end - start >= 1.0:
                print(f"    WARNING: view {number} ({start:.1f}-{end:.1f} s) has no "
                      f"staff at the expected place - music there may be lost")
    if not kept:
        return

    print("5/6 strip and bar lines")
    numbers = sorted(kept)
    images = [kept[n] for n in numbers]
    strip, offsets, scores = stitch_views(images, strings)
    save_image(out / "strip.png", strip)
    # NEW: remember when each view was on screen and where it starts on the strip.
    with open(out / "views.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["view", "start_s", "end_s", "offset_px", "width_px"])
        for number, offset in zip(numbers, offsets):
            start, end = views[number]
            writer.writerow([number, round(start, 3), round(end, 3), offset,
                             kept[number].shape[1]])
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

    rows = []  # NEW: (time_s, view, x) for every frame with a playhead
    for _, t, frame in sample_frames(video, fps_out=5):
        for number, (start, end) in enumerate(views):
            if start <= t <= end and number in kept:
                x = find_playhead(crop(frame, roi), kept[number], strings)
                if x is not None:
                    rows.append((round(t, 3), number, round(x, 1)))
                break
    with open(out / "playhead.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "view", "x"])
        writer.writerows(rows)
    print(f"    playhead found in {len(rows)} frames")
    plt.figure(figsize=(14, 4))
    plt.scatter([r[0] for r in rows], [r[2] for r in rows], s=4)
    plt.xlabel("time [s]")
    plt.ylabel("playhead x in ROI [px]")
    plt.savefig(out / "playhead.png", dpi=120)
    plt.close()
    print(f"done, results in {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/rec01.mp4")

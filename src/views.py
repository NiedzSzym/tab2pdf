"""Split a video into tablature views (pages) using ROI changes."""
import cv2
import numpy as np

from roi import binarize, horizontal_lines
from frames import sample_frames
from strings import crop

PIXEL_CHANGE = 40   # grey-level difference that counts as a changed pixel
CHANGE_FACTOR = 5   # a page change moves 5x more pixels than a typical pair


def roi_changes(video_path, roi, fps_out=2):
    """Return a list of (time_s, changed_fraction) for sampled frames."""
    changes = []
    previous = None
    for _, time_s, frame in sample_frames(video_path, fps_out):
        gray = cv2.cvtColor(crop(frame, roi), cv2.COLOR_BGR2GRAY)
        if previous is None:
            changed = 0.0
        else:
            changed = float((cv2.absdiff(gray, previous) > PIXEL_CHANGE).mean())
        changes.append((time_s, changed))
        previous = gray
    return changes


def split_views(changes):
    """Return a list of (start_s, end_s): stretches with no big change."""
    threshold = CHANGE_FACTOR * np.median([c for _, c in changes])
    views = []
    start = changes[0][0]
    previous_time = start
    in_transition = False
    for time_s, changed in changes:
        if changed > threshold:
            if not in_transition:
                views.append((start, previous_time))  # view ends before change
            in_transition = True
        elif in_transition:
            start = time_s  # first calm sample after the change
            in_transition = False
        previous_time = time_s
    if not in_transition:
        views.append((start, previous_time))
    return views

def clean_view_images(video_path, roi, views, fps_out=2):
    """Yield (view_number, image): per-pixel median of the view's frames."""
    current = 0
    stack = []
    for _, time_s, frame in sample_frames(video_path, fps_out):
        # Past the end of the current view: finish it and move on.
        while current < len(views) and time_s > views[current][1]:
            if stack:
                yield current, np.median(np.array(stack), axis=0).astype(np.uint8)
            stack = []
            current += 1
        if current == len(views):
            break
        if time_s >= views[current][0]:
            stack.append(crop(frame, roi).copy())
    if current < len(views) and stack:
        yield current, np.median(np.array(stack), axis=0).astype(np.uint8)


def has_staff(roi_image, strings, min_found=4):
    """True if at least min_found of the known strings are visible as lines,
    or both outer strings are: dense chords can break the middle strings
    into short pieces (rec14), while strings 1 and 6 stay visible."""
    gap = (strings[-1] - strings[0]) / 5
    tolerance = 0.15 * gap  # relative, so it works at any scale
    _, lines = horizontal_lines(binarize(roi_image))
    visible = [any(abs(y - s) <= tolerance for y, _ in lines) for s in strings]
    return sum(visible) >= min_found or (visible[0] and visible[-1])

if __name__ == "__main__":
    from imgio import save_image

    VIDEO = "data/raw/rec01.mp4"
    ROI = (0, 851, 1660, 213)
    STRINGS = [53.0, 79.5, 106.0, 132.5, 159.5, 185.5]  # in ROI, from strings.py
    views = split_views(roi_changes(VIDEO, ROI))
    kept = 0
    for number, image in clean_view_images(VIDEO, ROI, views):
        start, end = views[number]
        ok = has_staff(image, STRINGS)
        kept += ok
        print(f"view {number:2d}: {start:7.2f}s - {end:7.2f}s  staff={ok}")
        if ok:
            save_image(f"outputs/stage2/views/view_{number:02d}.png", image)
    print(f"kept {kept} of {len(views)} views")

"""Find the 6 string lines inside the tablature ROI."""
import cv2
import numpy as np

from roi import binarize, horizontal_lines, pick_six


def crop(frame, roi):
    """Cut the ROI (x, y, w, h) out of a frame."""
    x, y, w, h = roi
    return frame[y:y + h, x:x + w]  # numpy: rows (y) first, then columns (x)


def find_strings(roi_image):
    """Return 6 y values inside the ROI, top = string 1 (high e), or None."""
    _, lines = horizontal_lines(binarize(roi_image))
    return pick_six(lines)


def find_video_strings(video_path, roi, fps_out=0.2):
    """String positions for a whole video: median over sampled frames."""
    from frames import sample_frames

    found = []
    for _, _, frame in sample_frames(video_path, fps_out):
        ys = find_strings(crop(frame, roi))
        if ys is not None:
            found.append(ys)
    if not found:
        return None
    found = np.array(found)  # shape (N, 6)
    median = np.median(found, axis=0)
    spread = np.abs(found - median).max()
    print(f"Strings found in {len(found)} frames, max deviation {spread:.1f} px")
    return [float(y) for y in median]


def find_strip_strings(strip, window=1600):
    """String ys for a long strip: median of find_strings over windows.
    (One pass over the whole strip fails: the strings are broken too often.)"""
    found = []
    for x in range(0, max(1, strip.shape[1] - window), window // 2):
        ys = find_strings(strip[:, x:x + window])
        if ys is not None:
            found.append(ys)
    if not found:
        return None
    return [float(y) for y in np.median(found, axis=0)]


if __name__ == "__main__":
    from frames import read_frame_at
    from imgio import save_image
    from roi import find_video_roi

    VIDEO = "data/raw/rec01.mp4"
    roi = find_video_roi(VIDEO)
    strings = find_video_strings(VIDEO, roi)
    for number, y in enumerate(strings, start=1):
        print(f"string {number}: y={y:6.1f} in ROI, y={y + roi[1]:6.1f} in frame")

    # Draw the strings on one ROI image to check them by eye.
    preview = crop(read_frame_at(VIDEO, 60), roi).copy()
    for y in strings:
        cv2.line(preview, (0, round(y)), (preview.shape[1], round(y)), (0, 0, 255), 1)
    save_image("outputs/stage2/strings.png", preview)

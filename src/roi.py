"""Find the tablature region (ROI) in a video frame with classic CV."""
import cv2
import numpy as np

KERNEL_FRACTION = 10   # horizontal kernel = frame width / 10
MIN_FILL = 0.2         # a row must be at least 20% white to count as a line
MAX_THICKNESS = 0.25     # thicker bands are borders or banners, not strings
MAX_GAP_ERROR = 0.15   # each gap may differ from the mean gap by at most 15%


def binarize(image, dark_background=None):
    """Grayscale + adaptive threshold; lines and symbols become white (255).
    dark_background=None: decide from the median brightness of the image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if dark_background is None:
        dark_background = np.median(gray) < 128
    if dark_background:
        gray = 255 - gray  # white ink on black -> black ink on white
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )


def horizontal_lines(binary):
    """Return (mask, lines); lines is a list of (center_y, thickness)."""
    height, width = binary.shape
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (width // KERNEL_FRACTION, 1)
    )
    mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    row_fill = (mask > 0).sum(axis=1) / width
    lines = []
    start = None
    for y, fill in enumerate(row_fill):
        if fill >= MIN_FILL and start is None:
            start = y
        elif fill < MIN_FILL and start is not None:
            lines.append(((start + y - 1) / 2, y - start))
            start = None
    if start is not None:
        lines.append(((start + height - 1) / 2, height - start))
    return mask, lines


def pick_six(lines):
    """Pick 6 thin, evenly spaced lines; return their y values or None."""
    best, best_error = None, None
    for i in range(len(lines) - 5):
        group = lines[i:i + 6]
        ys = np.array([y for y, _ in group])
        gaps = np.diff(ys)
        if gaps.mean() <= 0:
            continue
        thickest = max(thickness for _, thickness in group)
        if thickest > MAX_THICKNESS * gaps.mean():
            continue  # a thick band (border, banner) is not a string
        error = np.abs(gaps - gaps.mean()).max() / gaps.mean()
        if error <= MAX_GAP_ERROR and (best_error is None or error < best_error):
            best, best_error = list(ys), error
    return best


def find_roi(frame):
    """Return (x, y, w, h) of the tablature, or None if not found."""
    # Try light background first, then dark (white tab on black).
    for dark in (False, True):
        mask, lines = horizontal_lines(binarize(frame, dark))
        strings = pick_six(lines)
        if strings is not None:
            break
    else:
        return None
    gap = (strings[-1] - strings[0]) / 5
    # Horizontal extent: columns where the string rows contain line pixels.
    rows = mask[[round(y) for y in strings], :]
    columns = np.where(rows.max(axis=0) > 0)[0]
    x_left, x_right = int(columns.min()), int(columns.max())
    # Vertical extent with margins: legato arcs sit above the top string.
    top = max(0, round(strings[0] - 2 * gap))
    bottom = min(frame.shape[0] - 1, round(strings[-1] + gap))
    return x_left, top, x_right - x_left + 1, bottom - top + 1

def find_video_roi(video_path, fps_out=0.2):
    """ROI for a whole video: median of per-frame ROIs (overlay is static)."""
    from frames import sample_frames

    found = []
    checked = 0
    for _, _, frame in sample_frames(video_path, fps_out):
        checked += 1
        roi = find_roi(frame)
        if roi is not None:
            found.append(roi)
    if not found:
        return None
    x, y, w, h = np.median(np.array(found), axis=0).round().astype(int)
    print(f"ROI found in {len(found)} of {checked} frames")
    return int(x), int(y), int(w), int(h)

if __name__ == "__main__":
    import random

    from frames import read_frame_at
    from imgio import save_image

    VIDEO = "data/raw/rec01.mp4"
    random.seed(0)  # the same "random" frames on every run
    times = sorted(random.uniform(0, 160) for _ in range(20))
    misses = 0
    for t in times:
        frame = read_frame_at(VIDEO, t)
        roi = find_roi(frame)
        if roi is None:
            misses += 1
            mask, lines = horizontal_lines(binarize(frame))
            print(f"t={t:6.1f}s  NOT FOUND, lines (y, thickness):")
            for y, thickness in lines:
                print(f"      y={y:7.1f}  thickness={thickness}")
            save_image(f"outputs/stage2/roi_miss/t{t:06.1f}_frame.png", frame)
            save_image(f"outputs/stage2/roi_miss/t{t:06.1f}_mask.png", mask)
            continue
        x, y, w, h = roi
        print(f"t={t:6.1f}s  x={x} y={y} w={w} h={h}")
        preview = frame.copy()
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 0, 255), 3)
        save_image(f"outputs/stage2/roi/t{t:06.1f}.png", preview)
    print(f"Not found: {misses} of {len(times)}")
    print("Video ROI:", find_video_roi(VIDEO))

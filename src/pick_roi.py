"""Manually mark the tablature region on a few frames (reference ROI)."""
import cv2

from frames import read_frame_at

VIDEO = "data/raw/rec01.mp4"
TIMES = [10, 60, 120]  # seconds: beginning, middle, end of the video

for t in TIMES:
    frame = read_frame_at(VIDEO, t)
    window = f"t={t}s: drag a box, ENTER to accept, c to cancel"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)  # resizable window
    x, y, w, h = cv2.selectROI(window, frame, showCrosshair=True)
    cv2.destroyWindow(window)
    print(f"t={t:4d}s  x={x} y={y} w={w} h={h}")
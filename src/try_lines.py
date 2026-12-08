"""Keep only long horizontal lines and measure them row by row."""
import cv2

from frames import read_frame_at
from imgio import save_image

VIDEO = "data/raw/rec01.mp4"
OUT = "outputs/stage2"

frame = read_frame_at(VIDEO, 60)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
binary = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
)

# Opening with a long, 1-pixel-high kernel: only horizontal runs of white
# at least kernel_width pixels long survive. Digits and short edges vanish.
height, width = binary.shape
kernel_width = width // 10  # 192 px for a 1920 px frame
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
save_image(f"{OUT}/lines.png", lines)

# Horizontal profile: for each row, the fraction of its pixels that are white.
row_fill = (lines > 0).sum(axis=1) / width

# Group neighbouring rows above the threshold into single lines.
MIN_FILL = 0.3
found = []
start = None
for y, fill in enumerate(row_fill):
    if fill >= MIN_FILL and start is None:
        start = y
    elif fill < MIN_FILL and start is not None:
        found.append((start, y - 1))
        start = None
if start is not None:
    found.append((start, height - 1))

for top, bottom in found:
    center = (top + bottom) / 2
    best = row_fill[top:bottom + 1].max()
    print(f"line y={center:7.1f}  thickness={bottom - top + 1}px  fill={best:.2f}")
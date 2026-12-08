"""Compare Otsu and adaptive thresholding on one frame."""
import cv2

from frames import read_frame_at
from imgio import save_image

VIDEO = "data/raw/rec01.mp4"
OUT = "outputs/stage2"

frame = read_frame_at(VIDEO, 60)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Otsu: one global threshold chosen automatically from the histogram.
# THRESH_BINARY_INV makes dark ink white (foreground) and light paper black.
otsu_value, otsu = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)
print(f"Otsu threshold: {otsu_value}")

# Adaptive: a separate threshold for every pixel, from its 31x31 neighbourhood.
adaptive = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
)

save_image(f"{OUT}/gray.png", gray)
save_image(f"{OUT}/otsu.png", otsu)
save_image(f"{OUT}/adaptive.png", adaptive)
print(f"Saved 3 images to {OUT}/")
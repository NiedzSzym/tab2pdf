"""Save the ROI steps (frame, binary, opened) as images for the thesis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pipeline modules

from frames import read_frame_at
from imgio import save_image
from roi import binarize, find_video_roi, horizontal_lines
from strings import crop

VIDEO = "data/raw/rec01.mp4"
TIME_S = 60  # any moment with dense digits

roi = find_video_roi(VIDEO)
frame = read_frame_at(VIDEO, TIME_S)
binary = binarize(frame)
opened, _ = horizontal_lines(binary)

# Same crop for all three, so the panels line up
part = (roi[0], roi[1], roi[2] // 2, roi[3])  # left half of the tab: digits stay readable
save_image("outputs/figures/roi_a_frame.png", crop(frame, part))
save_image("outputs/figures/roi_b_binary.png", 255 - crop(binary, part))
save_image("outputs/figures/roi_c_opened.png", 255 - crop(opened, part))
print("Saved to outputs/figures/")
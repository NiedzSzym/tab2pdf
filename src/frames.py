"""Frame sampling: read a video and yield frames at a target rate."""
import sys

import cv2


def sample_frames(video_path, fps_out=2.0):
    """Yield (frame_index, time_s, frame) about fps_out times per second."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps_in / fps_out))  # keep every step-th frame
    index = 0
    try:
        while cap.grab():  # move to the next frame without decoding it fully
            if index % step == 0:
                ok, frame = cap.retrieve()  # decode only the frames we keep
                if ok:
                    yield index, index / fps_in, frame
            index += 1
    finally:
        cap.release()

def read_frame_at(video_path, time_s):
    """Return the single frame closest to time_s (in seconds)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(time_s * fps_in))  # jump to frame
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"No frame at {time_s} s")
    return frame


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/rec01.mp4"
    count = 0
    for index, time_s, frame in sample_frames(path, fps_out=2):
        if count < 5:
            print(f"frame {index:6d}  t={time_s:7.2f} s  shape={frame.shape}")
        count += 1
    print(f"Total sampled frames: {count}")


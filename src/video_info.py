"""Print basic properties of a video file."""
import sys

import cv2


def main() -> None:
    # Path to the video comes from the command line, e.g. data/raw/rec01.mp4
    path = sys.argv[1]

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Cannot open video: {path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration_s = frame_count / fps if fps > 0 else 0

    print(f"File:       {path}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS:        {fps:.2f}")
    print(f"Frames:     {frame_count}")
    print(f"Duration:   {duration_s:.1f} s ({duration_s / 60:.1f} min)")


if __name__ == "__main__":
    main()

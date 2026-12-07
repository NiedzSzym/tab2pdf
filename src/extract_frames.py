"""Extract frames from a video at a fixed time interval and save them as PNG."""
import argparse
from pathlib import Path

import cv2


def save_png(path: Path, image) -> None:
    # cv2.imwrite can fail silently on Windows paths with non-ASCII
    # characters (e.g. "Inżynierka"), so encode in memory and write bytes.
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode frame for {path}")
    buffer.tofile(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="input video, e.g. data/raw/rec01.mp4")
    parser.add_argument("--every", type=float, default=1.0,
                        help="seconds between saved frames (default: 1.0)")
    parser.add_argument("--out", type=Path, default=Path("data/frames"),
                        help="output root folder (default: data/frames)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps * args.every))  # frames between saves

    rec_id = args.video.stem  # "rec01" from "rec01.mp4"
    out_dir = args.out / rec_id
    out_dir.mkdir(parents=True, exist_ok=True)

    index = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:  # end of video
            break
        if index % step == 0:
            # Frame index in the name lets us recover the timestamp later.
            save_png(out_dir / f"{rec_id}_f{index:06d}.png", frame)
            saved += 1
        index += 1

    cap.release()
    print(f"Read {index} frames, saved {saved} to {out_dir} (every {step} frames)")


if __name__ == "__main__":
    main()
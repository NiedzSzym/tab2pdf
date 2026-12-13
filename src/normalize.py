"""Rescale tablature images so that the string gap is always the same."""
import cv2

TARGET_GAP = 24  # px between neighbouring strings after normalization


def normalize(image, strings, target_gap=TARGET_GAP):
    """Return (resized image, string ys in it, scale factor)."""
    gap = (strings[-1] - strings[0]) / 5
    scale = target_gap / gap
    # INTER_AREA is best for shrinking, INTER_CUBIC for enlarging.
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, None, fx=scale, fy=scale,
                         interpolation=interpolation)
    return resized, [y * scale for y in strings], scale


if __name__ == "__main__":
    from bars import find_bars
    from imgio import load_image

    STRINGS = [53.0, 79.5, 106.0, 132.5, 159.5, 185.5]
    strip = load_image("outputs/stage2/strip.png")
    for factor in [0.5, 1.0, 2.0]:
        # Pretend the video had a different resolution.
        fake = cv2.resize(strip, None, fx=factor, fy=factor,
                          interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
        fake_strings = [y * factor for y in STRINGS]
        raw = len(find_bars(fake, fake_strings)) - 1
        norm, norm_strings, scale = normalize(fake, fake_strings)
        normalized = len(find_bars(norm, norm_strings)) - 1
        print(f"factor {factor}: gap {26.5 * factor:5.1f}px  "
              f"measures raw={raw}  normalized={normalized}  (scale {scale:.2f})")

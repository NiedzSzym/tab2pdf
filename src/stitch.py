"""Join the clean view images into one long strip.

view_shift estimates how far the tablature scrolls between two consecutive
views; stitch_views pastes all views at their offsets.
"""
import cv2
import numpy as np

from roi import binarize

STATIC_FRACTION = 0.7  # ink in at least this share of views = fixed overlay, not music
MIN_VIEWS_FOR_MASK = 4  # fewer views: the statistics are too weak, no mask
TEMPLATE_PEAKS = 10  # best template positions checked on the whole overlap
MIN_PEAK_SYMBOLS = 3  # an extra peak needs this many symbols in the overlap


def static_mask(images, strings):
    """Pixels (in the staff band) that hold ink in almost every view.
    The music scrolls, so it moves between views; a fixed overlay such as a
    "TAB" label or a logo stays in place. Returns None if there are too few views."""
    if len(images) < MIN_VIEWS_FOR_MASK:
        return None
    inks = [symbol_ink(image, strings) > 0 for image in images]
    share = np.mean(inks, axis=0)  # per pixel: in how many views is there ink
    mask = (share >= STATIC_FRACTION).astype(np.uint8) * 255
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))  # cover blurry edges too


def view_shift(previous, current, strings, mask=None, min_score=0.5):
    """Return (shift, score); shift is None if the views do not overlap.
    The whole overlapping part must agree, not only the template.
    Columns covered by the static mask are left out of the comparison."""
    gap = (strings[-1] - strings[0]) / 5
    a = content_image(previous, strings, mask)
    b = content_image(current, strings, mask)
    template_width = round(4 * gap)
    # Template at the left edge, and (if an overlay sits there) right after the
    # overlay. The better match wins: a tiny or harmless mask must not push the
    # template out of a small overlap.
    best_shift, best_score = None, -1.0
    for start in sorted({0, first_free_column(mask, template_width)}):
        shift, score = match_from(a, b, start, template_width, gap)
        if score > best_score:
            best_shift, best_score = shift, score
    if best_score < min_score:
        return None, best_score
    return best_shift, best_score


def match_from(a, b, start, template_width, gap):
    """Best (shift, score) using a template that begins at column `start` of b."""
    width = a.shape[1]
    template = b[:, start:start + template_width]
    if template.max() == 0:  # no symbols to match on: only "same page" is possible
        candidates = {0}
    else:
        result = np.nan_to_num(cv2.matchTemplate(a, template, cv2.TM_CCOEFF_NORMED)[0])
        near = set(np.where(result >= result.max() - 0.1)[0])  # near the best
        extra = set(best_peaks(result, TEMPLATE_PEAKS, template_width // 4)) - near
        candidates = {int(x) - start for x in near if x >= start} | {0}  # + "same page"
        weak = {int(x) - start for x in extra if x >= start} - candidates
        # An extra peak is trusted only if the overlap holds a few symbols:
        # one digit on each side can agree by chance (a page turn in rec06).
        candidates |= {shift for shift in weak
                       if min(symbol_count(a[:, shift + start:], gap),
                              symbol_count(b[:, start:width - shift], gap))
                       >= MIN_PEAK_SYMBOLS}
    best_shift, best_score = None, -1.0
    for shift in candidates:
        overlap = width - shift  # how many columns both views share
        if overlap <= start + template_width:
            continue  # too little left to compare
        score = cv2.matchTemplate(a[:, shift + start:], b[:, start:overlap],
                                  cv2.TM_CCOEFF_NORMED)
        score = float(np.nan_to_num(score[0, 0]))
        if score > best_score:
            best_shift, best_score = int(shift), score
    return best_shift, best_score


def symbol_count(content, gap):
    """Number of symbols in a content image: blobs at least 0.4 gap tall
    (smaller specks are noise, e.g. leftovers of a dark background)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((content > 64).astype(np.uint8))
    return int((stats[1:, cv2.CC_STAT_HEIGHT] >= 0.4 * gap).sum())


def best_peaks(scores, count, distance):
    """Positions of the `count` highest scores, at least `distance` apart.
    Not only the single best one: a short view may still show the playhead
    or highlight, so the template can match its true place only weakly;
    the check on the whole overlap then picks the right candidate."""
    peaks = []
    for x in np.argsort(scores)[::-1]:
        if all(abs(int(x) - p) >= distance for p in peaks):
            peaks.append(int(x))
            if len(peaks) == count:
                break
    return peaks


def first_free_column(mask, template_width):
    """First x where a template window touches no masked column."""
    if mask is None:
        return 0
    masked = mask.any(axis=0)
    for x in range(len(masked) - template_width):
        if not masked[x:x + template_width].any():
            return x
    return 0


def staff_band(strings):
    """(top, bottom) rows of the staff with one string gap of margin."""
    gap = (strings[-1] - strings[0]) / 5
    return max(0, round(strings[0] - gap)), round(strings[-1] + gap)


def symbol_ink(image, strings):
    """Binary image of the staff band with the strings removed (digits and symbols)."""
    gap = (strings[-1] - strings[0]) / 5
    top, bottom = staff_band(strings)
    binary = binarize(image[top:bottom])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, round(gap)), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.subtract(binary, lines)


def content_image(image, strings, mask=None):
    """Only the symbols on the staff: strings removed, area above/below cut off,
    fixed overlay (mask) removed."""
    ink = symbol_ink(image, strings)
    if mask is not None:
        ink[mask > 0] = 0
    return cv2.GaussianBlur(ink, (5, 5), 0)    # tolerate 1-2 px differences


def stitch_views(images, strings):
    """Return (strip, offsets, scores) for a list of clean view images."""
    width = images[0].shape[1]
    mask = static_mask(images, strings)  # fixed overlay (e.g. "TAB" label), or None
    if mask is not None and mask.any():
        print(f"    static overlay masked: {int((mask > 0).sum())} px")
    offsets, scores, overlaps = [0], [], [False]
    for a, b in zip(images, images[1:]):
        shift, score = view_shift(a, b, strings, mask)
        overlaps.append(shift is not None)
        if shift is None:
            shift = width  # no overlap: the next view simply follows
        offsets.append(offsets[-1] + shift)
        scores.append(score)
    height = images[0].shape[0]
    strip = np.full((height, offsets[-1] + width, 3), 255, dtype=np.uint8)
    previous_end = 0
    for offset, image, overlap in zip(offsets, images, overlaps):
        # Seam in the middle of the overlap: far from both view edges, where a
        # label or a half-cut digit may sit. Both views agree there.
        skip = max(0, (previous_end - offset) // 2) if overlap else 0
        strip[:, offset + skip:offset + width] = image[:, skip:]
        previous_end = offset + width
    return strip, offsets, scores

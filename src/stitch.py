"""Estimate how far the tablature strip scrolls between consecutive views."""
from pathlib import Path

import cv2
import numpy as np

from roi import binarize
from imgio import load_image

TEMPLATE_WIDTH = 150  # px taken from the left edge of the next view


def view_shift(previous, current, strings, min_score=0.5):
    """Return (shift, score); shift is None if the views do not overlap.
    The whole overlapping part must agree, not only the template."""
    gap = (strings[-1] - strings[0]) / 5
    a = content_image(previous, strings)
    b = content_image(current, strings)
    width = a.shape[1]
    template_width = round(4 * gap)
    template = b[:, :template_width]
    if template.max() == 0:  # no symbols to match on
        return None, 0.0
    result = np.nan_to_num(cv2.matchTemplate(a, template, cv2.TM_CCOEFF_NORMED)[0])
    candidates = set(np.where(result >= result.max() - 0.1)[0]) | {0}  # good matches + "same page"
    best_shift, best_score = None, -1.0
    for shift in candidates:
        overlap = width - shift  # how many columns both views share
        score = cv2.matchTemplate(a[:, shift:], b[:, :overlap], cv2.TM_CCOEFF_NORMED)
        score = float(np.nan_to_num(score[0, 0]))
        if score > best_score:
            best_shift, best_score = int(shift), score
    if best_score < min_score:
        return None, best_score
    return best_shift, best_score

def content_image(image, strings):
    """Only the symbols on the staff: strings removed, area above/below cut off."""
    gap = (strings[-1] - strings[0]) / 5
    top = max(0, round(strings[0] - gap))
    bottom = round(strings[-1] + gap)
    binary = binarize(image[top:bottom])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, round(gap)), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    ink = cv2.subtract(binary, lines)          # digits and symbols only
    return cv2.GaussianBlur(ink, (5, 5), 0)    # tolerate 1-2 px differences


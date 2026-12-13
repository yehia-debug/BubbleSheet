"""Fill ratios, ambiguity flags, scoring and item analysis."""

import re
from pathlib import Path

import cv2
import numpy as np

LETTERS = "ABCDE"
NONE, FLAGGED = "NONE", "FLAGGED"
FILL_THRESH, AMBIGUOUS_MARGIN = 0.55, 0.20


def fill_ratio(binary, contour):
    """Fraction of ink pixels inside the contour, ignoring the printed outline."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = 5
    mask = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1, offset=(pad - x, pad - y))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    roi = binary[y - pad : y + h + pad, x - pad : x + w + pad]
    return cv2.mean(roi, mask)[0] / 255


def classify(ratios, fill_thresh=FILL_THRESH, margin=AMBIGUOUS_MARGIN):
    """One question's ratios -> a letter, NONE (blank) or FLAGGED (manual review).

    A bubble counts as marked from `fill_thresh - margin`; it is only accepted as the
    answer if it is the sole mark and reaches `fill_thresh`.
    """
    marked = [i for i, r in enumerate(ratios) if r >= fill_thresh - margin]
    if not marked:
        return NONE
    if len(marked) == 1 and ratios[marked[0]] >= fill_thresh:
        return LETTERS[marked[0]]
    return FLAGGED


def load_key(path, n_choices):
    """Read lines such as "1. A" (also "1 A", "1) A", "1: A") into ['A', ...].

    Blank lines and lines starting with # are ignored.
    """
    letters = LETTERS[:n_choices]
    answers = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(rf"(\d+)\s*[.):=,-]?\s*([{letters}{letters.lower()}])", line)
        if not match or int(match[1]) in answers:
            raise ValueError(
                f'{path}: bad or repeated line "{line}" (write e.g. "1. {letters[0]}")'
            )
        answers[int(match[1])] = match[2].upper()
    if not answers or sorted(answers) != list(range(1, len(answers) + 1)):
        raise ValueError(f"{path}: questions must be numbered 1, 2, 3 ... with none missing")
    return [answers[q] for q in sorted(answers)]


def item_analysis(all_answers, key):
    """Facility index (fraction of students correct) per question, hardest first."""
    rows = []
    for q, correct in enumerate(key):
        answers = [a[q] for a in all_answers]
        facility = answers.count(correct) / len(answers) if answers else 0.0
        rows.append(
            {
                "question": q + 1,
                "key": correct,
                "facility": round(facility, 3),
                "blank": answers.count(NONE),
                "flagged": answers.count(FLAGGED),
                "note": "HARD" if facility < 0.5 else "",
            }
        )
    return sorted(rows, key=lambda row: row["facility"])

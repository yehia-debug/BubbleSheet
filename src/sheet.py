"""Sheet geometry, 4-marker rectification, thresholding and bubble grid extraction."""

from itertools import product
from pathlib import Path

import cv2
import numpy as np

# Canonical (rectified) sheet. The template generator and the grader share this geometry.
WIDTH, HEIGHT = 800, 1100
MARKER_SIZE = 40
# Marker centres in TL, TR, BR, BL order.
MARKER_CENTRES = np.float32([[50, 50], [750, 50], [750, 1050], [50, 1050]])
# Solid bar next to the top-left marker: tells us which way up the sheet is.
ORIENTATION_BAR = (90, 40, 170, 60)  # x0, y0, x1, y1
BUBBLE_R = 14
BUBBLE_DX = 50
ROWS_PER_COLUMN = 25


def layout(n_questions, n_choices):
    """Bubble centres on the canonical sheet, shape (n_questions, n_choices, 2)."""
    if not (1 <= n_questions <= 2 * ROWS_PER_COLUMN and 2 <= n_choices <= 5):
        raise ValueError("supported: 1-50 questions and 2-5 choices")
    two_columns = n_questions > ROWS_PER_COLUMN
    rows = (n_questions + 1) // 2 if two_columns else n_questions
    step = min(40, 800 // rows)
    lefts = (160, 510) if two_columns else (300,)
    return np.array(
        [
            [(lefts[q // rows] + c * BUBBLE_DX, 200 + (q % rows) * step) for c in range(n_choices)]
            for q in range(n_questions)
        ]
    )


def load_image(path):
    """Read a BGR image. imdecode applies the EXIF rotation and, unlike imread on
    Windows, copes with non-ASCII paths."""
    image = cv2.imdecode(np.fromfile(Path(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def save_image(path, image):
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise ValueError(f"could not encode image: {path}")
    data.tofile(path)


def threshold(gray, block):
    """Inverse adaptive threshold: ink becomes white, robust to shadows and gradients."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10
    )


def find_markers(image):
    """Return the 4 corner-marker centres as float32 in TL, TR, BR, BL (image) order."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    # The block must be larger than a marker, or the marker's middle thresholds away.
    binary = threshold(gray, max(31, min(gray.shape) // 8 | 1))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    centres = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 2e-4 * gray.size < area < 2e-2 * gray.size:
            continue
        quad = cv2.approxPolyDP(contour, 0.05 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        w, h = cv2.minAreaRect(contour)[1]
        if min(w, h) < 0.6 * max(w, h) or area < 0.8 * w * h:  # square-ish and box-shaped
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        mask = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1, offset=(-x, -y))
        if cv2.mean(binary[y : y + bh, x : x + bw], mask)[0] < 0.9 * 255:  # must be solid
            continue
        centres.append((x + bw / 2, y + bh / 2))

    error = ValueError("could not find all 4 corner markers")
    if len(centres) < 4:
        raise error
    pts = np.float32(centres)
    total, diff = pts.sum(axis=1), pts[:, 1] - pts[:, 0]
    # Extreme candidate towards each image corner.
    picks = [total.argmin(), diff.argmin(), total.argmax(), diff.argmax()]
    corners = pts[picks]
    if len(set(picks)) < 4 or cv2.contourArea(corners) < 0.1 * gray.size:
        raise error
    return corners


def rectify(image, corners):
    """Warp to the canonical upright sheet. Tries all 4 rotations of the corner order
    and keeps the one that puts the orientation bar where it belongs."""
    x0, y0, x1, y1 = ORIENTATION_BAR
    for turn in range(4):
        matrix = cv2.getPerspectiveTransform(np.roll(corners, -turn, axis=0), MARKER_CENTRES)
        warped = cv2.warpPerspective(image, matrix, (WIDTH, HEIGHT), borderValue=(255, 255, 255))
        binary = threshold(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 51)
        if binary[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4].mean() > 0.7 * 255:
            return warped, binary
    raise ValueError("orientation bar not found (is this a sheet from --generate-template?)")


def find_bubbles(binary, n_questions, n_choices):
    """Detect circular contours and sort them into a grid[question][choice].

    A cell with no matching contour (e.g. scribbled far outside the ring) falls back to
    the template circle, so one messy answer does not break the whole sheet.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []  # (centre, radius, contour)
    for contour in contours:
        centre, radius = cv2.minEnclosingCircle(contour)
        perimeter = cv2.arcLength(contour, True)
        if not 0.75 * BUBBLE_R <= radius <= 1.35 * BUBBLE_R:
            continue
        if 4 * np.pi * cv2.contourArea(contour) / perimeter**2 < 0.7:  # circularity
            continue
        found.append((np.array(centre), radius, contour))
    centres = np.array([f[0] for f in found]).reshape(-1, 2)

    grid, matched = [], 0
    for row in layout(n_questions, n_choices):
        cells = []
        for expected in row:
            near = np.flatnonzero(np.linalg.norm(centres - expected, axis=1) < 8)
            if near.size:
                matched += 1
                cells.append(max((found[i] for i in near), key=lambda f: f[1])[2])
            else:
                point = (int(expected[0]), int(expected[1]))
                cells.append(cv2.ellipse2Poly(point, (BUBBLE_R, BUBBLE_R), 0, 0, 360, 10))
        grid.append(cells)
    if matched < 0.75 * n_questions * n_choices:
        raise ValueError("bubble grid not found (check --questions/--choices and photo focus)")
    return grid


# The pre-printed 30-question table sheet (3 columns of 10, A-D). It has no corner
# markers, so its own outermost bubbles (A1, D21, D30, A10) align the photo.
TABLE_SIZE = (1000, 600)
TABLE_CENTRES = np.array(
    [
        [(110 + left + dx, 40 + row * 515 / 9) for dx in (0, 52, 104, 157)]
        for left in (0, 351, 684)
        for row in range(10)
    ]
)


def circles(binary):
    """Bubble-sized round contours as (centre, contour), one per bubble (the outer one)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        centre, radius = cv2.minEnclosingCircle(contour)
        perimeter = cv2.arcLength(contour, True)
        if not 10 <= radius <= 22 or 4 * np.pi * cv2.contourArea(contour) < 0.7 * perimeter**2:
            continue
        if all(np.linalg.norm(np.subtract(centre, c)) > 10 for c, _ in found):
            found.append((centre, contour))
    return found


def read_table_sheet(image, debug):
    """Photo of the table sheet -> (rectified sheet, binary image, bubble grid)."""
    image = cv2.resize(image, None, fx=1024 / image.shape[1], fy=1024 / image.shape[1])
    error = ValueError("could not line up the bubbles (is the whole sheet in the photo?)")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pts = np.float32([c for c, _ in circles(threshold(gray, 51))])
    if len(pts) < 60:
        raise error
    total, diff = pts.sum(axis=1), pts[:, 1] - pts[:, 0]
    targets = np.float32(TABLE_CENTRES[[0, 20, 29, 9], [0, 3, 3, 0]])
    expected = TABLE_CENTRES.reshape(-1, 2)

    def distances(corners):
        matrix = cv2.getPerspectiveTransform(corners, targets)
        moved = cv2.perspectiveTransform(pts[None], matrix)[0]
        return np.linalg.norm(moved[:, None] - expected[None], axis=2)

    # A stray dot can be more extreme than the real corner bubble, so try the three most
    # extreme circles at each corner and keep the set that explains the most bubbles.
    picks = [np.argsort(v)[:3] for v in (total, diff, -total, -diff)]
    nearest = max(
        (distances(pts[list(combo)]) for combo in product(*picks) if len(set(combo)) == 4),
        key=lambda d: (d.min(axis=1) < 20).sum(),
    )
    close = nearest.min(axis=1) < 20
    if close.sum() < 60:
        raise error
    matrix, _ = cv2.findHomography(pts[close], expected[nearest.argmin(axis=1)[close]], 0)

    warped = cv2.warpPerspective(image, matrix, TABLE_SIZE, borderMode=cv2.BORDER_REPLICATE)
    binary = threshold(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 51)
    found = circles(binary)
    centres = np.array([c for c, _ in found]).reshape(-1, 2)
    grid, matched = [], 0
    for row in TABLE_CENTRES:
        cells = []
        for point in row:
            distance = np.linalg.norm(centres - point, axis=1)
            if distance.size and distance.min() < 9:
                matched += 1
                cells.append(found[distance.argmin()][1])
            else:
                xy = (int(point[0]), int(point[1]))
                cells.append(cv2.ellipse2Poly(xy, (BUBBLE_R, BUBBLE_R), 0, 0, 360, 10))
        grid.append(cells)
    if matched < 0.85 * TABLE_CENTRES.size / 2:
        raise error
    debug["2_rectified"], debug["3_threshold"] = warped, binary
    bubbles = warped.copy()
    cv2.drawContours(bubbles, [c for row in grid for c in row], -1, (255, 0, 255), 1)
    debug["4_bubbles"] = bubbles
    return warped, binary, grid


def process_sheet(image, n_questions, n_choices, debug=None):
    """Photo -> (rectified sheet, binary image, bubble grid).

    If `debug` is a dict it is filled with one image per stage, including the stages
    that succeeded before a failure.
    """
    debug = {} if debug is None else debug
    try:
        corners = find_markers(image)
        warped, binary = rectify(image, corners)  # also rejects false corner markers
    except ValueError:
        if (n_questions, n_choices) != (30, 4):
            raise
        return read_table_sheet(image, debug)
    overlay = image.copy()
    for label, point in zip(("TL", "TR", "BR", "BL"), corners.astype(int).tolist()):
        cv2.circle(overlay, point, 12, (0, 0, 255), 3)
        cv2.putText(overlay, label, point, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
    debug["1_corners"] = overlay

    debug["2_rectified"], debug["3_threshold"] = warped, binary

    grid = find_bubbles(binary, n_questions, n_choices)
    bubbles = warped.copy()
    cv2.drawContours(bubbles, [c for row in grid for c in row], -1, (255, 0, 255), 1)
    debug["4_bubbles"] = bubbles
    return warped, binary, grid

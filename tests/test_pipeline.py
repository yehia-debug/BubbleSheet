import csv
import struct
import zipfile
from xml.etree import ElementTree

import cv2
import numpy as np
import pytest

from src.cli import draw_template, main
from src.grader import FLAGGED, NONE, classify, fill_ratio, item_analysis, load_key
from src.sheet import BUBBLE_R, find_markers, layout, load_image, process_sheet

SCALE = 3


def filled_sheet(marks, n_questions=20, n_choices=4):
    """Template with `marks` = {question index: [(choice index, fraction of disc)]}."""
    sheet = draw_template(n_questions, n_choices, SCALE)
    centres = layout(n_questions, n_choices) * SCALE
    for q, choices in marks.items():
        for c, fraction in choices:
            x, y = centres[q, c].tolist()
            r = (BUBBLE_R - 1) * SCALE
            # Fill the disc from the bottom up to `fraction` of its height.
            disc = np.zeros_like(sheet)
            cv2.circle(disc, (x, y), r, 255, -1)
            disc[: int(y + r - 2 * r * fraction)] = 0
            sheet[disc > 0] = 40
    return sheet


def photograph(sheet, turns=0):
    """Perspective-skew the sheet onto a dark desk with uneven lighting and noise."""
    h, w = sheet.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[210, 160], [1370, 230], [1450, 1870], [130, 1780]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(sheet, matrix, (1600, 2050), borderValue=70)
    light = np.linspace(1.0, 0.55, photo.shape[1])
    noise = np.random.default_rng(0).normal(0, 3, photo.shape)
    photo = np.clip(photo * light + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(np.rot90(photo, turns).copy(), cv2.COLOR_GRAY2BGR)


def read_answers(photo, n_questions=20, n_choices=4):
    _, binary, grid = process_sheet(photo, n_questions, n_choices)
    return [classify([fill_ratio(binary, c) for c in row]) for row in grid]


def test_corners_are_found_and_ordered():
    corners = find_markers(photograph(draw_template(20, 4, SCALE)))
    tl, tr, br, bl = corners
    assert tl[0] < tr[0] and bl[0] < br[0]
    assert tl[1] < bl[1] and tr[1] < br[1]


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_single_double_borderline_and_blank(turns):
    marks = {
        0: [(0, 1.0)],
        1: [(2, 1.0)],
        2: [(1, 1.0), (3, 1.0)],  # double mark
        3: [(0, 0.5)],  # borderline: half erased
        5: [(3, 1.0)],
    }
    answers = read_answers(photograph(filled_sheet(marks), turns))
    assert answers[:6] == ["A", "C", FLAGGED, FLAGGED, NONE, "D"]
    assert set(answers[6:]) == {NONE}


@pytest.mark.parametrize("n_questions,n_choices", [(1, 2), (25, 5), (50, 5)])
def test_other_layouts(n_questions, n_choices):
    marks = {q: [(q % n_choices, 1.0)] for q in range(n_questions)}
    sheet = filled_sheet(marks, n_questions, n_choices)
    answers = read_answers(photograph(sheet), n_questions, n_choices)
    assert answers == ["ABCDE"[q % n_choices] for q in range(n_questions)]


def test_missing_marker_is_an_error():
    sheet = draw_template(20, 4, SCALE)
    sheet[: 80 * SCALE, -80 * SCALE :] = 255
    with pytest.raises(ValueError, match="corner markers"):
        find_markers(photograph(sheet))


def test_classify_thresholds():
    assert classify([0.9, 0.0, 0.0, 0.0]) == "A"
    assert classify([0.0, 0.2, 0.0, 0.0]) == NONE
    assert classify([0.0, 0.5, 0.0, 0.0]) == FLAGGED
    assert classify([0.9, 0.5, 0.0, 0.0]) == FLAGGED  # choice plus erasure smudge


def test_item_analysis():
    rows = item_analysis([["A", "B"], ["A", NONE], ["A", FLAGGED], ["C", "B"]], ["A", "B"])
    assert [(r["question"], r["facility"], r["note"]) for r in rows] == [
        (2, 0.5, ""),
        (1, 0.75, ""),
    ]
    assert rows[0]["blank"] == 1 and rows[0]["flagged"] == 1


def test_load_key(tmp_path):
    path = tmp_path / "Rightanswers.txt"
    path.write_text("# key\n2) b\n\n1. A\n")
    assert load_key(path, 4) == ["A", "B"]
    for bad in ("1. A\n3. B", "1. E", "1. A\n1. B", ""):
        path.write_text(bad)
        with pytest.raises(ValueError):
            load_key(path, 4)


def test_exif_rotation_is_applied(tmp_path):
    _, jpeg = cv2.imencode(".jpg", np.zeros((20, 40, 3), np.uint8))
    tiff = b"MM\x00*" + struct.pack(">IHHHIHHI", 8, 1, 0x112, 3, 1, 6, 0, 0)  # orientation 6
    exif = b"\xff\xe1" + struct.pack(">H", len(tiff) + 8) + b"Exif\x00\x00" + tiff
    path = tmp_path / "rotated.jpg"
    path.write_bytes(jpeg.tobytes()[:2] + exif + jpeg.tobytes()[2:])
    assert load_image(path).shape == (40, 20, 3)


def test_cli_batch(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    key = raw / "Rightanswers.txt"
    paths = ["--input-dir", str(raw), "--key", str(key), "--output-dir", str(out)]
    assert main([*paths, "--generate-template"]) == 0
    assert (out / "template.png").exists()

    edited = key.read_text().replace("1. A", "1. B")
    key.write_text(edited)
    main([*paths, "--generate-template"])
    assert key.read_text() == edited  # existing key is never overwritten

    for name, choice in (("ann", 1), ("bob", 0)):
        cv2.imwrite(str(raw / f"{name}.jpg"), photograph(filled_sheet({0: [(choice, 1.0)]})))
    (raw / "broken.png").write_bytes(b"not an image")
    assert main([*paths]) == 1  # the bad file is reported, the rest still graded

    with (out / "scores.csv").open() as f:
        scores = {r["student"]: r for r in csv.DictReader(f)}
    assert scores["ann"]["score"] == "1" and scores["bob"]["score"] == "0"
    assert scores["broken"]["status"] == "ERROR"
    with (out / "item_analysis.csv").open() as f:
        items = {r["question"]: r for r in csv.DictReader(f)}
    assert items["1"]["facility"] == "0.5"
    assert (out / "ann.jpg.graded.png").exists()
    assert (out / "ann.jpg.choices.png").exists()
    with zipfile.ZipFile(out / "scores.xlsx") as z:
        parts = {n: ElementTree.fromstring(z.read(n)) for n in z.namelist()}  # all valid XML
        sheet = parts["xl/worksheets/sheet1.xml"]
        names = [t.text for t in sheet.iter() if t.tag.endswith("}t")]
    assert names.index("ann") < names.index("bob") < names.index("broken")

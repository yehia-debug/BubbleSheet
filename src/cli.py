"""Batch grading CLI, printable template generator and debug exports.

Run from the project root:  python -m src.cli --generate-template
"""

import argparse
import csv
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np

from .grader import (
    AMBIGUOUS_MARGIN,
    FILL_THRESH,
    FLAGGED,
    LETTERS,
    NONE,
    classify,
    fill_ratio,
    item_analysis,
    load_key,
)
from .sheet import (
    BUBBLE_R,
    HEIGHT,
    MARKER_CENTRES,
    MARKER_SIZE,
    ORIENTATION_BAR,
    WIDTH,
    layout,
    load_image,
    process_sheet,
    save_image,
)

GREEN, RED, ORANGE, BLACK = (0, 160, 0), (0, 0, 220), (0, 165, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_template(n_questions, n_choices, scale=3):
    """Printable sheet as a grayscale image, `scale` times the canonical size."""
    centres = layout(n_questions, n_choices) * scale
    sheet = np.full((HEIGHT * scale, WIDTH * scale), 255, np.uint8)

    def box(x0, y0, x1, y1):
        cv2.rectangle(sheet, (x0 * scale, y0 * scale), (x1 * scale - 1, y1 * scale - 1), 0, -1)

    def text(value, x, y, size):
        cv2.putText(sheet, value, (x, y), FONT, size * scale, 0, 2 * scale, cv2.LINE_AA)

    half = MARKER_SIZE // 2
    for x, y in MARKER_CENTRES.astype(int).tolist():
        box(x - half, y - half, x + half, y + half)
    box(*ORIENTATION_BAR)
    text("ANSWER SHEET", 240 * scale, 60 * scale, 1.0)
    text("Name: ______________________", 90 * scale, 110 * scale, 0.7)
    text("Fill one circle completely. Erase fully to change.", 90 * scale, 140 * scale, 0.55)

    for q, row in enumerate(centres.tolist()):
        x, y = row[0]
        text(f"{q + 1:>2}.", x - 62 * scale, y + 6 * scale, 0.55)
        for c, (x, y) in enumerate(row):
            cv2.circle(sheet, (x, y), BUBBLE_R * scale, 0, 2 * scale, cv2.LINE_AA)
            if q == 0 or (n_questions > 25 and q == (n_questions + 1) // 2):
                text(LETTERS[c], x - 7 * scale, y - 22 * scale, 0.6)
    return sheet


def generate_template(output_dir, key_path, n_questions, n_choices):
    output_dir.mkdir(parents=True, exist_ok=True)
    template = output_dir / "template.png"
    save_image(template, draw_template(n_questions, n_choices))
    print(f"Template:   {template}")
    if key_path.exists():  # never clobber an instructor's real key
        print(f"Answer key: {key_path} already exists, left unchanged")
        return
    key_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{q + 1}. {LETTERS[q % n_choices]}" for q in range(n_questions)]
    key_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Answer key: {key_path} (SAMPLE - edit it before grading)")


def mark(image, contour, colour, thickness=3):
    (x, y), _ = cv2.minEnclosingCircle(contour)
    cv2.circle(image, (int(x), int(y)), BUBBLE_R + 4, colour, thickness, cv2.LINE_AA)


def choices_image(warped, grid, ratios, answers, marked_from):
    """Green around each chosen answer (right or wrong); orange where a person must decide."""
    out = warped.copy()
    for row, row_ratios, answer in zip(grid, ratios, answers):
        if answer == FLAGGED:
            for contour, ratio in zip(row, row_ratios):
                if ratio >= marked_from:
                    mark(out, contour, ORANGE)
        elif answer != NONE:
            mark(out, row[LETTERS.index(answer)], GREEN)
    return out


def annotate(warped, grid, ratios, answers, key, marked_from):
    """Green = right, red = wrong, orange = review; thin green shows the missed answer."""
    out = warped.copy()

    def circle(q, c, colour, thickness=3):
        mark(out, grid[q][c], colour, thickness)

    for q, (answer, correct) in enumerate(zip(answers, key)):
        right = LETTERS.index(correct)
        if answer == FLAGGED:
            for c, ratio in enumerate(ratios[q]):
                if ratio >= marked_from:
                    circle(q, c, ORANGE)
        elif answer == correct:
            circle(q, right, GREEN)
        else:
            if answer != NONE:
                circle(q, LETTERS.index(answer), RED)
            circle(q, right, RED if answer == NONE else GREEN, 1)

    score = sum(a == k for a, k in zip(answers, key))
    flagged = [str(q + 1) for q, a in enumerate(answers) if a == FLAGGED]
    width = warped.shape[1]
    banner = np.full((90, width, 3), 255, np.uint8)
    total = f"Score {score}/{len(key)} ({100 * score / len(key):.0f}%)"
    cv2.putText(banner, total, (20, 38), FONT, 1.0, BLACK, 2, cv2.LINE_AA)
    if flagged:
        cv2.rectangle(banner, (0, 52), (width, 89), ORANGE, -1)
        note = f"NEEDS REVIEW: Q{', Q'.join(flagged)}"
        cv2.putText(banner, note, (20, 78), FONT, 0.6, BLACK, 1, cv2.LINE_AA)
    return np.vstack([banner, out])


def grade_image(path, key, n_choices, fill_thresh, margin, debug_dir=None):
    """Grade one photo -> (answers, annotated image, chosen-answers image)."""
    stages = {}
    try:
        warped, binary, grid = process_sheet(load_image(path), len(key), n_choices, stages)
    finally:  # keep the stages that worked: that is what explains a failure
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            for name, image in stages.items():
                save_image(debug_dir / f"{path.name}.{name}.png", image)
    ratios = [[fill_ratio(binary, contour) for contour in row] for row in grid]
    answers = [classify(r, fill_thresh, margin) for r in ratios]
    marked_from = fill_thresh - margin
    graded = annotate(warped, grid, ratios, answers, key, marked_from)
    return answers, graded, choices_image(warped, grid, ratios, answers, marked_from)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


# Excel cell styles: indexes into <cellXfs> below.
PLAIN, HEADER, RIGHT, WRONG, REVIEW = 1, 2, 3, 4, 5


def xlsx_styles(ns):
    def solid(rgb):
        colour = f'<fgColor rgb="FF{rgb}"/>'
        return f'<fill><patternFill patternType="solid">{colour}</patternFill></fill>'

    def xf(font, fill):
        return (
            f'<xf fontId="{font}" fillId="{fill}" borderId="1" applyAlignment="1">'
            '<alignment horizontal="center" vertical="center"/></xf>'
        )

    fonts = '<font><sz val="11"/><name val="Calibri"/></font>'
    fonts += '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
    fills = '<fill><patternFill patternType="none"/></fill>'
    fills += '<fill><patternFill patternType="gray125"/></fill>'
    fills += "".join(map(solid, ("1F4E78", "C6EFCE", "FFC7CE", "FFD966")))
    thin = "".join(
        f'<{s} style="thin"><color rgb="FFBFBFBF"/></{s}>'
        for s in ("left", "right", "top", "bottom")
    )
    xfs = "<xf/>" + xf(0, 0) + xf(1, 2) + xf(0, 3) + xf(0, 4) + xf(0, 5)
    return (
        f'<styleSheet xmlns="{ns}/spreadsheetml/2006/main">'
        f"<fonts>{fonts}</fonts><fills>{fills}</fills>"
        f"<borders><border/><border>{thin}</border></borders>"
        f"<cellStyleXfs><xf/></cellStyleXfs><cellXfs>{xfs}</cellXfs></styleSheet>"
    )


def write_xlsx(path, table, widths):
    """A styled one-sheet .xlsx using only the standard library.

    `table` is a list of rows of (value, style); the first row is frozen as the header.
    """

    def cell(value, style):
        if isinstance(value, (int, float)):
            return f'<c s="{style}"><v>{value}</v></c>'
        return f'<c s="{style}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'

    data = "".join(f"<row>{''.join(cell(*c) for c in row)}</row>" for row in table)
    cols = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths, 1)
    )
    ns = "http://schemas.openxmlformats.org"
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    rel = f"{ns}/officeDocument/2006/relationships"
    parts = {
        "[Content_Types].xml": f'<Types xmlns="{ns}/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{kind}.sheet.main+xml"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{kind}.styles+xml"/>'
        f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{kind}.worksheet+xml"/>'
        "</Types>",
        "_rels/.rels": f'<Relationships xmlns="{ns}/package/2006/relationships">'
        f'<Relationship Id="r1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>",
        "xl/workbook.xml": f'<workbook xmlns="{ns}/spreadsheetml/2006/main" xmlns:r="{rel}">'
        '<sheets><sheet name="Grades" sheetId="1" r:id="r1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{ns}/package/2006/relationships">'
        f'<Relationship Id="r1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="r2" Type="{rel}/styles" Target="styles.xml"/>'
        "</Relationships>",
        "xl/styles.xml": xlsx_styles(ns),
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{ns}/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane xSplit="1" ySplit="1" topLeftCell="B2" state="frozen"/></sheetView></sheetViews>'
        f"<cols>{cols}</cols><sheetData>{data}</sheetData></worksheet>",
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def grade_table(rows, key):
    """Best score first, unreadable papers last; answers coloured by right/wrong/review."""
    header = ["Student", "Score", "Out of", "Percent", "Status", "Questions to check"]
    header += [f"Q{q + 1}" for q in range(len(key))]
    table = [[(title, HEADER) for title in header]]
    for row in sorted(rows, key=lambda r: (-r.get("score", -1), r["student"])):
        if row["status"] == "ERROR":
            table.append(
                [(row["student"], PLAIN), ("", PLAIN), ("", PLAIN), ("", PLAIN)]
                + [("Could not read", WRONG), (row["error"], PLAIN)]
            )
            continue
        review = row["status"] == "NEEDS_REVIEW"
        line = [(row[f], PLAIN) for f in ("student", "score", "total")]
        line += [(f"{row['percentage']:g}%", PLAIN)]
        line += [("Check by hand", REVIEW) if review else ("OK", RIGHT)]
        line += [(row["flagged_questions"].replace(" ", ", "), PLAIN)]
        for q, correct in enumerate(key):
            answer = row[f"q{q + 1}"]
            style = REVIEW if answer == FLAGGED else RIGHT if answer == correct else WRONG
            line.append(({FLAGGED: "?", NONE: "-"}.get(answer, answer), style))
        table.append(line)
    return table


def grade_batch(args):
    key = load_key(args.key, args.choices)
    images = sorted(
        p for p in args.input_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not images:
        print(f"No .jpg/.png images in {args.input_dir}")
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = Path("data/debug") if args.debug else None

    rows, all_answers, failed = [], [], 0
    for path in images:
        annotated_path = args.output_dir / f"{path.name}.graded.png"
        choices_path = args.output_dir / f"{path.name}.choices.png"
        try:
            answers, annotated, chosen = grade_image(
                path, key, args.choices, args.fill_thresh, args.margin, debug_dir
            )
        except (ValueError, OSError, cv2.error) as error:  # one bad photo must not stop the batch
            failed += 1
            annotated_path.unlink(missing_ok=True)  # no stale result from an earlier run
            choices_path.unlink(missing_ok=True)
            rows.append({"student": path.stem, "status": "ERROR", "error": str(error)})
            print(f"{path.name}: ERROR {error}")
            continue
        save_image(annotated_path, annotated)
        save_image(choices_path, chosen)
        all_answers.append(answers)
        score = sum(a == k for a, k in zip(answers, key))
        flagged = [str(q + 1) for q, a in enumerate(answers) if a == FLAGGED]
        row = {
            "student": path.stem,
            "score": score,
            "total": len(key),
            "percentage": round(100 * score / len(key), 1),
            "status": "NEEDS_REVIEW" if flagged else "OK",
            "flagged_questions": " ".join(flagged),
        }
        row.update({f"q{q + 1}": a for q, a in enumerate(answers)})
        rows.append(row)
        print(f"{path.name}: {score}/{len(key)} {row['status']}")

    fields = ["student", "score", "total", "percentage", "status", "flagged_questions", "error"]
    fields += [f"q{q + 1}" for q in range(len(key))]
    write_csv(args.output_dir / "scores.csv", rows, fields)
    widths = [24, 8, 8, 10, 16, 22] + [6] * len(key)
    write_xlsx(args.output_dir / "scores.xlsx", grade_table(rows, key), widths)
    analysis = item_analysis(all_answers, key) if all_answers else []
    write_csv(
        args.output_dir / "item_analysis.csv",
        analysis,
        ["question", "key", "facility", "blank", "flagged", "note"],
    )
    if analysis:
        hardest = ", ".join(f"Q{r['question']} ({r['facility']:.0%})" for r in analysis[:3])
        print(f"Hardest questions: {hardest}")
    print(f"Graded {len(all_answers)}, failed {failed}. Results in {args.output_dir}")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Grade photographed bubble sheets.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--key", type=Path, default=Path("data/raw/Rightanswers.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--questions", type=int, default=20, help="for --generate-template, 1-50")
    parser.add_argument("--choices", type=int, default=4, help="2-5")
    parser.add_argument("--fill-thresh", type=float, default=FILL_THRESH)
    parser.add_argument("--margin", type=float, default=AMBIGUOUS_MARGIN, help="borderline band")
    parser.add_argument("--generate-template", action="store_true")
    parser.add_argument("--debug", action="store_true", help="save stage images to data/debug/")
    args = parser.parse_args(argv)
    if not 0 < args.margin < args.fill_thresh <= 1:
        parser.error("need 0 < --margin < --fill-thresh <= 1")

    try:
        if args.generate_template:
            generate_template(args.output_dir, args.key, args.questions, args.choices)
            return 0
        return grade_batch(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())

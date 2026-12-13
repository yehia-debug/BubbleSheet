# Bubble-Sheet Exam Grader

Grades photos of multiple-choice answer sheets on your own computer, for teachers who do not have a scanner-based OMR machine. It uses classical computer vision (OpenCV), with no neural networks, so every step can be saved as a picture and checked.

On a set of 145 photos of a three-column, 30-question sheet, 144 were read and their readings matched the set's labels on 99% of answers (4,277 of 4,320).

## Demo

![A filled sheet, its graded result and the score spreadsheet](docs/demo.gif)

## Example result

![Green circles on the chosen answers](docs/result-1.jpg)

Green marks the answer the program read from each bubble (the chosen answer). It does not show whether that answer is correct; `scores.xlsx` does that.

## Quick start

1. Install [Python 3.12 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Print [docs/template.png](docs/template.png) (30 questions, A-D), have it filled in, and photograph each sheet. Put the photos in `data/raw`.
4. Start it:
   - **Windows:** double-click `run.bat`.
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder.

The first start downloads the requirements and takes a few minutes.

**Set the correct answers.** The first run creates `data/raw/Rightanswers.txt` with sample answers. Replace them with yours, one per line (`1. A`), and run again.

Results are saved to `data/output`:

- `scores.xlsx` and `scores.csv`: one row per sheet
- `item_analysis.csv`: how many students got each question right
- `*.graded.png` and `*.choices.png`: the marked sheets

Always check the sheets marked for review, and spot-check the others.

## Options

Run these as `run.bat <options>` in a terminal (`sh run.sh <options>` on Mac / Linux):

| Option | Use |
|---|---|
| `--input-dir FOLDER` | grade photos from another folder |
| `--generate-template --questions 20 --choices 5` | make a different sheet (1-50 questions, 2-5 choices) |
| `--choices 5` | grade a five-choice sheet |
| `--debug` | save each processing step to `data/debug` |

## Supported sheets

The printed template, and one pre-printed design: three columns of 10 questions, choices A-D (shown in the demo). Other designs are not supported.

## How it works

Find the sheet (corner squares, or the outer bubbles) → flatten the perspective → adaptive threshold → measure how filled each bubble is → compare with your answers.

## License

[MIT](LICENSE)

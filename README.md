# Bubble Sheet Correction

A small web app that corrects multiple-choice answer sheets from a photo. You upload a picture of the sheet, it finds the sheet in the image, reads the filled bubbles, compares them with an answer key and returns the score.

> The code lives on the `master` branch. `main` only holds this README.

## How it works

1. `web_app.py` (Flask) serves the upload page in `templates/index.html`, saves the image under `static/uploads/` and calls the scanner.
2. `optik.py` holds `BubbleSheetScanner`: it turns the photo into a thresholded image, finds the four corners of the sheet and applies a perspective transform so the sheet is flat, locates the rows of bubbles, decides which bubble is filled in each row, and compares the result with `ANSWER_KEY`.
3. The sheet is 40 questions with 5 choices each. `ANSWER_KEY` is written in the code, so a different exam means editing that dictionary.

## Run it

```bash
pip install flask opencv-python imutils numpy
python web_app.py
```

Then open the address Flask prints and upload a photo of a sheet. Sample sheets are in `img/`.

## Notes

- The app was written for a fixed exam layout and a fixed answer key; the natural next step is to upload the key with the sheet instead of editing the code.
- `web_app.py` uses Flask's built-in `secret_key` placeholder and its development server, which is fine for a demo and not for anything public.

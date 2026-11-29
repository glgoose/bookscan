# OCR hill-climb log

Metric: `uv run python tests/ocr/gold.py score books/rummens <pdf>` (frozen 2026-11-30, see gold.py docstring).
Gold: 16 pages, 549 lines, 28226 characters, 4957 words (ADJUDICATION.md). Spell flags never score.

Held out: pages in odd 16-page blocks (17-32, 49-64, ..., 241-252), minus gold pages (`gold.HELD_OUT`, 116 pages).
Not transcribed, not inspected while tuning. A correction can only hurt by changing a word, so per round every word a
change alters on held-out pages is judged on its image crop: changed / judged right / judged wrong.

Only one book exists (`books/rummens`); cross-book generalisation is untested until a second raw set arrives.

## Step 2: hOCR route (2026-11-30)

ocrmypdf's two-phase API (`_pdf_to_hocr`, then `_hocr_to_ocr_pdf` on the same work folder) on all 252 pages, same
options as `bookscan build`: text layer byte-identical to one-shot ocrmypdf, page bitmaps identical to
`build/ocr.pdf` (tests/regress.py PASS), wall time 107 s vs 106 s one-shot (8 cores). An edited hOCR word reaches the
PDF text layer; hOCR boxes are in TIFF pixels with a per-word `x_wconf`. Verdict: the intermediate costs nothing,
so correction can work on hOCR words with confidences and image crops. Kept.

## Rounds

| round | change | all CER | body CER | notes CER | toc CER | held-out changed/right/wrong | kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | baseline: build 2026-11-29 (`build/ocr.pdf`) | 0.61% (172) | 0.13% (28) | 2.09% (141) | 0.54% (3) | - | - |

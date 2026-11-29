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
| 1 | re-read words under conf 90 with tesseract `--psm 8` on a padded 3x crop; take it if its confidence is higher | 0.49% (138) | 0.09% (19) | 1.72% (116) | 0.54% (3) | not judged | dropped: padding pulls in neighbour glyphs ("(red." -> "(red.),") |
| 2 | as 1, tight crop: the word box only, on a white margin | 0.48% (136) | 0.09% (19) | 1.69% (114) | 0.54% (3) | not judged | kept |
| 3 | + Apple Vision gate: keep a change only if Vision reads the new text | 0.54% (152) | 0.11% (22) | 1.90% (128) | 0.36% (2) | not judged | dropped: Vision misses many right changes |
| 4 | Vision veto instead: drop a change if Vision reads the original | 0.48% (135) | 0.09% (19) | 1.69% (114) | 0.36% (2) | not judged | kept |
| 5 | + also take psm 8 when Vision reads the same text (two engines against the first read), any confidence | 0.47% (132) | 0.09% (18) | 1.66% (112) | 0.36% (2) | not judged | kept |
| 6 | + ligature: fh/fm/fn/ft -> fi/ffi only when Vision reads that variant (1 word: efhciënter) | 0.46% (130) | 0.08% (16) | 1.66% (112) | 0.36% (2) | not judged | kept |
| 7 | + dropped words: uncovered ink in a line band, read alone and with the next word, inserted when a tesseract and a Vision read agree; blobs touching a word skipped | 0.36% (102) | 0.08% (16) | 1.25% (84) | 0.36% (2) | 109 / 75 / 9 (24 neutral, 1 unsure) | superseded by 10 |
| 8 | threshold 93 instead of 90 | 0.37% (104) | 0.09% (18) | 1.25% (84) | 0.36% (2) | not judged | dropped: no gain |
| 9 | threshold 85 instead of 90 | 0.37% (104) | 0.08% (16) | 1.28% (86) | 0.36% (2) | not judged | dropped: no gain |
| 10 | 7, but never change a word without a letter or digit (old and new) | 0.36% (103) | 0.08% (16) | 1.26% (85) | 0.36% (2) | 99 / 73 / 3 (22 neutral, 1 unsure) | **kept: final** |

All WER figures and run output: `gold.py score` per round PDF (rescored 2026-11-30 from the saved round PDFs).
Round 10 (all): CER 0.36% (103), WER 1.53% (76/4957); body WER 0.32% (12/3723), notes WER 5.51% (62/1125).
Against round 0: 172 -> 103 character errors (-40%), body 28 -> 16, notes 141 -> 85, toc 3 -> 2.
Round 0 equals the 2026-11-29 swap PDF in `~/Downloads` (scored 2026-11-30: 172, identical per group).

### Notes on the rounds

- **Stop rule.** Rounds 8 and 9 (threshold up and down) gave no gain over 7, so the climb stopped; 10 is a fix of
  a fault the crop sheet showed, not a new candidate.
- **10 over 7.** 7 scores one character better on gold, but its held-out crop sheet shows it altering correct
  print: six spaced dashes (– / —) became `_`, all on non-gold pages (gold p238 has one case too, "-" -> "r"). A
  lone dash has no letter for either engine to read, so 10 leaves such words alone. That costs two right changes
  ("(.…" -> "(…)" and "(…" -> "(" on p186) and one character on gold. Image evidence over score: 10 kept.
- **Held-out judge.** All 109 changes of 7 on held-out pages were judged on crops (`changesheet.py`, an opus
  subagent read each tile, I checked the six dash tiles, #13, #18 and the three remaining wrong ones myself).
  10 = 7 minus the ten punctuation-only rows, so its 99 keep their verdicts. Wrong in 10, all checked on the crop:
  p82 `box’` -> `box!`, p128 `‘bewijzen’` -> `‘bewijzen` (closing quote lost), p187 `oog-` -> `00g-` (old-style
  figures look like o). Neutral mostly means the note-number reading stays wrong while punctuation improves
  (`val.9` read as `vals`). A guard "a word of letters never gains a digit" would fix `00g-` but also undo
  right changes (`CO:` -> `CO2`, `voordeel.` -> `voordeel.5`, `was.“` -> `was.56`), so it is not added.
- **Not tried: an LLM vision reader.** The gold set was read by LLMs (ADJUDICATION.md), so an LLM corrector
  would share its readings and its score would leak.
- **Left over.** Most remaining errors are note numbers and quotes in the notes where tesseract and Vision agree
  on the same wrong reading (p250 `60` for 66). `bookscan check` on the final PDF: notes out of sequence 7 -> 4,
  missing 39 -> 34 (against the 2026-11-29 swap).

## Step 4: in `bookscan build` (2026-11-30)

`bookscan/ocrphase.py` runs the two ocrmypdf phases with ocrmypdf's own interpreter (read from the `ocrmypdf`
shebang); `bookscan/ocrfix.py` (rules of round 10, `VERSION` "1") corrects `build/hocr/` in between and writes
`build/hocr/changes.tsv`. Its version is part of the OCR digest, so a locked rebuild still splices.

- Determinism: the integrated build gives the same 265 changes and a byte-identical `pdftotext` layer as the
  scratch round-10 PDF; score 103.
- Full build on 8 cores: 3 min 24 s wall, split and assembly included. Of ocrfix, the re-read of 2357 words is the
  slowest step (89 s in the scratch run; ligature and blob reads about 10 s each). Its cost is one tesseract
  process per word, so batching the crops of a page into one tesseract call would speed it up most.
  Locked rebuild: 29 s, OCR kept.
- tests/regress.py: 0 differing pixels against the one-shot build and against the 2026-11-29 swap PDF.
  tests/splice_check.py PASS. tests/regress_shift.py: page 3 differs (122262 px), the same on the 2026-11-29 swap
  PDF, so it predates this change: page 3 equals the uncentred page moved by -139 px, frames.json says -136.

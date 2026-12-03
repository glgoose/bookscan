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
| 10 | 7, but never change a word without a letter or digit (old and new) | 0.36% (103) | 0.08% (16) | 1.26% (85) | 0.36% (2) | 99 / 73 / 3 (22 neutral, 1 unsure) | kept |
| 11 | 10 + rule 4 (note numbers by count) + drop a word read twice | 0.19% (55) | 0.07% (15) | 0.56% (38) | 0.36% (2) | +13 / 12 / 0 (1 neutral) | kept |
| 12 | 11 + rule 5 (years in old-style figures, Vision 2x) | 0.17% (47) | 0.07% (15) | 0.44% (30) | 0.36% (2) | +1 / 1 / 0 | kept |
| 13 | 12 + rule 6 (closing quote with tucked-in period/comma, read from ink) | 0.11% (32) | 0.07% (15) | 0.22% (15) | 0.36% (2) | +14 / 14 / 0 | **kept: final** |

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

## Round 11: note numbers by count (2026-11-30)

Note numbers were the largest group left in round 10 (55 of 103 characters on gold): in the endnote list the mark
in front of each note is small, often faint, and tesseract drops it or misreads it (`13` for 23, `38` for 35, `60`
for 66). Rule 4 in `bookscan/ocrfix.py` (`VERSION` "2") numbers them by counting:

- **Slots from ink.** The mark column is where the OCR's small digit words at a line start sit (x 134-175 px on
  Rummens). Every ink blob in that column that is under 0.75 of the median word height, is not part of a word
  running on past the column, and has a text line starting right of it, is a mark. Rummens: 87 marks on pp 247-251,
  which matches the image (notes 1-87, the last on p251).
- **Numbers from the count.** Known values are the OCR's digit words on a mark, or, where it has none, a single
  tesseract (psm 8) or Vision reading of the mark's 4x crop. Between two known marks whose difference equals their
  distance in the count, each mark gets its counted number. Before the first known mark the count runs back only
  if it lands on 1 at the first mark; past the last it continues only while an engine reads the expected number.
- **Result.** 36 numbers inserted or replaced, notes 1-86 now one unbroken run; note 87 (last mark on p251, no
  engine reads it) is left as it was. All 36 checked on a crop sheet: each matches its glyph. One (p250 `60` ->
  66) is ambiguous on the glyph alone (damaged second 6, both engines read 60); the run 64, 65, 66, 67 decides it.
- **Held-out disclosure.** p251 is a held-out page. Its faint marks (engines read 4 of 13) showed in the slot table
  and I then looked at its crop; that led to "a single engine read counts as a known value", which anchors the run
  on p251 (reads 84 and 86). The rule is general, but this one design step saw a held-out page.

Also in this round, a defect of rule 1: tesseract sometimes gives a closing bracket or a hyphen both inside a
word's box and as its own overlapping word (`(red.` + `),`). When the re-read made the word `(red.),`, the `),`
stayed and the text read `(red.), ),`. Rule 1 now drops the next word when its box overlaps and the new text ends
with it: 8 drops, 7 right, 1 neutral (p155 `**`, the note mark 44 already misread in round 10, now joined to the
word before it). Gold: 64 -> 55.

- Gold: 103 -> 55 characters (body 16 -> 15, notes 85 -> 38, toc 2). Words 76 -> 47. No note-number errors left
  on gold; what is left is quotes and punctuation in the notes, and `(2011)` read as `(201)` or `(20u)` (7 times:
  old-style 11).
- `bookscan check`: `note_numbers` also counts a digit word that hangs left of the page's text edge, as a mark
  that ocrfix inserted is rendered at its line's height and the old height test missed it. Round 10 build: 5 out of
  sequence, 22 missing; round 11: none.
- Build: 3 min 19 s wall (round 10: 3 min 24 s); rule 4 reads 87 crops. Two builds give the same 308 changes and
  an identical `pdftotext` layer. tests/regress.py: 0 differing pixels against round 10. splice_check PASS.

## Round 12: years in old-style figures (2026-11-30)

The book sets years in old-style figures; the 1 sits low and narrow, and tesseract reads "(2011)" as "(201)" or
"(20u)", often with confidence 85 to 93, so rule 1 never re-reads it. On gold this was 6 tokens (pp 247, 249, 250).

- Tried first: accept any digit token where Vision and a digit-whitelisted tesseract (psm 7 or 8) agree. Simulated
  on all 450 digit words: it caught 4 of 7, and reverted or emptied rule-4 note marks (13, 60, 74 to 85). Dropped.
- Whitelisted tesseract psm 7 alone flips between scales ('21', '(20).'); Vision at 2x read 2011 on all 7 plus
  p52, and kept legit 3-digit numbers (TOC '201', page refs '166.') at every scale tried (2, 3, 4, 6x).
- Rule 5: a token whose core is three characters starting like a year (15 to 20) is read by Vision from a 2x crop
  and takes that reading only if it is the same token with a four-digit year that starts with the old core's
  digits and keeps the brackets and punctuation. Runs before rule 4, so it never touches note marks.
- Result: gold 55 -> 47 (notes 38 -> 30); all 6 gold tokens fixed, no gold regressions. Held out: 1 new change
  (p52 '201' -> '2011', right on the crop). About 30 tokens, under 2 s. Build 3 min 54 s (round 11: 3 min 19 s;
  the step itself was timed at 1.5 s, the rest is variance in other steps). Regress 0 px, splice PASS, check:
  notes in sequence.

## Round 13: closing quotes read from ink (2026-11-30)

The face tucks a period or comma under a closing ’, so ’. and ’, print as one narrow mark. Tesseract reads it as
! or ;, or keeps only the quote or only the period. On gold this was the largest group left (notes).

- Vision re-read first: on the 10 gold cases it read 4 right (the ’, ones) and 0 of 6 ’. cases. Dropped.
- Ink instead: in the right end of the word the quote is a small mark above the x-height, a period a dot on the
  baseline, a comma a dot with a tail about 5 px below it. Measured as connected components, sizes in the word's
  x-height. Glenn approved using the quote pattern to pick the words; the punctuation itself comes from the ink.
- Rule 6: inside a quote opened with ‘ (same paragraph), the first word ending in ’ ! ; . ? whose ink shows a
  closing quote gets its end rewritten from the ink. A tall bar ending above the baseline keeps a real !.
- Result: gold 47 -> 32 (notes 30 -> 15), 11 gold tokens fixed, no gold regressions. All 44 changes in the book
  checked on crops: 30 non-held-out right, 14 held-out right. Ink only, no reading engine: build 3 min 7 s.
  Regress 0 px, splice PASS, notes 1-86 in sequence.
- Missed: p249 'Zeitgeist.' (its opening ‘ was read as “, so no quote is open).
- Seen on the held-out sheet, not tuned on: p147 'elite:' -> 'elite’,' is a rule 1 change from round 10
  (psm 8 read), the page has elite’. (wrong before, wrong after).

## Round 14: note marks in the body, and links (2026-11-30)

The superscript note marks in the body were not in the text layer as numbers: 3 of 87 had the right digits, the
other 84 were junk glued to the word (°, *, a false ’ or ”) or nothing. Needed for note links, so it went into
ocrfix (rule 7) rather than a detector in the link step: text layer, gold and links all gain.

- Detector: ink components in the line band that sit raised (bottom above baseline - 0.4 x-height, 0.35 to 0.9
  x-height tall, no letter ink below), not shaped like the book's own quotes. The quote template is learnt per
  book from the first glyph of words read as opening with ‘ (0.4 s); the hand template it replaced correlates
  0.76 to 0.79 with it. 122 candidates, all 87 true marks among them, 33 false.
- Numbering: the count 1..N aligned to the candidates (dynamic programming over read, part-read, or unread with a
  gap); 87/87 right, 0 wrong, 0 false candidates numbered (checked against the hand truth after the full build).
- Text: the mark is glued to its word as printed (fases.5); junk is cut off by re-reading the word up to the mark
  (two engines agree, else the OCR's own prefix or stem), and a closing quote before the mark comes from the ink
  as in rule 6. All 87 rewrites checked on a contact sheet against the image.
- Rule 4 takes the body count: note 87 (unread in the list) is now inserted, notes 1-87 in sequence.
- Gold 32 -> 28 character errors (body 15 -> 11), no regressions. Regress 0 px.
- Rule 7 alone: 11-13 s on 8 cores (detection about 2.5 s, the rest 4x crop reads and word re-reads).
- Links (bookscan/links.py, after pdftoc-add): 87 note links each way and 22 URL links (11 recipe URLs, one
  annotation per printed line), 3.6 s. pdf.js 4.10.38 and macOS PDFKit: 87/87/22, 0 dead. PDF/A-2B still passes
  (validator 0.9 s); the render phase now pins `output_type=pdfa-2`, internal backend.
- Full build with OCR: 3 min 59 s (round 13: 3 min 7 s). Rule 7, links and the PDF/A check add about 18 s of that; the rest is run-to-run variance in the tesseract phase (rounds 11 and 12 differed by 35 s with a 1.5 s step). Build with OCR reused: 32-35 s.

## TODO: a local LLM, once there is a machine for it

On this M1 with 8 GB, gemma3:1b (ollama) as a line corrector took gold from 103 to 3010 character errors (0 lines
better, 71 worse, 0.88 s per line): dead. Not tested: a 3-4B model such as qwen2.5:3b (1.93 GB download). Worth
a test on a machine that runs local LLMs comfortably, with these limits in mind:

- Only lines with a low-confidence word need it (1965 of 8450 lines on Rummens), so its cost scales with that.
- It cannot fix what is not in the language: note numbers, page numbers, URLs and years need the image or the count.
- Gold leak: the gold set was read by LLMs (ADJUDICATION.md), so an LLM corrector's gold score would be flattering.
  Judge it on held-out crops (`changesheet.py`) instead.
- Keep the image tie: accept an LLM suggestion only when tesseract or Vision reads the same text on the crop.

## Round 15: third outline level and contents-page links (2026-11-30)

- **Outline level 3:** the 48 italic subheadings inside the sections (e.g. p168 "Het democratisch nationalisme") are in `books/rummens/toc.tsv`. Found by layout (a short line with about 30 pt above and 17 pt below, no closing punctuation), 2 added that end in a closing quote (p84, p111), 2 the TOC-name filter had dropped (p31, p94); each checked on a contact sheet. Titles read from the image (6 OCR fixes, e.g. Delberatieve, medtattsering). `pdftoc-add` placed all 48 within 25 pt of the detected line.
- **Contents links:** each line of the printed contents (pp 5-6) links to the outline entry it names, with the outline's own `/Dest`. Matched by printed page number + title (numbering prefix dropped), so pairs on one page (2 and 2.1 at 57, 6 and 6.1 at 201) go to their own target. p5 "Inleiding ... 7": OCR dropped the 7, matched on title alone. 27/27 lines; pdf.js 4.10.38 and PDFKit 114 forward links, 0 dead. Runtime of the link step 3.7 -> 5.0 s. Regress 0 px, PDF/A-2B passed.

## Round 16: rule 8 (word boxes) and recipe metadata (2026-11-30)

The page examples behind ocrfix rule 8 live here, not in the code (the code describes the cases generically).

- **Overlapping word boxes:** 32 pairs in the hOCR (31 changes), 30 in the PDF word layer (pymupdf, ix > 1 pt). Examples: p9 "Alternative" (italic) over "für"; p253 the eb83 URL box over the rest of its line; drop caps (p5, p27, p131, p163) over the next line's first letters; "(…" over ")".
- **Large overlap** (most of the next word): the box is trimmed to its last ink before the next word. Correct on every case on the contact sheet.
- **Small overlap**: first tried trimming the box to its ink, which cut "of" to "o" in 5 cases (p31 twice, p120, p141, p252): tesseract starts the next word ("geen", "voor", "zelfs", "niet.", "this") on the stem of the f, and the f's hook touches the next glyph, so no blank column separates them. A connected-components test and a least-ink column both failed on those (the least-ink column is the o-f gap). Now: the widest run of blank columns in the middle band of the line (no ascenders, descenders, hooks) within a third of the line height of the overlap; boxes end and start at its edges. Also fixes p206 "van Justitie" (the J's tail under the n). All 33 tiles checked on a contact sheet.
- **Braces:** p252 "(red.)," + "}," and p253 "(2014" + "}.": Vision reads nothing from the brace crop alone, but reads the union with the word before it correctly; the pair becomes "(red.)," and "(2014).".
- Result: overlaps 30 -> 0 (PDF), gold 28 -> 26 (notes 15 -> 13), text changes only the 2 brace words, regress 0 px against round 15, outline 12/18/48, links 87/22/27, PDF/A-2B passed. Rule 8 alone: about 1 s on 8 cores (first version 68 s, then sorted boxes + bisect).
- **Metadata:** recipe [book] takes optional publisher, year, isbn, rights (Rummens: from the imprint, p254), written to XMP dc:publisher, dc:date, dc:identifier (urn:isbn:), dc:rights. PDF/A-2B accepts dc: fields but not prism:. The OCR cache key now covers only lang (not all of [book]), so a metadata change costs no OCR run.
- Full build with OCR: about 4.3 min; cached: about 35 s.

## Round 17: accessibility tags (2026-11-30)

`bookscan/tags.py`, after the link step: a structure tree built from the hOCR and the outline, no OCR rerun.

- **Precondition, measured:** the text layer has one BT..ET block per hOCR line with text and one Tj per word, in hOCR order: 0 mismatches over 252 pages. A page where the counts differ is left untagged and named in the build output (none on Rummens).
- **pdf.js** finds the tree only through `/StructParents` on the page; with it on the text-layer form alone, `getStructTree` returned an empty root. Both are set.
- **Headings:** the outline dest names the closest line at or below its top. First version took the first such line in hOCR order and tagged whole hOCR paragraphs: p29 "1. Vrijheid als democratisch project" and "Democratische waarden" share one paragraph and became one H2; p247 picked a stray "7" above "Noten". Now line-level and the closest line. Titelpagina and Imprint have a dest at the page top and tag no line. 76/76 (H1 10, H2 18, H3 48).
- **Artifacts:** the page image, and band lines (top/bottom 6%) whose text stands on 3+ pages: 234 running heads. Missed: "BESLUIT" (1 page) and "NOTEN" (2 pages), under the repeat threshold, so tagged as P. Rummens has no printed folios in the hOCR.
- **Links:** 223 /Link elements with /OBJR, each in the paragraph that holds its centre.
- **Runtime:** first version 16 s, all in unpacking pikepdf content-stream instructions as tuples (~26 us each, ~1250 per page, twice). Reading `.operator` instead: 0.7 s.
- Result: regress 0 px against round 16, text and word boxes identical on all 252 pages, links 223, outline 78, PDF/A-2B passed, +112 KB (7.61 -> 7.72 MB, +1.5%). Search unchanged: pdf.js 12/12 split words, PDFKit 3/12.

## Round 18: note tags and PDF/UA-1 (2026-11-30)

- **veraPDF 1.30** now checks the build when it is on PATH (`pdfa()` in cli.py): PDF/A-2B and PDF/UA-1, failed rules printed per clause. Without it, the pikepdf check as before. Round 17 failed UA-1 on: links without /Contents (7.18.1, 7.18.5) and no pdfuaid:part in the XMP.
- **Link /Contents:** text from the recipe language (nl, en, de, fr; else en): "Naar noot 5", "Terug naar notenteken 5", "Naar <outline title>" for contents lines, the URI for URL links.
- **XMP:** pdfuaid:part=1 plus its pdfaExtension schema declaration (PDF/A rejects an undeclared namespace). Written only when no page fell back to untagged.
- **Notes:** each note in the list is a /Note with a unique /ID, its body marks a /Reference around the /Link. A note starts at the line its number bbox (notes.tsv) overlaps; a number alone on its own hOCR line joins the note but does not start it. Continuation lines: gap < 0.8 line height (the larger of the 2 lines, else short last lines on p251 were orphaned), x0 within 40 px. A note continues across a page break only when the next page has notes. Kids on another page than the Note's /Pg go in an MCR.
  - First version put note 7 before note 1 (hOCR order): Note slots now sorted by top per page.
  - "NOTEN" (2 pages, under the repeat threshold) was swallowed into note 36: a band line whose text is an outline title is now an artifact unless it is the heading the outline points at. Artifacts 234 -> 237 (BESLUIT and NOTEN now out of the reading order).
- **Link parents:** links at document level 56 -> 0. Back links: the note rect includes its number bbox. Contents links span title .. page number and centre in the gap between the 2 columns: when the centre hits no element, the element with the largest overlap.
- Result: 87/87 notes in order, 87 references, 844 P, 76 H, 223 links; veraPDF PDF/A-2B and PDF/UA-1 passed; regress 0 px against round 17; text and word boxes identical (pdftotext -bbox md5).

## Round 19: two more books, footnotes, folio labels, index links, URLs, headings, PDF/A-2A (2026-11-30)

Test books from Zotero, rendered with pdftoppm into `raw/` (gitignored): Catalano, *A Commentary on Jean-Paul Sartre's Being and Nothingness* (English, footnotes, index), and Roberts, *Marx's Inferno* (English, endnotes, URLs, index). Neither has a toc.tsv.

- **Footnotes** (ocrfix 7, `footnotes()`): a zone of smaller print under the body after a wider gap; the numbers that start its lines, in a run. Rule 7 then searches only those pages, above the zone, and gives each page its own numbers (`number_page`, an order-keeping assignment). Catalano: 103 of 111 notes linked both ways; 8 without a partner (a number read as a letter, a mark tesseract never saw). Roberts (endnotes): 188 linked, 34 without a partner, mostly endnote-list pages where a page reference opens a line.
- **Folio labels** (`labels = "folio"`, labels.py): page numbers read from the first and last line, confirmed by a neighbour with the same offset. Catalano: i-xvi and 1-240, and 12 printed pages not in the Zotero copy, reported with the PDF pages they fall between (e.g. "2 between pdf 28 and 33 (13..20)"); those pages have text, so the copy is incomplete, not a blank-page skip. Roberts: [1], i-xvi on pdf 2-17, 1-282 on pdf 18-299.
- **Index links:** lines on a page where 60%+ of lines end in a locator; each locator links to the top of the printed page it names. Catalano 994 locators on 7 pages (69 name a page missing from the scan, listed); Roberts 814 on 3 pages.
- **URLs from the text** (links.py): a URL-like word joined with its continuation on the next line, linked when a GET answers below 400 (cache `build/urls.json`). The answer separates misreads: Roberts p iv `lcen.loc.gov` (printed lccn) no host, p 273 `on.rt.com/ttmté6y` (printed ttmt6y) 404, the correct forms 200. Joined across the line break: 3 of 5 Roberts URLs exact as read. p 276 oxfordreference 404s as printed (a dead link in the book). Misreads are listed with "add a [[url]] entry" and the build goes on.
- **Headings from type size** (headings.py), when the recipe has no toc: the block of large lines (x_size >= 1.2x the median, one >= 1.45x) that opens a page. Against Rummens' toc.tsv: depth 1 10/10, depth 2 0/18 and depth 3 0/48 (set in body size, not findable by size). A smaller first line is the label ("Inleiding: Democratie in crisis", "Part One: The Problem of Nothingness"), a bare number gives "1. The Origin of Negation". Front matter with display type (3.5x) becomes one "Title page" entry. Catalano 26 entries, wrong: p2 (half-title) and p244 (a publisher's ad, "Philosophy"); Roberts 8, all right. Contents lines without an entry are a warning with the automatic outline, a stop with toc.tsv.
- **PDF/A-2A:** tags.claim_pdfua sets pdfaid:conformance A next to pdfuaid:part 1 (all pages tagged); veraPDF checks 2a and ua1. Catalano, Roberts and Rummens pass both. Why 2a and not 3 or 4: vault note PDF-A.

Experiments that did not make it (/radical):

| option | result | verdict |
| --- | --- | --- |
| second tesseract read on 2x/3x crops, replace where both agree | char errors 26 -> 97 (2 of 16 wrong lines fixed, 33 broken) | dead |
| Apple Vision (VNRecognizeTextRequest) as second engine | e5rt error 13 in accurate mode on this Mac (fast mode reads, but worse) | not testable here |
| URLs from the text plus GET check | 3/5 exact after joining; misreads 404 or no host | built |
| headings by type size | depth 1 10/10 | built |

**Apple Vision broke, ocrfix did not notice.** During this round accurate recognition (level 0) started failing system-wide on this Mac: `e5rt ... precompiled_compute_operation ... 13`, from Python and from a Swift script alike; fast mode (level 1) still reads. `vision()` ignored the result of `performRequests_error_` and returned '', so every rule that compares with a Vision read (1, 2, 3, 5, 7, 8) quietly did less. Rummens rebuilt with fresh tesseract output (state.json had no "tess" key yet): gold char errors 26 -> 39, note pairs 87 -> 72 (marks on p103 "staat.”" and p154 "extremisme.*" missed, so rule 4 numbered nothing on p251). HEAD's ocrfix on the same hOCR gives the same counts, so the cause is Vision, not this round's code; page images 0/252 differ. Fix: `vision()` raises on a refused request, and `correct()` starts with a self-test (render "Hello world", read it) that stops the build with the error and "restart the Mac". Tested both ways: stops at level 0 now, passes with level 1. Catalano and Roberts were corrected while Vision was down, so their ocrfix counts above are lower bounds; rebuild all three once Vision reads again.

**After a restart (2026-12-01) Vision reads again.** Rebuilt with tesseract reused and ocrfix rerun:

| book | gold char errors | note pairs | headings tagged | veraPDF 2a + ua1 |
| --- | --- | --- | --- | --- |
| Rummens | 26 (was 39 with Vision down) | 87/87 | 76 (10/18/48) | pass |
| Catalano | no gold | 103 | 25 of 26 entries (title page tags no line) | pass |
| Roberts | no gold | 187 (188 with Vision down) | 8 | pass |

Rummens page images 0/252 differ from the degraded build. Its final.pdf replaced the Zotero attachment (new key PEXHH5YQ, old Q6G9KVXD in the trash; no annotations to move).

- **Tags fix:** with the row-based running-head rule of this round, a chapter opener's title is the page's top row and its text repeats as a running head elsewhere, so it was marked Artifact and the outline's H1 fell on the next line: Rummens lost the H1 of chapters 2 and 6 (76 -> 74 headings) and note 1, whose line under "Noten" took the H1. The line the outline dest points at is now never an artifact (`covers(title, text) >= 0.9`). The change landed inside commit a04cf8f (made by another session that committed the working tree), not under its own message.
- **Open, Roberts:** with Vision on, rule 1 re-reads a footnote number glued to its word as a letter: pdf p75 "⁵Marx," -> "SMarx,", "⁶British" -> "¢British", "power,⁴" -> "power,*". The page then has no marks or notes in notes.tsv. A superscript digit at the start of a footnote line (or after body punctuation) should be split off before rule 1 compares readings.
- **Round 20, superscript note numbers (ocrfix VERSION 8):** rule 1 now sets aside a re-read that only adds a leading glyph to a capitalised word ("Marx," -> "SMarx,"). It crops the raised ink left of the word (sup_span) and reads it with a digit whitelist on tesseract and with Vision. When both give the same digits, the digits replace the glyph. A quote mark is kept. Anything else keeps the old word.
  - Result: Roberts 34 such words, only 3 read the same on both engines. Pairs stay at 187, 37 without a partner. Catalano and Rummens have 0 such words. Rummens gold 26, regress PASS against v7. veraPDF passes on all three.
  - Tried and dropped, numbering from the sequence: notes with an indented first line plus raised ink (Roberts: 72 of 143 numbered starts), numbered book-wide by Viterbi (run on by 1, jumps and restarts cost, agreeing reads score). Roberts went from 143 to about 800 footnote starts, but the counts fall short of the printed numbers: from the chapter opening at pdf p121 there are 28 starts before p129, where the first note is 34, and 85 before p144, where it is 109. Missed starts shift every number after them, so a number from the sequence is wrong more often than the read. The code is in the scratchpad only (ocrfix-seq-experiment.py), not in the repo.
  - Still open: the missed starts are note lines that tesseract merges with the line above or reads as continuation. A start detector that is better than "indent plus raised ink" is needed before the sequence can fill numbers.
- **Round 21, LLM proofread pass (experiment only, 01-12-2026):** `claude -p --model sonnet`, Read tool only, in a folder with just the gold line strips (gold.py strips) and the OCR text per line from final.pdf, no gold text. Asked to return only lines whose OCR differs from the print. 116 strips in 4 parallel batches.
  - Kill criterion set before the run: errors to 13 or fewer, at most 2 correct lines broken.
  - Raw: CER errors 26 -> 11, WER 27 -> 7, 15 lines fixed, 3 broken. All 3 broken lines are "..." written as the one-character ellipsis. With that mapped back to "..." (a rule chosen after seeing the result): CER 26 -> 2, WER 27 -> 4, 0 broken.
  - Fixed: the missing contents page number "7", "1" -> "1.", ISDS (3 lines, one read "18D$"), cen, Delberatieve, Multtculturalisme, Pp., 20? -> 20th, quote marks, spaces in URLs, dpi4-2i.pdt.
  - Left: "id," for "id.", "Antwerpen/ Amsterdam", "beginselverklaringo" (o for 0).
  - Not counted by the metric: 8 lines where it changed a dash or a straight quote into another form. A real pass must keep the OCR's dashes and quotes or check them on the image.
  - Roberts superscripts, same route: 9 crops (7 with a note number, 2 controls without), 9 of 9 right. ocrfix's two engines agree on 3 of 34 glued words in the book.
  - Not yet shown: held-out pages (the adjudication procedure above), mapping line fixes back to hOCR words (splits, merges, an inserted word needs a box), cost and time for a whole book.
  - Also tried, a word-list check (option C): flag OCR words absent from the macOS Dutch dictionary plus the book's own word counts. 0 of the gold errors flagged that the pass above did not fix, 87 correct words flagged. Dropped.
- **Round 22, llmfix (pdf-tools `lib/llmfix.py`, `bin/llmfix`, branch feat/llmfix):** the round 21 pass as a module on the hOCR, after ocrfix. Strips of 5 printed lines, 29 strips per `claude -p --model sonnet` call, the returned lines mapped back to words. Applied only: a word edit of at most 2 characters (or a third of the word), a merge, a split, a word at the line end over unboxed ink. Refused: dash or quote swaps, deletions, other shapes. Each edit to llmfix.tsv, each refused line to llmfix-refused.tsv. Scored on the hOCR (29 errors before the pass; the PDF scorer gives 26 on the same text).
  - First run, gold pages: 29 -> 10, 2 new errors. Claude dropped a period ("Zeitgeist’." -> "Zeitgeist’") and glued a note number to its note ("72 Herman" -> "72Herman"). Guards added: a word edit that drops . , ; : is refused, a merge with an all-digit word is refused, and the prompt says a note number at the start of a note stays apart.
  - Second run (fresh calls, 148 strips in 6 calls): 29 -> 5 char errors (WER 6), 18 edits, 0 new errors. Left: contents page number "7" (no line-end ink found or not returned), "(… )" (Claude's "( ... )" is a replace shape the mapper refuses), "Antwerpen/ Amsterdam", "beginselverklaringo".
  - Held-out pages 17 to 32 (119 strips, 5 calls): 2 edits, both right on the scan crop (p22 "cen" -> "een", p31 "eerst" -> "eerst’,"). Refused: p27 drop cap "H: et" read as "Het" (a merge across the drop cap, left), "(…)" -> "(...)".
  - Not yet measured: wall time and usage for a whole book; Roberts superscripts through this pass.
- **Round 23, which model, which route, what it costs (/radical, 01-12-2026).** Same 5 pages for every arm (3, 126, 248, 249, 250: the pages with errors left after round 22, 65 strips). Lines still wrong on those pages after the pass:

  | arm | lines wrong | calls | tokens: cache write / cache read / output |
  | --- | --- | --- | --- |
  | sonnet, round 22 run | 4 | (part of 6) | |
  | sonnet, second run | 4 (fixed "Antwerpen/ Amsterdam", lost "1.") | 3 | 122k / 353k / 8.8k |
  | opus | 3 (fixed "Antwerpen/ Amsterdam") | 3 | 171k / 368k / 7.0k |
  | sonnet, images inline (one stream-json message, no Read calls) | 4 | 3 | 131k / 32k / 4.8k, `total_cost_usd` 0.58 |

  - Opus is within the spread of two Sonnet runs: the same model fixes "7", "1." or "Antwerpen/" on one run and not the next. No model reads "beginselverklaring0" or keeps "Zeitgeist’." with its period on every run.
  - Inline images: same result, a tenth of the cache reads and half the output. Each Read call re-sends the conversation, which is what the cache reads are.
  - Bug found in the inline replay: on p248 a note number is its own OCR line ("19"), Claude returned the whole note for it, and the insert rule placed it over the unboxed ink of the line: 15 lines doubled. An insert is now one word of at most 6 characters (llmfix VERSION 2).
  - Triage by tesseract confidence, no calls: strips whose lowest word confidence is under 80 are 61 of 148 on the gold pages and hold all 15 strips with an error (threshold set on these pages). On the held-out pages the strip with "cen" has minimum 85 (tesseract gives "cen" 93), so the filter would have missed it.
  - A URL misread can be settled without a model: both n-va.be forms 404 today, but the Wayback Machine has a 2020 snapshot of ".../beginselverklaring0.1.pdf" and none of the "o" form.
  - Triage with the macOS Dutch spell checker added (a strip is sent when its lowest confidence is under 80 or a word is not in the dictionary): gold pages 94 of 148 strips sent, 15 of 15 error strips caught; held-out pages 70 of 119 sent, 1 of 2 known errors caught ("cen" passes both checks). Saves about 40% of the calls and loses errors the model would fix: not worth it.
  - **Caveat on rounds 21 to 23:** the gold set is two blind LLM reads (sonnet, opus) adjudicated on crops, not a human transcription, and the warning above ("Not tried: an LLM vision reader") applies: llmfix's gold score leaks. What does not depend on the gold: the held-out edits checked on the scan (2 of 2), the Wayback check for the URL, and misreads that are plain on the crop (ISDS, Deliberatieve, Multiculturalisme, een). Where the edits fall: round 22 made 11 of its 18 gold-page edits on the contents and endnote pages (3, 247-250) and 2 edits on 16 held-out body pages.
- **Round 24, Qwen3-0.6B (local, text only, mlx-lm, 02-12-2026).** Same llmfix mapper and guards, but the model gets only the OCR text of each 5-line strip, no image. Kill criterion set before the run: at least 5 of the 29 gold errors fixed, at most 2 new, at least half the held-out edits right.
  - 267 strips (gold pages plus 17-32) in 21 minutes on this Mac, 42k output tokens, no quota.
  - Gold: 29 -> 72 char errors (WER 1.11%). 50 edits applied, 141 lines refused by the guards. One right edit ("http: //www" merge); the rest are new errors: markdown `**` around words, periods added at line ends, swapped note numbers (p247 11 <-> 12), capitals, "burgers" -> "bergers", "wijze" -> "wijde".
  - Held-out 17-32: none of its edits is right on the text. Dead: a model that cannot see the page has nothing to correct from, and the guards only limit the size of an edit, not whether it is true.
- **Round 25, local vision models (mlx-vlm, 02-12-2026).** Same kill criterion as round 24. Gold pages plus 17-32: 267 strips, 1144 OCR lines. Line crops at full text width, 6 px pad (llmfix.strip_png).
  - **PaddleOCR-VL-1.6, 4-bit** (mlx-community, 0.72 GB), prompt "OCR:" (its own task word), one call per line crop. Load 37 s, 0.8 s per line, about 15 minutes for 1144 lines.
    - Raw, its reading in place of tesseract's: 2159 char errors against 29. Per gold line (549): both right 404, tesseract wrong and Paddle right 10, tesseract right and Paddle wrong 128, both wrong 7. Where the two disagree, tesseract is right 128 times out of 138.
    - Through the llmfix mapper and guards: gold 29 -> 112, 174 edits applied, 980 lines refused. Held-out 17-32: 1 of 78 edits right (p22 "cen" -> "een").
    - Its errors are invented spellings, not blur: Dutch pulled to German or French ("gemeinschappen", "Parlament", "démocratie", "begrippelijk"), doubled syllables ("democratatie", "sociaaldemocrataten"). The 10 lines it fixes overlap with what llmfix already fixes (ISDS, cen, Delberatieve, Multtculturalisme, the dpi4-2i.pdt URL).
    - Dead at 4-bit with these crops. Open: whether 8-bit quantisation, larger crops or a whole-page read change the picture (tested next).
  - **Qwen3-VL-2B-Instruct, 4-bit** (mlx-community, 1.8 GB), the llmfix prompt per 5-line strip (image plus OCR lines, return only changed lines). 267 strips in 26 minutes (about 5.8 s per strip).
    - It returns nearly every line, changed or not, so the mapper's guards do the filtering: 21 edits applied, 1171 lines refused.
    - Gold: 29 -> 18 char errors (WER 21). Per gold line: 9 fixed (1., Deliberatieve, een, Multiculturalisme, pp., 20th, Zeitgeist’., the mpifg URL, if...), 5 broken: line-end word guesses "onvermijdel-", "toegank-", "kapitalist-", "worden" -> "woorden", note number 7 -> 1.
    - Held-out 17-32, checked on the crop: 2 of 5 right (p29 "Erdogan" -> "Erdoğan", the breve is printed; p31 "eerst’,"). Wrong: "aanslepende" -> "aanslappende", "Turkije" -> "Türkiye", "deinzen" -> "deinen".
    - Fails the criterion (5 new errors, held-out under half), but much closer than Paddle or text-only Qwen. Its wrong edits look like a language model completing words, its right ones like reading.
  - **PaddleOCR-VL-1.6, 8-bit**, converted from the official PaddlePaddle/PaddleOCR-VL-1.6 with `mlx_vlm.convert -q --q-bits 8` (1.0 GB; mlx-community has no 8-bit 1.6). Same crops and prompt as the 4-bit run.
    - Per gold line: tesseract wrong and Paddle right 10, tesseract right and Paddle wrong 123 (4-bit: 128). Through the mapper: gold 29 -> 78 (4-bit: 112), 135 edits. Held-out: 65 edits, the same kind of invented spellings ("gemeinschappen", "financièle", "Brexiters"); "cen" -> "een" is again the one clear right edit.
    - 2x upscaled crops (LANCZOS) on the 232 lines where it differs from tesseract: right-where-tesseract-wrong 11, wrong-where-tesseract-right 115.
    - Whole page, p18 (348 words): the German and French spellings disappear, but it still invents words where tesseract is right ("onderkbaar", "Brexiters", "terug�ijgen", "democraticenkel").
    - Dead: quantisation, crop size and page context each move the count by a few lines, none changes the ratio of about 10 right to 115 wrong. As a second reader next to tesseract it adds noise, not votes.
  - **Conclusion of round 25:** no local vision model on this 8 GB M1 beats the guards plus Sonnet. Qwen3-VL-2B is the only one that reads things tesseract cannot (the breve in "Erdoğan"), but it also completes words from its own language model, and nothing in the pipeline can tell the two apart without a stronger reader.
- **Round 26, llmfix on the Claude Agent SDK (02-12-2026).** `call()` now runs through `claude-agent-sdk` (0.2.189, on the claude.ai login, no API key) with a JSON schema for the answer (`strips_checked`, `lines`), `setting_sources=[]` so no ~/.claude settings or hooks enter the call. A malformed answer, a strip not reported as checked or an unknown strip id raises. Note: the SDK passes the schema to the bundled CLI as `--json-schema`, so `claude -p` could do the same; the gain is typed results and errors, not a feature the CLI lacks. Cache VERSION 3, so fresh calls.
  - Rummens, round 23 gold pages (3, 126, 248-250) plus held-out 17-32: 184 strips, 7 calls, about 70 s, every answer parsed.
  - First run: gold 29 -> 7 (round 22: 5). The difference: on p249 Claude put the raised note number before three endnote lines ("38 Cas Mudde ..."), the insert guard refused those whole lines, and their quote and URL fixes were lost. A bare number before the first word is now skipped without refusing the line (apply only, the cached answers replayed): gold 29 -> 5.
  - Left: the contents page number "7" on p3, "(… )" on p126 (a merge of 3 edits, over the limit), "PDF /beginselverklaringo" on p249 (round 22 fixed the space, this run did not report the line).
  - Held-out 17-32: 3 edits, 3 right on the scan crop: p22 "cen" -> "een", p28 "Homme" -> "l'Homme" (new, the italic "l'" is printed), p31 "eerst" -> "eerst’,".
  - Full book (03-12-2026, `bookscan build` with `[ocr] llmfix = true`): 1863 strips on 252 pages; the run hit the 5-hour subscription limit after 1460 strips and the rerun replayed them from the cache and made the last 14 calls. 71 edits applied, 69 lines refused. Gold (all 16 pages, `gold.py score`): WER 27 -> 8 against the build without llmfix (body 9 -> 5, notes 16 -> 2, toc 2 -> 1). Left: the same 5 as above (p3, p126, p249), plus "ISDs" 3 times on p102 (the OCR had "IsSDs", "15Ds", "18D$"; llmfix fixed the rest of the word, not the small-caps S). p102 was not in the round 26 test run, so its 3 do not show there.
  - Old vs new text layer: 67 changed word spans, all 67 contain a word from llmfix.tsv, none from elsewhere. Outline (78), links (223), page labels and metadata unchanged. Scan crops of the 6 edits that change content (p80 "burgerjury’s.", p241 "tijdschrif-", p245 "stiel", p248 "20th", p251 "272" -> "273", p252 ISBN "978 94"): all 6 right.
- **Round 27, rules and other inputs against the errors left after ocrfix (03-12-2026).** No Claude calls. Gold counts are word errors on the 16 gold pages without llmfix (baseline 27); the gold is LLM-read (round 23).
  - Rules mined from llmfix's 71 edits: book-wide spelling consistency 44 fires / 15 right, spell check plus a confusion map 76 / 1, small caps from box height (ratios 0.76 to 2.19, no split), comma vs period from the ink (synthetic bench WER 4.63 -> 5.20, blur breaks the comma tail; 105 flips on Catalano). All dead. Narrow survivors, not built: an acronym in capitals when the all-caps form recurs in the book (3/3), and a space dropped next to `/` when the ink gap is under 0.35 x-height (3 right, 0 wrong on Rummens; 0 fires on Catalano, Roberts and the bench).
  - Synthetic gold bench (born-digital pages rendered, degraded, with the PDF's own word boxes as gold): ocrfix 0.90 -> 0.47% WER at light and 5.03 -> 4.63% at heavy degradation. Grayscale OCR there looked decisive (4.63 -> 0.60%), but the bench binarises with a global threshold, far worse than assemble's.
  - Grayscale on the real scans (gray TIFFs with the 1-bit geometry, paper flattened, masked to 3 px around the 1-bit ink): raw tesseract 131 -> 100, but after ocrfix 27 -> 42 (notes 16 -> 31); tesseract on gray with ocrfix on 1-bit: 36. Dead: ocrfix is tuned on this book's 1-bit output, and the raw gain does not survive it.
  - Error classes a small trained classifier could take (spaces around `/` `:` `(`, mixed-case acronyms): candidates in the final hOCR, Rummens 3 + 1, Catalano 0, Roberts 0. Not built: nothing to learn from or to fix outside one book.
  - Kept: the llmfix punctuation guard counts `.,;:` in total instead of per mark (`llmfix.APPLY` 2, in bookscan's ocr_key, not in the call cache): a swap is a reading, only a drop is refused. Rummens rebuilt from the cache (0 calls): 71 -> 84 edits, gold unchanged at 8; the 12 new swaps (`,` -> `.` before a capital 9 times, `volk;` -> `volk’,` twice, p251 `211,` -> `211.`) all right on the scan crop.

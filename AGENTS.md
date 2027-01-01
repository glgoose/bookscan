# bookscan: agent conventions

Spread scans (JPEG) to a clean, OCR'd, outlined single-page PDF, driven by a per-book `recipe.toml`. The general steps (`scansplit`, `ocrfix`, `pdfclean`, `pdfdespeckle`, `pdftoc-add`, labels) live in `~/projects/pdf-tools`; this repo is the pipeline that chains them for scans of books.

- The book folders are not in this repo: they live in `~/Documents/bookscan/books/<name>/` (`raw/`, `recipe.toml`, `toc.tsv`, `build/`). `bookscan build <book-dir>` takes any folder, and recipe paths are relative to the recipe file. `recipe.toml` and `toc.tsv` are hand work: back them up like the scans.
- Shared code comes from `~/projects/pdf-tools/lib` through `bookscan/_rules.py` (env `PDF_TOOLS_LIB` overrides the path). Change shared rules there, not here.
- Commit per module, specific files only. No remote creation without asking.
- Images: never decode a lossy source and encode it again. A JPEG source is cut losslessly (`[cover]` uses jpegtran, so the crop snaps to the 16 px block grid) or embedded as is; set `quality` only when a re-encode is wanted. Why: the Jungclas covers went from 136 KB lossless to 795 KB at q88 and lost a generation. `bookscan/images.py` audits every build (and `bookscan check`) and warns on a JPEG above 0.5 bits per pixel, one that a lossless repack shrinks by 5% or more, a 1-bit image that is not JBIG2/CCITT, a colour image outside the cover pages, and more than 410 ppi.
- Despeckle runs after OCR, in `despeckle.py` (`assemble.py` only drops dots under 4 px). The rule is `speck_mask(ink, 80*K², 12*K, h=0)`: no horizontal merging, so margin dots beside a text line go too (h=150 merged them with the line). A removed cluster is kept when it overlaps an OCR word with confidence >= 60 and an alphanumeric character: that keeps footnote numbers (Rummens p247 to p251) while a stray dot has no word. Junk words from dust (conf 0 to 30, huge boxes) must not protect. Scan-edge shadow lines (thin or long tall ink in the outer 200 px band, `edge_streaks` in `assemble.py`) are removed in `assemble` (before the ink extent is measured for centring) and again here, whatever the OCR says. Centring uses the text block (no header/folio line, no long rules), not the full ink extent; `[pdf.align] "*" = "centre"` in a recipe centres every page's text block on its own (typed brochures like Jungclas; default is one shared shift for pages as wide as the body). A rebuilt-with-`--reframe` book gets this new measurement; Rummens has not been reframed since. Output goes to `build/tifclean/` and is spliced into `ocr.pdf`; `build/tif/` stays unfiltered.
- `[[patch]]` in the recipe replaces one split page by a page from another scan (scaled to the original frame); `--reframe` is needed after changing `drop`.
- Low-resolution sources (about 80 to 150 ppi, or a grey scan whose letters come out jagged or heavy): `[pdf] render = "smooth"` with `dpi`, in `smooth.py`. Choose the dpi with `bookscan dpi <book-dir>`, which writes `dpi.png` with the same lines at each dpi and measures how far each is from a 1200 dpi render, so how smooth the edges are, not whether detail is real. Its advice is relative (half the 300 dpi difference left, seen at 200%) and came out at 600 on both sources measured so far, so the picture decides, not the number. Above 600 the file grows and the eye sees nothing.
- `[pdf] glyphs = true` (`glyphs.py`) replaces each letter by the average of its look-alikes and stores a symbol dictionary. It is lossy, a reading copy: keep the scan. It only pays on a long book in one typeface (klassevol); a few pages have too few samples per letter.
- `[scan] frame = "column"` (`frame.py`) is for loose photocopied pages of one book: every page gets the same column frame hung from its folio, and pencil in the margins and the facing page go white. It warns when a folio is not found or letters fall outside the column: look at those pages. Pencil that touches letters stays.
- Note numbers: ocrfix guesses between footnotes and endnotes and counts from 1. State `[ocr] notes = "footnotes"` for an excerpt (its notes start anywhere) and `"none"` when the scan is too small to read them. Why: on klassevol and the NCZ chapters the guess put false numbers on closing quotes, in the text layer ("gevraagd4"). Check `build/hocr/notes.tsv` on every new book.
- A missing printed page right after the first PDF page makes the folio run start wrong: state it with `[pdf] folios = { "1" = 80 }`.
- Despeckle keeps a dash-shaped cluster within a text line next to an OCR word, because tesseract often gives a dash no word. Why: without this rule three dashes in jungclas-geert go.
- Despeckle also keeps list bullets and dotted or broken ruled lines. Why: on klassevol it removed bullets and parts of fill-in lines, and nothing in the log showed it. After a change to despeckle, draw every removed cluster in its surroundings and look, the pixel count says nothing.
- `edge_streaks` (scan-edge shadow lines) keeps a bracket-sized stroke beside a letter. Why: a "]" that ended a line on ncz-HetLeerplanWereldburgerschap p101 was taken for a scan edge. After changing it, render every book with the old and the new rule and look at each difference.
- A printed contents line that the link step cannot place stops the build. State it in the recipe: `[pdf] contents = { "line as reported" = printed page }`, with 0 for a chapter that is not in the scan.
- Build books one after another. Two OCR runs at once made Apple Vision refuse a read (ocrfix retries now).

## Working fast

- While adjusting a rule or a recipe, look at the affected pages, not the whole book: `bookscan build <book-dir> --draft` writes `build/draft.pdf` (no averaged letters, no veraPDF) and leaves `final.pdf` alone. Make the full build once, before handing over. Why: in the klassevol session (2027-01-01) most of the tool time was full rebuilds of 5 to 9 minutes for changes on a few pages.
- For a change in the code, copy about 12 pages of `raw/` with a stripped recipe (no toc, folios, contents, cover) to the scratchpad and build that with the old code (a `git worktree` of HEAD) and the new; compare `tif/`, `tifclean/`, `glyphs/` byte for byte. Copy a built book with `cp -Rp`: new timestamps make it split the scans again.
- Every build ends with `time: N s (step seconds, ...)`. Read it before optimising anything.
- Rendering, despeckling and letter reading are cached per page (`pagecache.py`, `build/*.json`), keyed on the page's inputs, its settings and a hash of the source of the modules involved. Changing one of those modules redoes its step for every page; no version number to bump. A new step that works per page uses `PageCache`, and its `source(...)` names every module the result depends on.
- Before the first delivery, look at what the cleaning removed (see despeckle above), not after the reader finds it.
- Tesseract runs once: the same run gives the words (`build/hocr-raw`) and the letter boxes (`build/chars`).
- `ocrfix` needs Apple Vision's accurate mode. When it fails its self-test, no other device, revision or language helps (tried 2027-01-01, only the fast mode still read). It came back by itself within half an hour, with swap nearly full throughout. The tesseract result is kept, so just build again.

## Removing something by hand

`[[erase]]` in the recipe removes a mark that is not print (pencil between two lines), with a comment saying what it is:

```toml
[[erase]]   # pencil stroke between "heersende" and "waarvan", p. 72
page = 2                    # PDF page, cover not counted
box  = [104, 2239, 64, 18]  # x, y, w, h in px at 300 dpi of the rendered page
```

Only ink wholly inside the box goes, and the build stops when there is none. `cut = true` takes all ink in the box, for a scan edge that runs on outside it (jungclas-geert). Despeckle reports flat strokes between two lines but never removes them: over 995 pages such strokes were real print elsewhere (dashes at a line end, typed underlining).

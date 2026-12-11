# bookscan: agent conventions

Spread scans (JPEG) to a clean, OCR'd, outlined single-page PDF, driven by a per-book `recipe.toml`. The general steps (`scansplit`, `ocrfix`, `pdfclean`, `pdfdespeckle`, `pdftoc-add`, labels) live in `~/projects/pdf-tools`; this repo is the pipeline that chains them for scans of books.

- The book folders are not in this repo: they live in `~/Documents/bookscan/books/<name>/` (`raw/`, `recipe.toml`, `toc.tsv`, `build/`). `bookscan build <book-dir>` takes any folder, and recipe paths are relative to the recipe file. `recipe.toml` and `toc.tsv` are hand work: back them up like the scans.
- Shared code comes from `~/projects/pdf-tools/lib` through `bookscan/_rules.py` (env `PDF_TOOLS_LIB` overrides the path). Change shared rules there, not here.
- Commit per module, specific files only. No remote creation without asking.
- Images: never decode a lossy source and encode it again. A JPEG source is cut losslessly (`[cover]` uses jpegtran, so the crop snaps to the 16 px block grid) or embedded as is; set `quality` only when a re-encode is wanted. Why: the Jungclas covers went from 136 KB lossless to 795 KB at q88 and lost a generation. `bookscan/images.py` audits every build (and `bookscan check`) and warns on a JPEG above 0.5 bits per pixel, one that a lossless repack shrinks by 5% or more, a 1-bit image that is not JBIG2/CCITT, a colour image outside the cover pages, and more than 410 ppi.
- Despeckle in `assemble.py` merges ink within 2x12 px (pdfdespeckle: 2x25), so dots 26+ px from a rule or text line are removed. Page 3 of Jungclas still had five dots at 25.
- `[[patch]]` in the recipe replaces one split page by a page from another scan (scaled to the original frame); `--reframe` is needed after changing `drop`.

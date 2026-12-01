# bookscan: agent conventions

Spread scans (JPEG) to a clean, OCR'd, outlined single-page PDF, driven by a per-book `recipe.toml`. The general steps (`scansplit`, `ocrfix`, `pdfclean`, `pdfdespeckle`, `pdftoc-add`, labels) live in `~/projects/pdf-tools`; this repo is the pipeline that chains them for scans of books.

- The book folders are not in this repo: they live in `~/Documents/bookscan/books/<name>/` (`raw/`, `recipe.toml`, `toc.tsv`, `build/`). `bookscan build <book-dir>` takes any folder, and recipe paths are relative to the recipe file. `recipe.toml` and `toc.tsv` are hand work: back them up like the scans.
- Shared code comes from `~/projects/pdf-tools/lib` through `bookscan/_rules.py` (env `PDF_TOOLS_LIB` overrides the path). Change shared rules there, not here.
- Commit per module, specific files only. No remote creation without asking.

"""Chapter headings from type size, for a book without a hand-written toc.tsv: build/toc.auto.tsv, in the toc.tsv
format pdftoc-add reads (copy it to the book folder as toc.tsv to correct it or add levels).

A heading is the block of large lines that opens a page: walking down from the top, past a running head in the top
tenth, the lines whose height (tesseract's x_size) is at least LABEL times the book's median, ending at the first body
line. The block counts when one of its lines is at least BIG times the median and it has a word of 3 letters. A
first line below SMALLER times the block's largest ("INLEIDING", "PART ONE") or a bare chapter number is the label and leads the title ("Inleiding: Democratie in
crisis", "1. The Origin of Negation").

Measured on Rummens against its toc.tsv (2026-11-30, tests/ocr/LOG.md): every depth-1 entry is found; sections set
in body size (depth 2 and 3) cannot be found by size and stay for a hand-written toc.tsv. All headings are depth 1.
A front-matter page (before the first decimal page label, or the first FRONT pages) with display type (BIG_TITLE times the median) is the title page: one page-top entry."""
import re, sys
from pathlib import Path

from lxml import etree

NS = "{http://www.w3.org/1999/xhtml}"
import bookscan._rules  # noqa: F401  (puts ~/projects/pdf-tools/lib on sys.path)
from tocdraft import LABEL, BIG, BIG_TITLE, TOP, SMALLER, FRONT, SMALL, cased, block, title, size_rows  # noqa: E402,F401


def lines(path):
    """(page height, [(top y, x_size, text)]) in top-down order."""
    d = etree.parse(str(path))
    H = int(re.search(r"bbox \d+ \d+ \d+ (\d+)", next(e for e in d.iter() if e.get("class") == "ocr_page").get("title"))[1])
    out = []
    for ln in d.iter(f"{NS}span"):
        t = ln.get("title") or ""
        if not (ln.get("class") or "").startswith("ocr_") or not (m := re.search(r"x_size ([\d.]+)", t)): continue
        text = " ".join((w.text or "").strip() for w in ln if w.get("class") == "ocrx_word").strip()
        if text: out.append((int(re.search(r"bbox \d+ (\d+)", t)[1]), float(m[1]), text))
    return H, sorted(out)


def auto_toc(hocr_dir, labels, out_tsv):
    """Write out_tsv from the hOCR; returns the number of entries."""
    pages = [lines(p) for p in sorted(Path(hocr_dir).glob("*_ocr_hocr.hocr"))]
    rows = size_rows(pages, labels)
    with open(out_tsv, "w") as f:
        f.write("# made by bookscan from type size; copy to the book folder as toc.tsv to correct it\n")
        for p, s, t in rows: f.write(f"{p}\t{s}\t{t}\n")
    print(f"toc: none in the recipe, {len(rows)} headings found by type size -> {out_tsv}", file=sys.stderr)
    return len(rows)


if __name__ == "__main__":   # python -m bookscan.headings <book dir>: print the entries
    import tempfile
    import tomllib
    from .labels import page_labels
    book = Path(sys.argv[1]); r = tomllib.loads((book / "recipe.toml").read_text())
    n = len(list((book / "build/hocr").glob("*_ocr_hocr.hocr")))
    with tempfile.NamedTemporaryFile("r", suffix=".tsv") as f:
        auto_toc(book / "build/hocr", page_labels(r.get("pdf", {}), book / "build/hocr", n), f.name)
        print(open(f.name).read())

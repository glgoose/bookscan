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
import re, statistics, sys
from pathlib import Path

from lxml import etree

NS = "{http://www.w3.org/1999/xhtml}"
LABEL, BIG, BIG_TITLE, TOP, SMALLER, FRONT = 1.2, 1.45, 3.5, 0.1, 0.85, 4
SMALL = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with",
         "de", "het", "een", "en", "van", "in", "op", "der", "die", "das", "und", "le", "la", "les", "et", "du", "des"}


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


def cased(s):
    """All-caps text in title case, short words lower; mixed case stays as printed."""
    if s != s.upper(): return s
    def cap(w): return re.sub(r"(^|-)(\W*)(\w)", lambda m: m[1] + m[2] + m[3].upper(), w)
    return " ".join(w if k and w in SMALL else cap(w) for k, w in enumerate(s.lower().split()))


def block(H, ls, med):
    """The heading block that opens the page: [(x_size ratio, text)], or []."""
    out = []
    for y, x, t in ls:
        r = x / med
        if not out and y < TOP * H and r < BIG: continue   # running head or folio above the block
        if r < LABEL: break
        out.append((r, t))
    if not any(r >= BIG for r, _ in out) or not any(re.search(r"[^\W\d_]{3}", t) for _, t in out): return []
    return out


def title(b):
    """'Label: Title' or 'N. Title' when the first line is smaller or a bare number, else the lines joined."""
    first, rest = b[0], b[1:]
    if rest and (re.fullmatch(r"\d{1,3}|[IVXLC]{1,6}", first[1]) or first[0] < SMALLER * max(r for r, _ in rest)):
        body = " ".join(t for _, t in rest)
        return f"{first[1]}. {cased(body)}" if re.fullmatch(r"\d{1,3}|[IVXLC]{1,6}", first[1]) else f"{cased(first[1]).rstrip(':.')}: {cased(body)}"
    return cased(" ".join(t for _, t in b))


def auto_toc(hocr_dir, labels, out_tsv):
    """Write out_tsv from the hOCR; returns the number of entries."""
    pages = [lines(p) for p in sorted(Path(hocr_dir).glob("*_ocr_hocr.hocr"))]
    med = statistics.median(x for _, ls in pages for _, x, _ in ls)
    # front matter: the pages before the first decimal label; with label_start (all decimal) the first FRONT pages
    one = next((i for i, l in enumerate(labels) if l.isdigit()), len(labels)) or FRONT
    rows, title_page = [], False
    for i, (H, ls) in enumerate(pages):
        b = block(H, ls, med)
        if not b: continue
        if i < one and max(r for r, _ in b) >= BIG_TITLE:
            if not title_page: rows.append((i + 1, "", "Title page"))
            title_page = True
            continue
        search = next(t for _, t in b if re.search(r"[^\W\d_]{3}", t))
        rows.append((i + 1, search.replace("\t", " "), title(b).replace("\t", " ")))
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

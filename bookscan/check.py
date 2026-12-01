"""Acceptance check on a built PDF: pen residue (underlines) per page with pdfquality.page_underlines.
Two runs: the standard 0.5 inch run (a page is flagged at one hit: a real underline can give a single hit) and a short-residue
run at SHORT_MIN_IN (one hit flags a page), reported separately with a contact sheet of the flagged crops."""
import os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from ._rules import *  # noqa: F401,F403  (puts ~/projects/pdf-tools/lib on sys.path)

SHORT_MIN_IN = 0.2
MAX_FALSE_SHORT = 5    # kill criterion: more short-run pages than this on the current good PDF drops the run.
# Measured 2026-11-29 on the test book: 13 pages on the good PDF (12 on the original), so the short run is opt-in (short=True).


def _chunk(args):
    path, first, last, min_in = args
    import pdfquality
    pdfquality.GAP_MIN_IN = min_in
    d = pdfquality._open(path)
    return [(i + 1, pdfquality.page_underlines(d[i])) for i in range(first, last)]


def underlines(path, min_in, step=8):
    import pymupdf
    n = len(pymupdf.open(path))
    hits = {}
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(_chunk, (path, i, min(i + step, n), min_in)) for i in range(0, n, step)]
        for done, f in enumerate(as_completed(futs), 1):
            hits.update(dict(f.result()))
            print(f"underlines {min_in}in: {done}/{len(futs)}", file=sys.stderr, flush=True)
    return hits


def contact_sheet(path, pages, out, dpi=110, cols=4):
    import pymupdf
    from PIL import Image
    d = pymupdf.open(path)
    tiles = []
    for p in pages:
        pix = d[p - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        tiles.append((p, Image.frombytes("L", (pix.width, pix.height), pix.samples)))
    if not tiles:
        return None
    w, h = tiles[0][1].size
    rows = -(-len(tiles) // cols)
    sheet = Image.new("L", (cols * w, rows * h), 255)
    from PIL import ImageDraw
    for k, (p, im) in enumerate(tiles):
        sheet.paste(im, ((k % cols) * w, (k // cols) * h))
        ImageDraw.Draw(sheet).text(((k % cols) * w + 6, (k // cols) * h + 4), f"p{p}", fill=0)
    sheet.save(out)
    return out


def acceptance(pdf, report_dir, short=False):
    import pdfquality
    os.makedirs(report_dir, exist_ok=True)
    std = underlines(pdf, pdfquality.GAP_MIN_IN)
    flagged = sorted(p for p, h in std.items() if h >= 1)
    print(f"residue (>= {pdfquality.GAP_MIN_IN} in): {len(flagged)} pages {flagged}")
    sus, mis = numbering_breaks(note_numbers(pdf))
    if sus or mis:
        print(f"note numbers out of sequence (page, number): {sus}")
        print(f"note numbers missing (after page, number): {mis}")
    if not short:
        return flagged, None
    sh = underlines(pdf, SHORT_MIN_IN)
    resid = sorted(p for p, h in sh.items() if h >= 1 and p not in flagged)
    if len(resid) > MAX_FALSE_SHORT:
        print(f"short residue (>= {SHORT_MIN_IN} in): {len(resid)} pages, more than {MAX_FALSE_SHORT}: too noisy here, run dropped")
        return flagged, None
    sheet = contact_sheet(pdf, resid, os.path.join(report_dir, "short-residue.png"))
    print(f"short residue (>= {SHORT_MIN_IN} in): {len(resid)} pages {resid}" + (f", contact sheet {sheet}" if sheet else ""))
    return flagged, resid


def note_numbers(pdf):
    """Footnote and endnote marks: pure-digit words near the left edge that are small (height under 0.75 of the
    page's median word height) or hang left of the text edge (the most common word start), as a mark inserted by
    ocrfix is rendered at its line's height. Returns the list of (page, number, x, y) in reading order."""
    import pymupdf, statistics
    out = []
    for pno, page in enumerate(pymupdf.open(pdf), 1):
        words = [w for w in page.get_text("words") if w[4].strip()]
        if not words:
            continue
        med = statistics.median(w[3] - w[1] for w in words)
        edge = statistics.mode(round(w[0]) for w in words)
        for w in sorted(words, key=lambda w: (round(w[1]), w[0])):
            if (w[4].isdigit() and 0 < len(w[4]) <= 3 and w[0] < 0.2 * page.rect.width
                    and ((w[3] - w[1]) < 0.75 * med or w[2] < edge - 2)):
                out.append((pno, int(w[4]), round(w[0]), round(w[1])))
    return out


def numbering_breaks(marks, min_run=15):
    """Suspect note numbers: within each run (a run restarts at 1), the marks that are not part of the longest
    increasing sequence, plus numbers missing between neighbours of that sequence. Returns (suspects, missing) with
    suspects as (page, number) and missing as (page after which, number). Runs shorter than min_run are ignored, so
    running heads and page numbers do not trigger it."""
    runs, cur = [], []
    for m in marks:
        if m[1] == 1 and cur:
            runs.append(cur); cur = []
        cur.append(m)
    runs.append(cur)
    suspects, missing = [], []
    for run in runs:
        if len(run) < min_run:
            continue
        n = len(run); best = [1] * n; prev = [-1] * n
        for i in range(n):
            for j in range(i):
                if run[j][1] < run[i][1] and best[j] + 1 > best[i]:
                    best[i], prev[i] = best[j] + 1, j
        k = max(range(n), key=best.__getitem__); keep = set()
        while k >= 0:
            keep.add(k); k = prev[k]
        ok = [run[i] for i in sorted(keep)]
        suspects += [(m[0], m[1]) for i, m in enumerate(run) if i not in keep]
        for a, b in zip(ok, ok[1:]):
            missing += [(a[0], v) for v in range(a[1] + 1, b[1])]
    return suspects, missing

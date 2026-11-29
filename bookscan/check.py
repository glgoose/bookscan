"""Acceptance check on a built PDF: pen residue (underlines) per page with pdfquality.page_underlines.
Two runs: the standard 0.5 inch run (a page is flagged at one hit: on the original Rummens PDF p3 has a single hit) and a short-residue
run at SHORT_MIN_IN (one hit flags a page), reported separately with a contact sheet of the flagged crops."""
import os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from ._rules import *  # noqa: F401,F403  (puts ~/dotfiles/lib/python on sys.path)

SHORT_MIN_IN = 0.2
MAX_FALSE_SHORT = 5    # kill criterion: more short-run pages than this on the current good PDF drops the run.
# Measured 2026-11-29 on Rummens: 13 pages on the good PDF (12 on the original), so the short run is opt-in (short=True).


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

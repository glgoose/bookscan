"""Despeckle after OCR. assemble.py writes the page TIFFs with only the tiny-dot cleanup; tesseract reads them with
the specks still there; this step then removes isolated ink clusters (dust, binding debris) from a copy of each TIFF,
except a cluster that touches an OCR word with a letter or digit in it that tesseract reads with confidence. That protects what the size and distance rule
cannot tell from dust: footnote numbers (Rummens p247 to p251: 34 small clusters, all inside an OCR word).
Rule: ink clusters merged within 2*12 px (every direction, scaled by dpi/300) holding fewer than 80 px (scaled).
Kept as print: a dash within a text line, a list bullet, a dotted or broken ruled line.
Measured on Jungclas (300 dpi): every dot removed was 24 px or more from other ink, glyph parts (i-dots, umlauts,
full stops) sit within 15 px of their letter."""
import re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2, numpy as np
from PIL import Image

from .assemble import edge_streaks
from ._rules import speck_mask
from .pagecache import PageCache, source

# tesseract writes title='...', a page that ocrfix rewrote has title="..."
WORD = re.compile(r"""class=.ocrx_word.[^>]*?title=["'][^>]*?bbox (\d+) (\d+) (\d+) (\d+);?\s*(?:x_wconf (\d+))?[^>]*>(.*?)</span>""", re.S)
MIN_CONF = 60   # tesseract's confidence: footnote numbers score 90 to 95, words it invents from dust on an advert 0 to 30
TAG = re.compile(r"<[^>]+>")


def word_boxes(hocr_file):
    """Boxes (x0, y0, x1, y1) of the OCR words that hold a letter or digit and that tesseract reads with confidence."""
    boxes = []
    for x0, y0, x1, y1, conf, text in WORD.findall(Path(hocr_file).read_text(errors="replace")):
        if int(conf or 0) >= MIN_CONF and any(c.isalnum() for c in TAG.sub("", text)):
            boxes.append((int(x0), int(y0), int(x1), int(y1)))
    return boxes


def printed_row(ink, K):
    """Ink that is part of a dotted or broken ruled line: pieces at most 6 px tall that line up over 150 px or more
    (fill-in lines, table rules). Measured on all the ink, since part of such a line is large enough to stay anyway.
    Pencil and dust do not stay within 7 px over that length. Sizes at 300 dpi."""
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    low = st[:, 3] <= 6 * K; low[0] = False
    flat = low[lab].astype(np.uint8)
    close = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((1, int(60 * K) | 1), np.uint8))
    _, rows, rs, _ = cv2.connectedComponentsWithStats(close, connectivity=8)
    ok = (rs[:, 2] >= 150 * K) & (rs[:, 3] <= 7 * K); ok[0] = False
    return ok[rows] & (flat > 0)


def strokes(ink, K):
    """Flat strokes between two lines of text, with almost no ink beside them at their own height: often pencil.
    Reported, never removed: in other books the same shape is print (a typed underline, a worksheet). Over 995 pages
    of nine books this names a handful. Boxes (x, y, w, h) at 300 dpi, as [[erase]] takes them."""
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out, m, r, far = [], int(3 * K), int(200 * K), int(45 * K)
    for i in np.nonzero((st[:, 2] >= 26 * K) & (st[:, 2] <= 80 * K) & (st[:, 2] >= 5 * st[:, 3]))[0]:
        x, y, w, h = (int(v) for v in st[i, :4]); y0, y1, x0 = max(y - m, 0), y + h + m, max(x - r, 0)
        beside = (ink[y0:y1, x0:x + w + r] * (lab[y0:y1, x0:x + w + r] != i)).any(0).mean()
        above, below = ink[max(0, y - far):y0, x:x + w], ink[y1:y1 + far, x:x + w]
        if i and beside < .1 and above.any(0).mean() > .3 and below.any(0).mean() > .3:
            out.append([round(v / K) for v in (x, y, w, h)])
    return out


def erase(ink, boxes, K):
    """Recipe [[erase]]: the ink pieces that lie wholly inside a box (x, y, w, h at 300 dpi), so a box may touch a letter.
    With cut = true (5th value) all ink in the box goes, for a scan edge that runs on outside it."""
    gone = np.zeros(ink.shape, bool)
    for x, y, w, h, *cut in boxes:
        x0, y0, x1, y1 = (int(round(v * K)) for v in (x, y, x + w, y + h))
        if cut and cut[0]:
            if not ink[y0:y1, x0:x1].any(): raise SystemExit(f"Error: [[erase]] box {[x, y, w, h]}: no ink in it")
            gone[y0:y1, x0:x1] = ink[y0:y1, x0:x1] > 0; continue
        _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        hit = [i for i in np.unique(lab[y0:y1, x0:x1]) if i and st[i, 0] >= x0 and st[i, 1] >= y0
               and st[i, 0] + st[i, 2] <= x1 and st[i, 1] + st[i, 3] <= y1]
        if not hit:
            raise SystemExit(f"Error: [[erase]] box {[x, y, w, h]}: no separate piece of ink lies wholly inside it")
        gone |= np.isin(lab, hit)
    return gone


def clean_one(job):
    tif, hocr_file, out, *wipe = job
    im = Image.open(tif)
    dpi = im.info.get("dpi", (300, 300))[0]
    K = dpi / 300
    ink = (np.array(im.convert("L")) < 128).astype(np.uint8)
    mask, _ = speck_mask(ink, int(80 * K * K), max(1, int(round(12 * K))), 0)
    rem = ((mask > 0) | edge_streaks(ink > 0, K)) & (ink > 0)   # scan-edge lines go whatever the OCR says (a shift can leave one assemble missed)
    kept = 0
    if rem.any():
        rem &= ~(printed_row(ink, K) & ~edge_streaks(ink > 0, K))
        boxes = word_boxes(hocr_file) if hocr_file and Path(hocr_file).exists() else []
        k, lab, st, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), connectivity=8)
        columns, loose = [], []   # middle x of the bullets kept, and bullet shapes with no word beside them
        for i in range(1, k):
            x, y, w, h = st[i, :4]
            dash = w >= 2.5 * h and 12 * K <= w <= 70 * K   # a dash between words: tesseract often leaves it out of its words
            near = 40 * K
            # a bullet: round and solid, its middle in the x-height of a word that starts just right of it
            bullet = 6 * K <= min(w, h) and max(w, h) <= 16 * K and max(w, h) <= 1.35 * min(w, h) and st[i, 4] >= .65 * w * h
            if bullet and any(0 < x0 - (x + w) < 60 * K and y0 + .2 * (y1 - y0) < y + h / 2 < y1 - .1 * (y1 - y0) for x0, y0, x1, y1 in boxes):
                rem[lab == i] = False; kept += 1; columns.append(x + w / 2); continue
            if dash and any(x < x1 + near and x + w > x0 - near and y0 + .2 * (y1 - y0) < y + h / 2 < y1 - .1 * (y1 - y0)
                            for x0, y0, x1, y1 in boxes):
                rem[lab == i] = False; kept += 1; continue
            if any(x < x1 and x + w > x0 and y < y1 and y + h > y0 for x0, y0, x1, y1 in boxes):
                rem[lab == i] = False; kept += 1; continue
            if bullet:
                loose.append((i, x + w / 2))
        for i, cx in loose:   # a bullet before "..." has no word, but it stands under the others of its list
            if any(abs(cx - c) <= 4 * K for c in columns):
                rem[lab == i] = False; kept += 1
    if wipe and wipe[0]: rem |= erase(ink, wipe[0], K)
    n = int(rem.sum()); ink[rem] = 0
    odd = strokes(ink, K)
    if not n:
        return str(tif), 0, kept, odd
    Image.fromarray((1 - ink).astype(np.uint8) * 255).convert("1").save(out, compression="group4", dpi=(dpi, dpi))
    return str(out), n, kept, odd


def clean_tifs(tifs, hocr_dir, outdir, erased=()):
    """Cleaned copy of every TIFF in `outdir` (an unchanged page keeps its original path). Page N has hOCR file
    NNNNNN_ocr_hocr.hocr, made from tifs[N-1]. `erased`: recipe [[erase]], tables with
    `page` (PDF page, 1-based, without the cover) and `box`. Returns the list of paths in page order."""
    outdir = Path(outdir); outdir.mkdir(exist_ok=True)
    jobs = [(t, Path(hocr_dir) / f"{n:06d}_ocr_hocr.hocr", outdir / Path(t).name,
             [[*e["box"], e.get("cut", False)] for e in erased if e["page"] == n]) for n, t in enumerate(tifs, 1)]
    if bad := [e["page"] for e in erased if not 1 <= e["page"] <= len(tifs)]:
        raise SystemExit(f"Error: [[erase]] page {bad}: the book has {len(tifs)} pages")
    cache = PageCache(f"{outdir}.json", source("bookscan.despeckle", "bookscan.assemble", "scanrules"))
    keys = [cache.key([j[0], *([j[1]] if j[1].exists() else [])], j[3]) for j in jobs]
    res = [(str(j[2]) if c[0] else str(j[0]), *c[1:]) if (c := cache.get(j[2].name, k)) else None for j, k in zip(jobs, keys)]
    todo = [i for i, r in enumerate(res) if r is None]
    if todo:
        with ProcessPoolExecutor() as ex:
            for i, r in zip(todo, ex.map(clean_one, [jobs[i] for i in todo], chunksize=4)):
                res[i] = r; new = r[0] == str(jobs[i][2])
                cache.put(jobs[i][2].name, keys[i], [r[0]] if new else [], [new, *r[1:]])
    cache.save()
    used = {r[0] for r in res}
    for f in outdir.glob("*.tif"):   # a page that needs no cleaning now must not keep an older copy
        if str(f) not in used: f.unlink()
    pages = sum(1 for _, n, *_ in res if n)
    print(f"despeckle: {sum(r[1] for r in res)} px removed on {pages} pages, "
          f"{sum(r[2] for r in res)} clusters kept because an OCR word covers them; "
          f"{len(todo)} pages read, {len(res) - len(todo)} unchanged", file=sys.stderr)
    for n, r in enumerate(res, 1):
        for box in r[3]: print(f"stroke between two lines, pencil? page = {n}, box = {box}; remove it with [[erase]]", file=sys.stderr)
    return [r[0] for r in res]

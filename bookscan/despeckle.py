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


def clean_one(job):
    tif, hocr_file, out = job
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
    n = int(rem.sum())
    if not n:
        return str(tif), 0, kept
    ink[rem] = 0
    Image.fromarray((1 - ink).astype(np.uint8) * 255).convert("1").save(out, compression="group4", dpi=(dpi, dpi))
    return str(out), n, kept


def clean_tifs(tifs, hocr_dir, outdir):
    """Cleaned copy of every TIFF in `outdir` (an unchanged page keeps its original path). Page N has hOCR file
    NNNNNN_ocr_hocr.hocr, made from tifs[N-1]. Returns the list of paths in page order."""
    outdir = Path(outdir); outdir.mkdir(exist_ok=True)
    for f in outdir.glob("*.tif"): f.unlink()   # a page that needs no cleaning now must not keep an older copy
    jobs = [(t, Path(hocr_dir) / f"{n:06d}_ocr_hocr.hocr", outdir / Path(t).name) for n, t in enumerate(tifs, 1)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(clean_one, jobs, chunksize=8))
    pages = sum(1 for _, n, _ in res if n)
    print(f"despeckle: {sum(n for _, n, _ in res)} px removed on {pages} pages, "
          f"{sum(k for _, _, k in res)} clusters kept because an OCR word covers them", file=sys.stderr)
    return [p for p, _, _ in res]

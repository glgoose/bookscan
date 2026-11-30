"""Scans -> clean single-page greyscale PNGs, white paper, black ink. Input: one spread per file (photographed
book, split at the gutter) or one page per file (layout "pages", e.g. a scanned PDF rendered at 300 dpi)."""
import sys, os, glob, json
import cv2, numpy as np
from ._rules import pen_mask, grey_strokes
from concurrent.futures import ProcessPoolExecutor, as_completed

BLACK, WHITE = 70, 190   # levels on the flattened image: below BLACK ink, above WHITE paper (kills highlighter grey)

def load(path, rot):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    k = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    if k is not None:
        im = cv2.rotate(im, k)
    return im

def flatten_base(im):
    mx, mn = im.max(axis=2), im.min(axis=2)
    g = mx.copy()  # max channel: coloured highlighter -> white, ink stays dark
    sat = (mx.astype(np.float32) - mn) / (mx.astype(np.float32) + 1)
    g[(sat > 0.4) & (mx > 150)] = 255  # saturated pen/stamp colours (underlines, library stamp) -> paper
    small = cv2.resize(g, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    bg = cv2.GaussianBlur(bg, (0, 0), 5)
    bg = cv2.resize(bg, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    n = np.clip(g.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255)
    return n.astype(np.uint8)   # flat paper = 255; thresholding happens later

def flatten(im):
    """flatten_base, then remove pen and coloured-pencil strokes (and the grey core they leave)."""
    base = flatten_base(im)
    pen, c, mx = pen_mask(im, base)
    out = base.copy(); out[pen] = 255
    # leftover pencil core: small components lying almost entirely inside the removed stroke, slightly coloured, not dark
    near = cv2.dilate(pen.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ink = (out < 170).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    m = ink > 0; area = np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    inside = np.bincount(lab[near & m], minlength=n)
    cmean = np.bincount(lab[m], weights=c[m], minlength=n) / area
    dark = np.bincount(lab[m & (mx < 100)], minlength=n)
    kill = (inside >= 0.8 * area) & (area < 300) & (cmean > 6.5) & (dark <= 0.1 * area); kill[0] = False
    out[kill[lab]] = 255
    return grey_strokes(out, im)

def ink_boxes(g):
    """small connected components of dark pixels (letters), excludes scan borders and gutter shadow."""
    b = (g < 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros(n, bool)
    w, h, a = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    keep = (h < 120) & (w < 400) & (a >= 6)
    keep[0] = False
    return keep[lab], st[keep]

def split_x(mask):
    cols = mask.sum(axis=0).astype(np.float32)
    w = len(cols)
    lo, hi = int(w * 0.35), int(w * 0.65)
    empty = cols[lo:hi] < 2
    best, bs, i = (0, lo), None, 0
    while i < len(empty):
        if empty[i]:
            j = i
            while j < len(empty) and empty[j]:
                j += 1
            if j - i > best[0]:
                best = (j - i, lo + (i + j) // 2)
            i = j
        else:
            i += 1
    return best[1] if best[0] > 20 else w // 2

def skew(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 500:
        return 0.0
    small = cv2.resize(mask.astype(np.uint8) * 255, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    best, ba = -1, 0.0
    h, w = small.shape
    for a in np.arange(-4.0, 4.01, 0.1):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_LINEAR)
        s = r.sum(axis=1).astype(np.float64).var()
        if s > best:
            best, ba = s, a
    return ba

def text_bbox(m):
    """bbox of the largest text block (closing merges lines; stray corner specks and scan borders drop out)."""
    if m.sum() < 200:
        return None
    sm = cv2.resize(m.astype(np.uint8) * 255, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sm = (sm > 40).astype(np.uint8)
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (40, 36)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, :4]
    sub = m[y*4:(y+h)*4+4, x*4:(x+w)*4+4]
    ys, xs = np.nonzero(sub)
    if len(ys) < 200:
        return None
    return [int(x*4+xs.min()), int(y*4+ys.min()), int(x*4+xs.max()), int(y*4+ys.max())]

def process_spread(args):
    path, rot, idx, outdir, pages, first = args
    im = load(path, rot)
    g = flatten(im)
    lev = np.clip((g.astype(np.float32) - BLACK) / (WHITE - BLACK) * 255, 0, 255).astype(np.uint8)
    mask, _ = ink_boxes(lev)
    if pages:   # one page per file: side by parity, recto (side 1) first unless the recipe says otherwise
        sx = g.shape[1]; parts = [((idx + first) % 2, (0, sx))]
    else:
        sx = split_x(mask); parts = enumerate(((0, sx), (sx, g.shape[1])))
    res = []
    for side, (x0, x1) in parts:
        pg = g[:, x0:x1].copy()
        m = mask[:, x0:x1]
        ang = skew(m)
        if abs(ang) > 0.05:
            M = cv2.getRotationMatrix2D((pg.shape[1] / 2, pg.shape[0] / 2), ang, 1)
            pg = cv2.warpAffine(pg, M, (pg.shape[1], pg.shape[0]), flags=cv2.INTER_CUBIC, borderValue=255)
            m = cv2.warpAffine(m.astype(np.uint8), M, (pg.shape[1], pg.shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
        bbox = text_bbox(m)
        name = f"{outdir}/p{idx:03d}{'ab'[side]}.png"
        cv2.imwrite(name, pg)
        res.append({"file": name, "bbox": bbox, "skew": float(ang), "spread": idx, "side": side, "split": int(sx)})
    return res

def raw_files(rawdir):
    return sorted(f for f in glob.glob(rawdir + "/r-*") if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))

def split(rawdir, outdir, rot=270, only=None, pages=False, first_side=1):
    """Raw scans -> per-page PNGs plus pages.json (bbox, skew, split column)."""
    os.makedirs(outdir, exist_ok=True)
    files = raw_files(rawdir)
    jobs = [(f, rot, i, outdir, pages, first_side) for i, f in enumerate(files)]
    if only:
        jobs = [j for j in jobs if j[2] in only]
    out, done = [], 0
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(process_spread, j) for j in jobs]
        for f in as_completed(futs):
            out.extend(f.result()); done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}", file=sys.stderr, flush=True)
    pj = outdir + "/pages.json"
    if only and os.path.exists(pj):   # partial re-split: keep the other spreads
        out += [r for r in json.load(open(pj)) if r["spread"] not in only]
    out.sort(key=lambda r: (r["spread"], r["side"]))
    json.dump(out, open(pj, "w"))
    return out

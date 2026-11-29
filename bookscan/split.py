"""Spread scans (extracted JPEGs) -> clean single-page 1-bit/grey TIFFs, white paper, black ink."""
import sys, os, glob, json
import cv2, numpy as np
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

def pen_mask(im, base):
    """Thin coloured strokes (pen, coloured pencil underlines) on a scanned page, as a bool mask in image geometry.
    Highlighter is a wide chroma area and stays; printed text has chroma < 7.
    Measured on Rummens 2016: stroke core chroma 8-27+, glyph-edge scanner fringe peaks <= 18, very dark (max channel
    < 100) is printed glyph core."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    c = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (0, 0), 1.0)  # JPEG chroma is subsampled
    mx = im.max(axis=2)
    C0, KD, HI, VP, GR, KD2 = 10, 100, 20, 12, 3, 140
    band = cv2.morphologyEx((c > C0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    zone = cv2.dilate(band, np.ones((11, 11), np.uint8)) > 0              # highlighter
    pen = (c > C0) & ~zone & (mx >= KD)
    n, lab_ = cv2.connectedComponents(pen.astype(np.uint8), connectivity=8)
    peak = np.zeros(n, np.float32); np.maximum.at(peak, lab_[pen], c[pen])
    ok = peak >= HI; ok[0] = False; pen = ok[lab_]                         # hysteresis: drop glyph-edge fringe
    ink0 = ((base < 170) & ~pen).astype(np.uint8)
    up = cv2.dilate(ink0, np.ones((VP, 1), np.uint8), anchor=(0, VP - 1)) > 0
    dn = cv2.dilate(ink0, np.ones((VP, 1), np.uint8), anchor=(0, 0)) > 0
    pen &= ~(up & dn)                                                      # a descender crossing the stroke stays
    seed = ((base < 170) & ~pen).astype(np.uint8)
    cand = pen & (mx < KD2)                                                # glyph ink under the stroke: regrow it
    allow = (cand | (seed > 0)).astype(np.uint8); g = seed
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(GR): g = cv2.dilate(g, k) & allow
    pen &= ~((g > 0) & cand)
    return pen, c, mx

def grey_strokes(out, im):
    """Long thin light strokes the chroma rule misses (graphite or dull pencil underlines, chroma 0-11).
    A stroke = light ink (max channel >= 110, lighter than print cores) in a horizontal run of >= 61 px,
    5-16 px tall, >= 60% real ink (not closing fill), with paper 2-6 px above and below over >= 70% of
    its length (letter tops and bottoms always have ink on one side). Measured on Rummens 2016 p. 3:
    the only hit in 252 pages."""
    mx = im.max(axis=2)
    ink = out < 170
    light = (ink & (mx >= 110)).astype(np.uint8)
    run = cv2.morphologyEx(cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)),
                           cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(run, connectivity=8)
    H = ink.shape[0]; kill = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if not 5 <= h <= 16: continue
        m = lab[y:y+h, x:x+w] == i
        if (light[y:y+h, x:x+w][m] > 0).mean() < 0.6: continue
        cols = np.nonzero(m.any(0))[0]; xs = cols + x
        top = m.argmax(0)[cols] + y; bot = h - 1 - m[::-1].argmax(0)[cols] + y
        def busy(edge, sign):
            hit = np.zeros(len(xs), bool)
            for d in range(2, 7):
                r = np.clip(edge + sign * d, 0, H - 1); hit |= ink[r, xs] & (lab[r, xs] != i)
            return hit.mean()
        kill[i] = busy(top, -1) < 0.3 and busy(bot, 1) < 0.3
    stroke = kill[lab].astype(np.uint8)
    if not stroke.any(): return out
    o = out.copy()
    o[(cv2.dilate(stroke, np.ones((5, 5), np.uint8)) > 0) & ink & (mx >= 100)] = 255
    # leftover dark core dots: small pieces almost entirely inside the stroke zone
    z = cv2.dilate(stroke, np.ones((9, 9), np.uint8)) > 0
    ink2 = (o < 170).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(ink2, connectivity=8)
    area = np.maximum(st2[:, cv2.CC_STAT_AREA], 1)
    inside = np.bincount(lab2[z & (ink2 > 0)], minlength=n2)
    k2 = (inside >= 0.8 * area) & (area < 60); k2[0] = False
    o[k2[lab2]] = 255
    return o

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
    path, rot, idx, outdir = args
    im = load(path, rot)
    g = flatten(im)
    lev = np.clip((g.astype(np.float32) - BLACK) / (WHITE - BLACK) * 255, 0, 255).astype(np.uint8)
    mask, _ = ink_boxes(lev)
    sx = split_x(mask)
    res = []
    for side, (x0, x1) in enumerate(((0, sx), (sx, g.shape[1]))):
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

def split(rawdir, outdir, rot=270, only=None):
    """Spread JPEGs -> per-page PNGs plus pages.json (bbox, skew, split column)."""
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(rawdir + "/r-*.jpg"))
    jobs = [(f, rot, i, outdir) for i, f in enumerate(files)]
    if only:
        jobs = [j for j in jobs if j[2] in only]
    out, done = [], 0
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(process_spread, j) for j in jobs]
        for f in as_completed(futs):
            out.extend(f.result()); done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}", file=sys.stderr, flush=True)
    out.sort(key=lambda r: (r["spread"], r["side"]))
    json.dump(out, open(outdir + "/pages.json", "w"))
    return out

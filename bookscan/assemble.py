#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""pages.json + cleaned page PNGs -> uniform 1-bit G4 TIFFs (300 dpi), in reading order."""
import sys, json, os
import numpy as np, cv2
from PIL import Image
from ._rules import speck_mask
from . import smooth
from .pagecache import PageCache, source
from concurrent.futures import ProcessPoolExecutor

FIT_PX = 60  # ink this far outside the frame (px, summed over the four sides): the page is shrunk to fit
M = 90  # white margin around the text frame, px (300 dpi)

def med(v): return int(np.median(v))

def build_refs(pages):
    """Frame per page (x0,y0). Per axis: own text edge when it is reliable (full width: left edge; top or bottom edge
    matching the expected position), else the scan shift of the sibling page or nearest spread."""
    side_ref = {}
    for side in (0, 1):
        ps = [p for p in pages if p["side"] == side and p["bbox"]]
        ws = [p["bbox"][2]-p["bbox"][0] for p in ps]; hs = [p["bbox"][3]-p["bbox"][1] for p in ps]
        mw, mh = med(ws), med(hs)
        fullx = [p for p in ps if p["bbox"][2]-p["bbox"][0] >= .97*mw]
        fully = [p for p in ps if p["bbox"][3]-p["bbox"][1] >= .97*mh]
        side_ref[side] = dict(mw=mw, mh=mh, x0=med([q["bbox"][0] for q in fullx]), y0=med([q["bbox"][1] for q in fully]))
    def fullx(p): return p["bbox"] and p["bbox"][2]-p["bbox"][0] >= .97*side_ref[p["side"]]["mw"]
    def fully(p): return p["bbox"] and p["bbox"][3]-p["bbox"][1] >= .97*side_ref[p["side"]]["mh"]
    sx, sy = {}, {}   # scan shift per spread, from full pages
    for sp in sorted({p["spread"] for p in pages}):
        ps = [p for p in pages if p["spread"] == sp]
        xs = [p["bbox"][0]-side_ref[p["side"]]["x0"] for p in ps if fullx(p)]
        ys = [p["bbox"][1]-side_ref[p["side"]]["y0"] for p in ps if fully(p)]
        if xs: sx[sp] = med(xs)
        if ys: sy[sp] = med(ys)
    def near(d, sp): return d[min(d, key=lambda k: abs(k - sp))]
    refs = {}
    for p in pages:
        sp, sd = p["spread"], p["side"]; r = side_ref[sd]; b = p["bbox"]
        dx = sx.get(sp, near(sx, sp)); dy = sy.get(sp, near(sy, sp))
        if fullx(p): dx = b[0] - r["x0"]
        if b and not fully(p):
            exp_top, exp_bot = r["y0"] + dy, r["y0"] + dy + r["mh"]
            if abs(b[1] - exp_top) < 70: dy = b[1] - r["y0"]            # top anchored (running head)
            elif abs(b[3] - exp_bot) < 70: dy = b[3] - r["mh"] - r["y0"]  # bottom anchored
        elif fully(p): dy = b[1] - r["y0"]
        refs[(sp, sd)] = [r["x0"] + dx, r["y0"] + dy]
    return refs, side_ref

def edge_streaks(ink, K):
    """Mask of thin tall ink in the outer 200 px band (also dashed pieces) or long thick shadow lines there: the
    edge of a photocopied page. A piece no taller than a bracket stays when it stands beside a letter and no other
    piece lies above or below it: that is a "]" or "|" that ends a printed line, not a piece of a dashed edge."""
    H, W = ink.shape
    k, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    X, Y, w, h = st[:, :4].T
    band = 200 * K
    bad = ((X + w < band) | (X > W - band)) & (h >= 5 * w) & (((w <= 14 * K) & (h >= 40 * K)) | ((w <= 40 * K) & (h >= 0.25 * H)))
    bad[0] = False
    letter = ~bad & (h >= 15 * K) & (h < 90 * K) & (w >= 8 * K) & (w < 300 * K); letter[0] = False
    drop = bad.copy()
    for i in np.nonzero(bad & (h < 70 * K))[0]:
        gap = np.maximum(X - (X[i] + w[i]), X[i] - (X + w))   # px between the two, sideways
        beside = letter & (gap < 120 * K) & (Y < Y[i] + h[i]) & (Y + h > Y[i])
        line = bad & (abs(X + w / 2 - X[i] - w[i] / 2) < 12 * K) & (Y < Y[i] + h[i] + 400 * K) & (Y + h > Y[i] - 400 * K)
        drop[i] = not beside.any() or line.sum() > 1
    return drop[lab]


def threshold(canvas, K, bw_median):
    dk=int(round(31*K))|1; sg=8*K
    bg = cv2.GaussianBlur(cv2.dilate(canvas, np.ones((dk, dk), np.uint8)).astype(np.float32), (0, 0), sg)
    # ink = clearly darker than the local paper level (handles faint print and highlighter grey)
    bw = ~(((canvas < 0.64 * bg) & (canvas < 200)) | (canvas < 110))
    if bw_median: bw = cv2.medianBlur(bw.astype(np.uint8)*255,3)>127
    return bw


def render(args):
    p, ref, cw, ch, out, K, bw_median, greydir = args
    g = cv2.imread(p["file"], 0)
    x0, y0, x1, y1 = ref
    canvas = np.full((ch, cw), 255, np.uint8)
    # source window = ref frame +- margin, clipped to image; destination offset keeps ref frame at (M, M)
    sx0, sy0 = x0 - M, y0 - M
    sx1, sy1 = x1 + M, y1 + M
    dx0, dy0 = 0, 0
    if sx0 < 0: dx0 = -sx0; sx0 = 0
    if sy0 < 0: dy0 = -sy0; sy0 = 0
    sx1 = min(sx1, g.shape[1]); sy1 = min(sy1, g.shape[0])
    fit = False
    if p["bbox"]:   # ink well outside the frame (an advert printed to the page edge): shrink the page to fit, not cut it
        b = list(p["bbox"])
        n, _, st, _ = cv2.connectedComponentsWithStats((g < 110).astype(np.uint8), connectivity=8)
        for x, y, w, h, a in st[1:]:   # big solid blocks (an advert's black header) the text bbox may have left out
            if a > 20000 and w > h and x > 0 and y > 0 and x + w < g.shape[1] and y + h < g.shape[0]:   # a header is wider than tall; a tall dark strip is the scan edge (Rummens)
                b = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
        out_px = max(0, x0 - b[0]) + max(0, b[2] - x1) + max(0, y0 - b[1]) + max(0, b[3] - y1)
        if out_px > FIT_PX:
            wx0, wy0 = max(0, min(x0, b[0]) - M), max(0, min(y0, b[1]) - M)
            wx1, wy1 = min(g.shape[1], max(x1, b[2]) + M), min(g.shape[0], max(y1, b[3]) + M)
            crop = g[wy0:wy1, wx0:wx1]
            f = min(cw / crop.shape[1], ch / crop.shape[0], 1.0)
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            h, w = crop.shape
            oy, ox = (ch - h) // 2, (cw - w) // 2
            canvas[oy:oy+h, ox:ox+w] = crop
            fit = True
    if not fit:
        crop = g[sy0:sy1, sx0:sx1]
        h, w = crop.shape
        canvas[dy0:dy0+h, dx0:dx0+w] = crop[:ch-dy0, :cw-dx0]
    dpi=300
    if greydir:   # render = "smooth": threshold after enlarging (smooth.py); the grey is kept for glyphs.py
        canvas = smooth.grey(canvas); dpi = int(300 * K)
        cv2.imwrite(f"{greydir}/{os.path.basename(out)[:-4]}.png", canvas)
        bw = ~smooth.bilevel(canvas, K)
    else:
        if K != 1:
            canvas = cv2.resize(canvas, None, fx=K, fy=K, interpolation=cv2.INTER_AREA); dpi=int(300*K)
        bw = threshold(canvas, K, bw_median)
    # isolated specks larger than a few pixels are removed after OCR (despeckle.py), so that OCR words can protect them
    inv = (~bw).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)   # plus loose dots < 4 px anywhere
    bw = bw | np.isin(lab, np.nonzero(st[:, cv2.CC_STAT_AREA] < max(2, int(round(4*K))))[0])
    bw = bw | edge_streaks(~bw, K)   # scan-edge shadow lines: gone before the ink extent (and so the centring) is measured
    # count ink outside ref frame (would be clipped)
    clipped = 0
    if p["bbox"] and not fit:
        b = p["bbox"]; clipped = max(0, x0 - b[0]) + max(0, b[2] - x1) + max(0, y0 - b[1]) + max(0, b[3] - y1)
    im = Image.fromarray(bw.astype(np.uint8) * 255).convert("1")
    im.save(out, compression="group4", dpi=(dpi, dpi))
    ink = ~bw
    cols = np.nonzero(ink.any(axis=0))[0]
    # text block: no header line or folio (top 10%), no long rules; this is what centring aligns, not the rules
    H = ink.shape[0]; t = ink.copy(); t[:int(.1 * H)] = False; t[int(.93 * H):] = False
    k, lab, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=8)
    t &= ~np.isin(lab, [i for i in range(1, k) if st[i, 2] >= 150 * K and st[i, 2] >= 25 * st[i, 3]])
    sm, _ = speck_mask(t.astype(np.uint8), int(80 * K * K), max(1, int(round(12 * K))), 0)   # specks go after OCR: measure without them
    t &= ~(sm > 0)
    tc = np.nonzero(t.sum(axis=0) >= 2)[0]
    if not len(cols): return out, clipped, None
    full = (int(cols[0]), int(cols[-1]) + 1)
    return out, clipped, full + ((int(tc[0]), int(tc[-1]) + 1) if len(tc) > 20 else full)

BODY_SHIFT = [0]
BODY_FRAC = 0.97   # ink at least this fraction of the body width: a body page, shifted with the body block
NEAR_FRAC = 0.85   # ...between this and BODY_FRAC: a near-full page (contents), centred on its own ink
HUG_FRAC = 0.1     # narrower pages whose left or right ink edge lies within this fraction of the body width from
                   # the body's edge are flush with it (title flush right, dedication and colophon flush left)


def centre_shifts(pages, cw, align):
    """Horizontal shift per TIFF so the median body block sits centred on the canvas. Narrow pages that are flush
    with a body edge stay flush with it after the shift, near-full pages and other narrow pages centre their own ink.
    `align` maps a 1-based page number to "left", "right", "centre" or "body" and overrides the rule."""
    full = {o: e[:2] for o, e in pages if e}
    ext = {o: e[2:] for o, e in pages if e}   # the text block (render): what is centred or aligned
    w0 = float(np.median([r - l for l, r in ext.values()]))
    body = [e for e in ext.values() if e[1] - e[0] >= 0.9 * w0]
    mw = float(np.median([r - l for l, r in body])); bl = float(np.median([l for l, _ in body]))
    s0 = int(round((cw - mw) / 2 - bl)); BODY_SHIFT[0] = s0
    out, odd = {}, []
    for o, _ in pages:
        e = ext.get(o)
        if not e: out[o] = 0; continue
        l, r = e; n = int(os.path.basename(o)[:3])
        how = align.get(str(n), align.get("*"))
        if how is None:
            w = r - l
            if w >= BODY_FRAC * mw: how = "body"
            elif w >= NEAR_FRAC * mw: how = "centre"
            elif abs(r - (bl + mw)) <= HUG_FRAC * mw: how = "right"
            elif abs(l - bl) <= HUG_FRAC * mw: how = "left"
            else: how = "centre"
        if how != "body": odd.append(f"{n}:{how}")
        out[o] = {"body": s0, "centre": int(round(cw / 2 - (l + r) / 2)),
                  "right": int(round(bl + mw + s0 - r)), "left": int(round(bl + s0 - l))}[how]
        fl, fr = full[o]; out[o] = max(-fl, min(cw - fr, out[o]))   # but never push a rule off the canvas
    print(f"non-body pages: {', '.join(odd)}", file=sys.stderr)
    return out


def apply_shift(args):
    path, dx, grey = args
    im = Image.open(path); dpi = im.info.get("dpi", (300, 300))
    a = np.array(im.convert("L")) > 127
    out = np.ones_like(a)
    if dx >= 0: out[:, dx:] = a[:, :a.shape[1] - dx]
    else: out[:, :dx] = a[:, -dx:]
    Image.fromarray(out.astype(np.uint8) * 255).convert("1").save(path, compression="group4", dpi=dpi)
    if grey:   # grey, d: the 300 dpi page moves along (dx is a multiple of K)
        g = cv2.imread(grey[0], 0); d = grey[1]; h = np.full_like(g, 255)
        if d >= 0: h[:, d:] = g[:, :g.shape[1] - d]
        else: h[:, :d] = g[:, -d:]
        cv2.imwrite(grey[0], h)
    return None


def render_at(args):
    """One page at a known shift: render, then move."""
    job, dx, d = args
    r = render(job)
    if dx: apply_shift((job[4], dx, job[7] and (f"{job[7]}/{os.path.basename(job[4])[:-4]}.png", d)))
    return r


def key(p):
    return os.path.basename(p["file"])[:-4]


def assemble(outdir, tifdir, drop=(), scale=1.0, bw_median=True, only=(), centre=True, align=None,
             frames_path=None, reframe=False, greydir=None):
    """Uniform 1-bit G4 TIFFs in reading order. The frames (canvas size, source window per page, horizontal shift)
    are computed on the first run and written to `frames_path`; later runs reuse them unless `reframe`, so a
    re-imaged page keeps the exact geometry of the OCR'd PDF. Returns (list of rendered TIFF paths, locked)."""
    pages = json.load(open(outdir + "/pages.json"))
    for p in pages:   # the PNGs sit next to pages.json; its absolute paths go stale when a book folder moves
        p["file"] = os.path.join(outdir, os.path.basename(p["file"]))
    drop = set(drop)
    pages = [p for p in pages if key(p) not in drop]
    settings = {"drop": sorted(drop), "scale": scale, "centre": centre, "align": align or {}, **({"render": "smooth"} if greydir else {})}
    locked = bool(frames_path and os.path.exists(frames_path) and not reframe)
    if locked:
        F = json.load(open(frames_path))
        if [f["key"] for f in F["pages"]] != [key(p) for p in pages]:
            raise SystemExit("Error: page list differs from frames.json (drop list or raw scans changed); run with --reframe")
        if F.get("settings") != settings:
            raise SystemExit(f"Error: recipe geometry settings changed since frames.json {F.get('settings')} -> {settings}; run with --reframe")
        cw, ch = F["canvas"]
        frame = {f["key"]: f["ref"] for f in F["pages"]}
        shifts_by_key = {f["key"]: f["shift"] for f in F["pages"]}
        print(f"frames: locked ({frames_path})", file=sys.stderr)
    else:
        if only:
            raise SystemExit("Error: --only needs an existing frames.json (run a full build first)")
        refs, side_ref = build_refs(pages)
        ws = [p["bbox"][2]-p["bbox"][0] for p in pages if p["bbox"]]; hs = [p["bbox"][3]-p["bbox"][1] for p in pages if p["bbox"]]
        mw0 = np.median(ws); mh0 = np.median(hs)
        rw = int(max(w for w in ws if w <= 1.12*mw0)); rh = int(max(h for h in hs if h <= 1.12*mh0))
        cw, ch = rw + 2 * M, rh + 2 * M
        frame = {}
        for p in pages:
            r = refs[(p["spread"], p["side"])]
            frame[key(p)] = [int(r[0]), int(r[1]), int(r[0] + rw), int(r[1] + rh)]
    os.makedirs(tifdir, exist_ok=True)
    if greydir: os.makedirs(greydir, exist_ok=True)
    jobs = []
    for i, p in enumerate(pages, 1):
        if only and p["spread"] not in only: continue
        jobs.append((p, frame[key(p)], cw, ch, f"{tifdir}/{i:03d}.tif", scale, bw_median, greydir))
    tif_key = {f"{tifdir}/{i:03d}.tif": key(p) for i, p in enumerate(pages, 1)}
    cache = PageCache(tifdir + ".json", source("bookscan.assemble", "bookscan.smooth", "scanrules"))
    def page_key(job, shift): return cache.key([job[0]["file"]], job[0]["bbox"], *job[1:4], *job[5:7], bool(greydir), shift)
    def outputs(o): return [o] + ([f"{greydir}/{os.path.basename(o)[:-4]}.png"] if greydir else [])
    done = {}
    if locked:   # the shift is known, so a page with unchanged inputs can be kept
        for j in jobs:
            if c := cache.get(os.path.basename(j[4]), page_key(j, shifts_by_key[tif_key[j[4]]])): done[j[4]] = (j[4], c[0], None)
    todo = [j for j in jobs if j[4] not in done]
    def at(j): dx = shifts_by_key[tif_key[j[4]]]; return j, dx, round(dx / scale)
    if todo:
        with ProcessPoolExecutor() as ex:
            for k, r in enumerate(ex.map(render_at, map(at, todo), chunksize=4) if locked else ex.map(render, todo, chunksize=4), 1):
                done[r[0]] = r
                if k % 25 == 0 or k == len(todo): print(f"{k}/{len(todo)}", file=sys.stderr, flush=True)
    res = [done[j[4]] for j in jobs]
    if locked:
        shifts = {o: shifts_by_key[tif_key[o]] for o, _, _ in res}
    elif centre:
        shifts = centre_shifts([(o, ext) for o, _, ext in res], int(cw * scale), align or {})
        if greydir: shifts = {o: int(scale * round(v / scale)) for o, v in shifts.items()}
        print("shifts (px): " + ", ".join(f"{int(os.path.basename(o)[:3])}:{v:+d}" for o, v in shifts.items() if v != BODY_SHIFT[0]) + f"; body {BODY_SHIFT[0]:+d}", file=sys.stderr)
    else:
        shifts = {o: 0 for o, _, _ in res}
    if not locked:
        with ProcessPoolExecutor() as ex:
            list(ex.map(apply_shift, [(o, shifts[o], greydir and (f"{greydir}/{os.path.basename(o)[:-4]}.png", round(shifts[o] / scale)))
                                      for o, _, _ in res if shifts[o]], chunksize=4))
    for j in todo:
        cache.put(os.path.basename(j[4]), page_key(j, shifts[j[4]]), outputs(j[4]), [done[j[4]][1]])
    cache.save(keep_old=bool(only))
    if locked: print(f"render: {len(todo)} pages made, {len(jobs) - len(todo)} unchanged", file=sys.stderr)
    if not locked and frames_path:
        by_key = {tif_key[o]: v for o, v in shifts.items()}
        F = {"canvas": [cw, ch], "settings": settings,
             "pages": [{"key": key(p), "ref": frame[key(p)], "shift": by_key[key(p)]} for p in pages]}
        with open(frames_path, "w") as f: json.dump(F, f, indent=0)
        print(f"frames: written ({frames_path})", file=sys.stderr)
    bad = [(os.path.basename(o), c) for o, c, _ in res if c > 30]
    print(f"canvas {cw}x{ch}, {len(jobs)} pages, {len(bad)} pages with (>30px) ink outside frame: {bad[:20]}", file=sys.stderr)
    return sorted(o for o, _, _ in res), locked

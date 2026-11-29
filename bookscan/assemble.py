#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""pages.json + cleaned page PNGs -> uniform 1-bit G4 TIFFs (300 dpi), in reading order."""
import sys, json, os
import numpy as np, cv2
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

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

def speck_mask(ink, area, r, h):
    d = cv2.dilate(ink, np.ones((1, 2*h+1), np.uint8)) if h else ink
    d = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)))
    n, lab = cv2.connectedComponents(d, connectivity=8)
    tot = np.bincount(lab[ink > 0], minlength=n)
    bad = (tot > 0) & (tot < area); bad[0] = False
    return bad[lab] & (ink > 0)

def render(args):
    p, ref, cw, ch, out, K, bw_median = args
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
    crop = g[sy0:sy1, sx0:sx1]
    h, w = crop.shape
    canvas[dy0:dy0+h, dx0:dx0+w] = crop[:ch-dy0, :cw-dx0]
    dpi=300
    if K != 1:
        canvas = cv2.resize(canvas, None, fx=K, fy=K, interpolation=cv2.INTER_AREA); dpi=int(300*K)
    dk=int(round(31*K))|1; sg=8*K
    bg = cv2.GaussianBlur(cv2.dilate(canvas, np.ones((dk, dk), np.uint8)).astype(np.float32), (0, 0), sg)
    # ink = clearly darker than the local paper level (handles faint print and highlighter grey)
    bw = ~(((canvas < 0.64 * bg) & (canvas < 200)) | (canvas < 110))
    if bw_median: bw = cv2.medianBlur(bw.astype(np.uint8)*255,3)>127
    # remove isolated specks (dust, binding debris): ink clusters (merged within 25 px, 150 px along the line)
    # holding fewer than 80 px; same rule as ~/dotfiles/bin/pdfdespeckle, scaled by K
    inv = (~bw).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)   # plus loose dots < 4 px anywhere
    bw = bw | np.isin(lab, np.nonzero(st[:, cv2.CC_STAT_AREA] < max(2, int(round(4*K))))[0])
    inv = (~bw).astype(np.uint8)
    bw = bw | speck_mask(inv, int(80*K*K), max(1, int(round(25*K))), int(round(150*K)))
    # count ink outside ref frame (would be clipped)
    clipped = 0
    if p["bbox"]:
        b = p["bbox"]; clipped = max(0, x0 - b[0]) + max(0, b[2] - x1) + max(0, y0 - b[1]) + max(0, b[3] - y1)
    im = Image.fromarray(bw.astype(np.uint8) * 255).convert("1")
    im.save(out, compression="group4", dpi=(dpi, dpi))
    return out, clipped

def assemble(outdir, tifdir, drop=(), scale=1.0, bw_median=True, only=()):
    """Uniform 1-bit G4 TIFFs in reading order; returns the list of TIFF paths."""
    pages = json.load(open(outdir + "/pages.json"))
    drop = set(drop)
    pages = [p for p in pages if os.path.basename(p["file"])[:-4] not in drop]
    refs, side_ref = build_refs(pages)
    ws = [p["bbox"][2]-p["bbox"][0] for p in pages if p["bbox"]]; hs = [p["bbox"][3]-p["bbox"][1] for p in pages if p["bbox"]]
    mw0 = np.median(ws); mh0 = np.median(hs)
    rw = int(max(w for w in ws if w <= 1.12*mw0)); rh = int(max(h for h in hs if h <= 1.12*mh0))
    cw, ch = rw + 2 * M, rh + 2 * M
    os.makedirs(tifdir, exist_ok=True)
    jobs = []
    for i, p in enumerate(pages, 1):
        if only and os.path.basename(p["file"])[:-4] not in only: continue
        r = refs[(p["spread"], p["side"])]
        jobs.append((p, [r[0], r[1], r[0] + rw, r[1] + rh], cw, ch, f"{tifdir}/{i:03d}.tif", scale, bw_median))
    res = []
    with ProcessPoolExecutor() as ex:
        for k, r in enumerate(ex.map(render, jobs, chunksize=4), 1):
            res.append(r)
            if k % 25 == 0 or k == len(jobs): print(f"{k}/{len(jobs)}", file=sys.stderr, flush=True)
    bad = [(os.path.basename(o), c) for o, c in res if c > 30]
    print(f"canvas {cw}x{ch}, {len(jobs)} pages, {len(bad)} pages with (>30px) ink outside frame: {bad[:20]}", file=sys.stderr)
    return [o for o, _ in res]

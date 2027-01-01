"""`bookscan dpi <book-dir>`: which dpi is worth its size for this scan (render "smooth")?
Sample pages are rendered at several dpi. Each is brought to what a screen shows (100, 200, 400% zoom at 227 ppi) and
compared with the 1200 dpi render: mean grey difference on ink, 0 to 255. It measures how smooth the edges are, not
whether detail is real: above the scan's own resolution more dpi only draws the same blurred letter finer.
LIMIT is a share of the 300 dpi difference, because the absolute numbers move with how grey a scan is. It comes from one
judgement by eye (klassevol: 400 dpi, 0.67, hardly better than 300; 600 dpi, 0.42, good). The NCZ scans give the same
shares (0.68 and 0.42), so expect 600 for ordinary book type: the advice is a check, dpi.png decides."""
import json, os, subprocess, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import smooth

DPIS, SCREENS, LIMIT = (300, 400, 600, 900, 1200), (227, 454, 908), .5


def measure(path):
    cv2.setNumThreads(1)
    g = cv2.imread(path, 0); H, W = g.shape; h, w = min(H, 1200), min(W, 1500)   # the middle: 1200 dpi of a full page is too large
    b = smooth.grey(g)[(H - h) // 2:(H + h) // 2, (W - w) // 2:(W + w) // 2]; h, w = b.shape
    A = {d: np.where(smooth.bilevel(b, d / 300), 0, 255).astype(np.uint8) for d in DPIS}
    see = lambda d, s: cv2.resize(A[d], (w * s // 300, h * s // 300), interpolation=cv2.INTER_AREA if d >= s else cv2.INTER_LINEAR).astype(np.float32)
    ref = {s: see(1200, s) for s in SCREENS}; ink = {s: max((r < 250).sum(), 1) for s, r in ref.items()}; kb = []
    with tempfile.TemporaryDirectory() as t:
        for d in DPIS:
            cv2.imwrite(f"{t}/a.pbm", A[d]); kb.append(len(subprocess.run(["jbig2", "-p", f"{t}/a.pbm"], check=True, capture_output=True).stdout) / 1024)
    ys, xs = np.nonzero(A[300] == 0); y, x = (int(np.median(ys)), int(np.median(xs))) if len(ys) else (h // 2, w // 2)
    y, x = min(max(y - 30, 0), h - 60), min(max(x - 200, 0), w - 400); crops = []
    for a in (b, *A.values()):
        n = a.shape[1] / w; c = a[int(y * n):int((y + 60) * n), int(x * n):int((x + 400) * n)]
        crops.append(cv2.resize(c, (2000, 300), interpolation=cv2.INTER_CUBIC if a is b else cv2.INTER_NEAREST))
    return kb, [[float(np.abs(see(d, s) - ref[s]).sum() / ink[s]) for s in SCREENS] for d in DPIS], int((ref[227] < 250).sum()), crops


def sweep(book_dir, samples=6):
    out = Path(book_dir).resolve() / "build" / "out"
    if not (out / "pages.json").exists(): raise SystemExit("Error: no build/out/pages.json; run bookscan build first")
    files = [out / Path(p["file"]).name for p in json.loads((out / "pages.json").read_text()) if p["bbox"]]
    files = [str(files[i]) for i in sorted(set(np.linspace(0, len(files) - 1, samples + 2).astype(int)[1:-1]))]
    with ProcessPoolExecutor(2) as ex: R = [r for r in ex.map(measure, files) if r[2] > 5000]   # skip (nearly) empty pages
    if not R: raise SystemExit("Error: the sample pages hold no text")
    kb, dev = np.mean([r[0] for r in R], 0), np.mean([r[1] for r in R], 0)
    print(f"{len(R)} sample pages, middle part only\n dpi   KB  difference with 1200 dpi at 100% / 200% / 400% zoom")
    for d, k, v in zip(DPIS, kb, dev): print(f"{d:4} {k:5.1f}  " + "  ".join(f"{x:5.1f}" for x in v))
    best = next(d for d, v in zip(DPIS, dev) if v[1] <= LIMIT * dev[0][1])
    f = ImageFont.load_default(36); S = Image.new("RGB", (2000, 350 * (len(DPIS) + 1)), "white"); dr = ImageDraw.Draw(S)
    for i, (c, n) in enumerate(zip(R[0][3], ("scan", *(f"{d} dpi" for d in DPIS)))):
        dr.text((8, i * 350 + 2), n, fill=(200, 0, 0), font=f); S.paste(Image.fromarray(c), (0, i * 350 + 46))
    S.save(out.parent / "dpi.png")
    print(f"smallest dpi with at most {LIMIT:.0%} of the 300 dpi difference at 200%: {best}   (look: {out.parent / 'dpi.png'})")
    return best

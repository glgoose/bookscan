"""Recipe `[scan] frame = "column"`: for one-page photocopies of an open book, with handwriting in the margins.
Runs once after the split, on the straightened pages in build/out. Finds the printed column, makes everything outside it
white, takes out pencil inside it, and gives every page the same frame, hung on the folio (the running head is missing
on chapter openings; the folio is not). Without it scansplit frames the largest text block, which cuts off a running
head or a footnote and differs from page to page.
Pencil is lighter than print: every printed letter has a dark core, a pencil stroke has none, so grey that is not near
a core goes. A pencil stroke right through a letter keeps what touches the letter."""
import json, sys
from pathlib import Path

import cv2, numpy as np

CORE, REACH, PAD, HANG = 75, 4, 10, 80   # grey level of a dark core; px at 300 dpi


def comps(m):
    return cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)


def rows(g):
    """Boxes (x0, y0, x1, y1) of the printed lines, top to bottom."""
    n, lab, st, _ = comps(g < 140)
    core = np.bincount(lab[g < CORE], minlength=n)
    ok = (st[:, 3] >= 9) & (st[:, 3] < 130) & (st[:, 2] < 400) & (core > .2 * st[:, 4]); ok[0] = False
    n, lab, st, _ = comps(cv2.dilate(ok[lab].astype(np.uint8), np.ones((1, 61), np.uint8)))
    return sorted(([x + 30, y, x + w - 30, y + h] for x, y, w, h, _ in st[1:] if h >= 14), key=lambda b: b[1])


def frame(outdir):
    """Frame the pages of build/out in place. A framed page is marked in pages.json, so a later run skips it."""
    stamp = Path(outdir) / "pages.json"; pages = json.loads(stamp.read_text())
    if all(p.get("frame") for p in pages): return pages
    found = []
    for p in pages:
        f = Path(outdir) / Path(p["file"]).name; g = cv2.imread(str(f), 0); R = rows(g)
        wide = [r for r in R if r[2] - r[0] > .4 * g.shape[1]]
        if len(wide) < 3:
            print(f"WARNING: frame: no text column on {f.name}, left as it is", file=sys.stderr); continue
        found.append((p, f, g, R, np.percentile([r[2] for r in wide], 75), np.percentile([r[2] - r[0] for r in wide], 90)))
    if not found: raise SystemExit("Error: frame: no text column found on any page")
    W = int(max(x[5] for x in found)); boxes = []   # the widest page: a page of bullets is narrower, and too narrow cuts letters
    for p, f, g, R, right, _ in found:
        x1 = int(right); x0 = x1 - W; mid = (x0 + x1) / 2
        inside = [r for r in R if r[0] > x0 - HANG and r[2] < x1 + 40 and r[2] - r[0] > 12]
        folio = [r for r in inside if r[2] - r[0] < 120 and abs((r[0] + r[2]) / 2 - mid) < 60]
        body = [r for r in inside if r[2] - r[0] > 150]
        last = max(r[3] for r in body)
        folio = [r for r in folio if r[1] > last + 20]
        if not folio: print(f"WARNING: frame: no folio found on {f.name}", file=sys.stderr)
        boxes.append([p, f, g, x0, x1, min(r[1] for r in body), folio[0][3] if folio else None])
    H = max(b - t for *_, t, b in boxes if b)
    for p, f, g, x0, x1, top, bottom in boxes:
        bottom = bottom or top + H
        near = cv2.dilate((g < CORE).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REACH + 1,) * 2))
        g[near == 0] = 255
        n, lab, st, _ = comps(g < 200)
        core = np.bincount(lab[g < CORE], minlength=n)
        keep = core >= np.minimum(.12 * st[:, 4], 12)
        cx, cy = st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2
        keep &= (cx > x0 - PAD) & (cx < x1 + PAD) | ((cx > x0 - HANG) & (cx <= x0) & (np.maximum(st[:, 2], st[:, 3]) <= 24) & (st[:, 4] > 100))
        # a bracket or hyphen that ends a printed line just past the column edge belongs to the line
        ends = np.zeros(n, bool)
        for a, t, b, u in R:
            if a < x1 - 30: ends |= (st[:, 0] >= a) & (st[:, 0] + st[:, 2] <= b + 2) & (cy > t) & (cy < u)
        keep |= ends & (core > 12) & (cx >= x1 + PAD) & (st[:, 0] + st[:, 2] < x1 + 40) & (st[:, 3] < 60)
        keep &= (cy > top - 12) & (cy < bottom + 12); keep[0] = True
        cut = ~keep & (core > 60) & (st[:, 3] >= 14) & (st[:, 3] < 60) & (cy > top) & (cy < bottom) & (cx > x0 - HANG) & (cx < x1 + 40)
        if cut.any(): print(f"WARNING: frame: {f.name}: {cut.sum()} dark letter-sized marks removed beside the column, at (x, y) "
                            f"{[(int(a), int(b)) for a, b in zip(cx[cut], cy[cut])][:8]}", file=sys.stderr)
        g[~keep[lab]] = 255
        g[:, :max(x0 - HANG, 0)] = 255; g[:, x1 + 40:] = 255; g[:max(top - 14, 0)] = 255; g[bottom + 14:] = 255
        cv2.imwrite(str(f), g)
        p["bbox"] = [int(v) for v in (x0, bottom - H, x1, bottom)]
    print(f"frame: column {W} x {H} px on {len(boxes)} pages", file=sys.stderr)
    stamp.write_text(json.dumps(pages))
    return pages

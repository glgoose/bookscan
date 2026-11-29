"""Regression against the uncentred PDF: every page of the new build must equal the uncentred page moved by the
per-page shift in frames.json (0 differing pixels). Usage: uv run python tests/regress_shift.py <new.pdf> <uncentred.pdf> <frames.json>"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pymupdf

def ink(p, i):
    pix = pymupdf.open(p)[i].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128

def job(a):
    new, unc, i, s = a
    x, y = ink(new, i), ink(unc, i)
    return i + 1, int((np.roll(y, s, 1) != x).sum())

if __name__ == "__main__":
    new, unc, fr = sys.argv[1:4]
    sh = [p["shift"] for p in json.load(open(fr))["pages"]]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(job, [(new, unc, i, s) for i, s in enumerate(sh)], chunksize=8))
    bad = [(p, d) for p, d in res if d]
    print(f"{len(res)} pages, {len(bad)} differ: {bad[:20]}")
    print("PASS" if not bad else "FAIL")

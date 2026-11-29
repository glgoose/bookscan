"""Regression: page bitmaps of two PDFs must be identical (0 differing pixels per page).
Usage: uv run python tests/regress.py <new.pdf> <reference.pdf>"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pymupdf


def diff(args):
    a, b, i = args
    out = []
    for path in (a, b):
        pix = pymupdf.open(path)[i].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        out.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128)
    if out[0].shape != out[1].shape:
        return i + 1, -1
    return i + 1, int((out[0] != out[1]).sum())


if __name__ == "__main__":
    a, b = sys.argv[1:3]
    n = len(pymupdf.open(a))
    assert n == len(pymupdf.open(b)), "page count differs"
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(diff, [(a, b, i) for i in range(n)], chunksize=8))
    bad = [(p, d) for p, d in res if d]
    print(f"{n} pages, {len(bad)} differ: {bad[:20]}")
    print("PASS" if not bad else "FAIL")
    sys.exit(bool(bad))

"""Gold-page OCR metric. The gold text is transcribed from the page images (line strips cut by ink projection, not by
OCR), read twice independently and adjudicated on crops; it is never produced by the engine under test.

  gold.py strips <book-dir> <out-dir>      line strips of the gold pages (PNG) + strips.tsv (page, strip, y0, y1)
  gold.py score <book-dir> <pdf> [...]     CER / WER of each PDF's text layer against tests/ocr/gold.tsv

Pages are PDF page numbers (1-based). GOLD pages are for tuning; HELD_OUT pages are never transcribed nor looked at
while tuning: a correction can only make text worse by changing a word, so on held-out pages every changed word is
adjudicated on its image crop instead (see LOG.md).

Metric (frozen 2026-11-30, before any variant ran): per printed line, the OCR words whose vertical centre is nearest
that line, ordered by x, against the gold line. Text is normalised (NFC, ligatures to letters, quotes
and dashes to ASCII) and compared literally: line-end hyphens stay on both sides, running heads and page numbers
count. CER is character edit distance with all whitespace removed (so a superscript note number glued to or apart
from its word does not count), divided by gold characters; WER is token edit distance over gold tokens."""
import os, sys, unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
GOLD = [3, 43, 66, 102, 117, 126, 157, 164, 170, 207, 238, 244, 247, 248, 249, 250]
# held out: pages in odd 16-page blocks (17-32, 49-64, ..., 241-252), minus gold pages
HELD_OUT = [p for p in range(1, 253) if (p - 1) // 16 % 2 == 1 and p not in GOLD]
PT2PX = 300 / 72

TRANS = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
                       "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                       "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                       "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
                       "−": "-", "­": "-", " ": " "})


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).translate(TRANS).split())


def bands(ink, min_gap=3):
    """Row ranges holding ink, gaps shorter than min_gap rows closed."""
    rows = ink.any(axis=1)
    out, start, gap = [], None, 0
    for y, r in enumerate(rows):
        if r:
            if start is None: start = y
            gap = 0; end = y
        elif start is not None:
            gap += 1
            if gap >= min_gap: out.append((start, end + 1)); start = None
    if start is not None: out.append((start, end + 1))
    return [b for b in out if b[1] - b[0] >= 4]   # drop dust-high bands


def strips(book, outdir, per=5, pad=6):
    """Strip PNGs of `per` lines each, strips.tsv, and lines.tsv (page, strip, line, y0, y1: one row per ink band)."""
    os.makedirs(outdir, exist_ok=True)
    rows, lines = [], []
    for p in GOLD:
        a = np.array(Image.open(f"{book}/build/tif/{p:03d}.tif").convert("L"))
        bs = bands(a < 128)
        for k in range(0, len(bs), per):
            grp = bs[k:k + per]
            y0, y1 = max(0, grp[0][0] - pad), min(a.shape[0], grp[-1][1] + pad)
            sid = f"p{p:03d}s{k // per + 1:02d}"
            Image.fromarray(a[y0:y1]).save(f"{outdir}/{sid}.png")
            rows.append((p, sid, y0, y1, len(grp)))
            lines += [(p, sid, i, b0, b1) for i, (b0, b1) in enumerate(grp, 1)]
    with open(f"{outdir}/strips.tsv", "w") as f:
        f.write("page\tstrip\ty0\ty1\tlines\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    with open(f"{outdir}/lines.tsv", "w") as f:
        for r in lines: f.write("\t".join(map(str, r)) + "\n")
    print(f"{len(rows)} strips, {len(lines)} lines of {len(GOLD)} pages -> {outdir}")


def load_gold(path=HERE / "gold.tsv"):
    """gold.tsv: page, strip, line, y0, y1, text (one row per printed line; y in px of build/tif)."""
    g = []
    for l in open(path, encoding="utf-8"):
        if l.startswith("#") or l.startswith("page\t") or not l.strip(): continue
        p, s, n, y0, y1, t = l.rstrip("\n").split("\t")
        g.append((int(p), s, int(n), int(y0), int(y1), t))
    return g


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def ocr_lines(pdf, gold):
    """OCR text per gold line: every word goes to the gold line nearest its vertical centre on that page, and the
    words of a line are ordered by x (so a separate column of note numbers or page numbers is no reading-order error)."""
    import pymupdf
    d = pymupdf.open(pdf)
    out = {}
    for p in sorted({g[0] for g in gold}):
        gl = [g for g in gold if g[0] == p]
        got = {(g[1], g[2]): [] for g in gl}
        for w in d[p - 1].get_text("words"):
            yc = (w[1] + w[3]) / 2 * PT2PX
            g = min(gl, key=lambda g: max(g[3] - yc, yc - g[4], 0))
            got[(g[1], g[2])].append((w[0], w[4]))
        for k, ws in got.items():
            out[(p, *k)] = " ".join(t for _, t in sorted(ws))
    return out


GROUPS = {"body": lambda p: p not in (3, 247, 248, 249, 250), "notes": lambda p: p >= 247, "toc": lambda p: p == 3}


def score(pdf, gold, detail=False, group=None):
    got = ocr_lines(pdf, gold)
    ce = cn = we = wn = 0
    for p, s, n, _, _, t in gold:
        if group and not GROUPS[group](p): continue
        g, o = norm(t), norm(got[(p, s, n)])
        c = lev(g.replace(" ", ""), o.replace(" ", "")); w = lev(g.split(), o.split())
        ce += c; cn += len(g.replace(" ", "")); we += w; wn += len(g.split())
        if detail and (c or w):
            print(f"  {s} L{n} cer {c} wer {w}\n     gold: {g}\n     ocr:  {o}")
    return ce, cn, we, wn


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "strips":
        strips(sys.argv[2], sys.argv[3])
    elif cmd == "score":
        gold = load_gold()
        detail = "-v" in sys.argv
        for pdf in [a for a in sys.argv[3:] if not a.startswith("-")]:
            parts = []
            for grp in (None, *GROUPS):
                ce, cn, we, wn = score(pdf, gold, detail and grp is None, grp)
                parts.append(f"{grp or 'all'} CER {100*ce/cn:.2f}% ({ce}) WER {100*we/wn:.2f}% ({we}/{wn})")
            print(f"{os.path.basename(pdf)}: " + " | ".join(parts))

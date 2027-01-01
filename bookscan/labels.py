"""Page labels: the printed page number of every PDF page, as a string per page.

Two sources, chosen in the recipe [pdf]:
  - label_start = N: one decimal run, N on the first PDF page. Right for a scan of every page of a book whose
    numbering starts at the first scanned page.
  - labels = "folio": read from the book itself. A folio is a number (decimal or roman) as the first or last word
    of the first or the last line of the page (not a band of fixed height: margins differ per book). Each read
    gives an offset (PDF page index minus value); a read counts only when a neighbouring read of the same style has
    the same offset, so a chapter number or a note number there is not taken for a folio. Pages without a
    confirmed read take the offset of the last confirmed read before them (a chapter opener without folio). The
    first run extends back to the first page with value 1 and the last run on to the end. A drop in offset means
    printed pages missing from the scan; it is reported with the PDF pages it falls between, not placed: which
    unread pages in that span follow the gap is not known (a blank before an opener, a part title's back), so
    they keep counting on. A page that no run reaches, or whose extended number would reach the next read, keeps its PDF page number in brackets, "[3]".
Where that guess is wrong, recipe [pdf] folios = { "48" = 53 } states the printed number of a PDF page; it counts
as a read without needing a neighbour.
Roman numbering is only looked for before the first decimal run (front matter)."""
import re, sys
from pathlib import Path

from pikepdf import Array, Dictionary, Name, String

ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


def roman_value(s):
    s = s.lower()
    if not s or any(c not in ROMAN for c in s): return None
    v = sum(-ROMAN[a] if ROMAN[a] < ROMAN[b] else ROMAN[a] for a, b in zip(s, s[1:])) + ROMAN[s[-1]]
    return v if to_roman(v) == s else None   # only canonical forms: "iiii" and "vx" are no folios


def to_roman(n):
    out = ""
    for v, r in ((100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v: out, n = out + r, n - v
    return out


def reads(hocr_dir, n):
    """[(page index, style "D" | "r", value)] for every folio-like word in the page bands."""
    from .tags import read_hocr
    out = []
    for i in range(n):
        _, _, lines = read_hocr(Path(hocr_dir) / f"{i + 1:06d}_ocr_hocr.hocr")
        if not lines: continue
        ends = {min(lines, key=lambda l: l[1][1]), max(lines, key=lambda l: l[1][3])}
        for _, b, t in ends:
            ws = t.split()
            for w in {ws[0], ws[-1]}:
                w = re.sub(r"^\W+|\W+$", "", w)
                if re.fullmatch(r"\d{1,3}", w) and int(w) > 0: out.append((i, "D", int(w)))
                elif (v := roman_value(w)) and len(w) <= 7: out.append((i, "r", v))
    return out


def confirmed(rs):
    """The reads whose offset a neighbouring read (in page order) shares."""
    rs = sorted(set(rs))
    off = [i - v for i, _, v in rs]
    return [r for k, r in enumerate(rs) if (k > 0 and off[k - 1] == off[k]) or (k + 1 < len(rs) and off[k + 1] == off[k])]


def fill(labels, rs, style, lo, hi):
    """Number pages lo..hi-1 from the confirmed reads `rs` of one style. Returns [(printed after, missing)]."""
    if not rs: return []
    gaps = []
    for k, (i, _, v) in enumerate(rs):
        o = i - v
        end = rs[k + 1][0] if k + 1 < len(rs) else hi
        nxt = rs[k + 1][2] if k + 1 < len(rs) else None
        start = i if k else max(lo, o + 1)   # the first run reaches back to value 1
        if nxt is not None and (o2 := rs[k + 1][0] - nxt) < o:
            gaps.append((f"{o - o2} between pdf {i + 1} and {rs[k + 1][0] + 1}", text((style, v)), text((style, nxt))))
        for p in range(start, end):
            val = p - o
            if nxt is not None and val >= nxt: break
            labels[p] = (style, val)
    return gaps


def text(lab):
    style, v = lab
    return str(v) if style == "D" else to_roman(v) if style == "r" else v


def from_folios(hocr_dir, n, known=None):
    rs = reads(hocr_dir, n)
    if not confirmed(rs):
        raise SystemExit('labels = "folio": no page numbers read in the page bands; set label_start = N instead')
    dec = confirmed([r for r in rs if r[1] == "D"])
    if known:
        forced = {int(p) - 1: v for p, v in known.items()}
        dec = sorted([r for r in dec if r[0] not in forced] + [(i, "D", v) for i, v in forced.items()])
    first = dec[0][0] - (dec[0][2] - 1) if dec else n   # PDF page of printed 1
    rom = confirmed([r for r in rs if r[1] == "r" and r[0] < max(first, 0)])
    labels = [None] * n
    gaps = fill(labels, rom, "r", 0, max(first, 0)) + fill(labels, dec, "D", 0, n)
    for p in range(n):
        if labels[p] is None: labels[p] = ("P", f"[{p + 1}]")
    out = [text(l) for l in labels]
    runs = runs_of(labels)
    desc = ", ".join(f"{text(a)}-{text(b)} on pdf {s + 1}-{e + 1}" if s != e else f"{text(a)} on pdf {s + 1}"
                     for s, e, a, b in runs)
    print(f"labels: folio, {desc}", file=sys.stderr)
    if gaps:
        print(f"labels: {sum(int(m.split()[0]) for m, *_ in gaps)} printed pages not in the scan: "
              + ", ".join(f"{m} ({a}..{b})" for m, a, b in gaps), file=sys.stderr)
    if len(set(out)) < n:
        raise SystemExit("labels: folio labels are not unique (a bug): " + str(sorted(x for x in out if out.count(x) > 1)))
    return out


def runs_of(labels):
    """[(first page, last page, first label, last label)] of consecutive pages with consecutive values."""
    runs = []
    for p, l in enumerate(labels):
        if runs and l[0] != "P" and runs[-1][2][0] == l[0] and runs[-1][3][1] + 1 == l[1] and runs[-1][1] == p - 1:
            runs[-1] = (runs[-1][0], p, runs[-1][2], l)
        else:
            runs.append((p, p, l, l))
    return runs


def page_labels(pf, hocr_dir, n):
    """The printed label of every PDF page, from the recipe [pdf] table."""
    if pf.get("labels") == "folio": return from_folios(hocr_dir, n, pf.get("folios"))
    if "label_start" not in pf: raise SystemExit('recipe [pdf]: set label_start = N or labels = "folio"')
    return [str(pf["label_start"] + p) for p in range(n)]


def nums(labels):
    """/PageLabels /Nums for a list of label strings: decimal and lower-roman runs, the rest as a literal prefix."""
    parsed = []
    for t in labels:
        if re.fullmatch(r"\d+", t): parsed.append(("D", int(t)))
        elif (v := roman_value(t)) and t == t.lower(): parsed.append(("r", v))
        else: parsed.append(("P", t))
    out = []
    for s, _, a, _ in runs_of(parsed):
        out += [s, Dictionary(S=Name("/" + a[0]), St=a[1]) if a[0] != "P" else Dictionary(P=String(a[1]))]
    return Array(out)

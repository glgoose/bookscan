"""Correct tesseract's hOCR before the text layer is rendered. Every change is tied to the page image: a word is
only replaced or inserted when a second reading of its own crop supports it, never from a word list.

  1. re-read: a word under THRESH confidence is read again from a tight 3x crop by tesseract (--psm 8) and by
     Apple Vision. The psm 8 text replaces it if it scores higher and Vision does not read the original, or if
     Vision reads the same text. Words without a letter or digit are left alone (a lone dash has no context).
     When the new text ends with the next word and that word's box overlaps, the next word is the same ink read
     twice and is dropped (changes.tsv: new '').
  2. ligature: a word with fh/fm/fn/ft becomes its fi/ffi variant only when Vision reads that variant.
  3. dropped words: ink in a line band that no word box covers (and that does not touch a word) is read alone and
     together with the next word; it is inserted when a tesseract and a Vision reading agree.
  4. note numbers: in a list of notes each note starts with a small mark in a left column (the column where the
     marks the OCR did read sit). The marks are found as ink in that column and counted in reading order. Known
     values are the OCR's reading of a mark, or where it has none a single tesseract or Vision reading of its crop.
     Between two known marks whose difference equals their distance in the count, every mark gets its counted
     number (a missing one is inserted, a misread one replaced). Before the first known mark the count runs back to
     1 only if it lands on the list's first mark; past the last one it continues only while tesseract or Vision
     reads the number that should come next.
  5. years in old-style figures: the 1 of an old-style 2011 sits low and narrow, and tesseract reads "(2011)" as
     "(201)" or "(20u)" even with high confidence. A token whose core is three characters starting like a year
     (15 to 20) is read again by Vision from a 2x crop; it becomes Vision's reading when that is the same token with
     a four-digit year that starts with the old core's digits and keeps its brackets and punctuation.
  6. closing quotes: the face tucks a period or comma under a closing ’, and tesseract reads the pair as ! or ;, or
     keeps only one of the two. Inside a quote opened with ‘ (same paragraph), the first word that ends in ’ ! ; . ?
     and shows a closing ’ in its ink gets its end rewritten from the ink: ’, then a dot on the baseline (.), a dot
     with a tail below it (,), or nothing. The marks are told apart by size and height against the word's x-height.

Rules and their scores: tests/ocr/LOG.md. Change VERSION when a rule changes: it is part of the OCR digest."""
import os, re, subprocess, sys, tempfile, unicodedata
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import statistics

import numpy as np
from lxml import etree
from PIL import Image
from scipy import ndimage

VERSION = "4"
THRESH = 90
NS = "{http://www.w3.org/1999/xhtml}"
TR = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-"})
LIG = re.compile(r"f[hmnt]")


def n(s):
    return unicodedata.normalize("NFC", s).translate(TR).strip()


def bbox(e):
    return tuple(int(v) for v in e.get("title").split(";")[0].split()[1:5])


def conf(e):
    return int(e.get("title").split("x_wconf")[1])


def set_word(e, text, c):
    e.text = text
    e.set("title", re.sub(r"x_wconf \d+", f"x_wconf {c}", e.get("title")))


# ---- readers (run in worker processes) ----

@lru_cache(maxsize=4)
def page_image(path):
    return Image.open(path).convert("L")


def crop(path, bb, scale=3, pad=6):
    """The word box only, on a white margin (no ink of neighbouring words), upscaled."""
    x0, y0, x1, y1 = bb
    w = page_image(path).crop((x0, y0, x1, y1))
    c = Image.new("L", (w.width + 2 * pad, w.height + 2 * pad), 255)
    c.paste(w, (pad, pad))
    return c.resize((int(c.width * scale), int(c.height * scale)), Image.Resampling.LANCZOS)


def vision(img):
    import io
    import Vision
    from Foundation import NSData
    buf = io.BytesIO(); img.save(buf, "PNG"); b = buf.getvalue()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(b, len(b)), None)
    r = Vision.VNRecognizeTextRequest.alloc().init()
    r.setRecognitionLevel_(0); r.setRecognitionLanguages_(["nl-NL"]); r.setUsesLanguageCorrection_(False)
    h.performRequests_error_([r], None)
    return " ".join(o.topCandidates_(1)[0].string() for o in (r.results() or []))


def tess(img, psm, lang):
    """(text, confidence) of a single-word read (psm 8), or (text, -1) of a line read (psm 7)."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name, dpi=(900, 900))
        out = subprocess.run(["tesseract", f.name, "-", "--psm", str(psm), "-l", lang, "tsv"],
                             capture_output=True, text=True).stdout
    ws = [r.split("\t") for r in out.splitlines()[1:]]
    ws = [r for r in ws if len(r) == 12 and r[0] == "5" and r[11].strip()]
    if psm == 7: return " ".join(r[11] for r in ws), -1
    return (ws[0][11], int(float(ws[0][10]))) if len(ws) == 1 else ("", -1)


def read_word(a):
    path, bb, lang = a
    c = crop(path, bb)
    return (*tess(c, 8, lang), vision(c))


def read_vision(a):
    path, bb = a
    return vision(crop(path, bb))


YEAR = re.compile(r"^([(\[]?)((?:1[5-9]|20)[0-9A-Za-z|])([)\],.;:]*)$")
YEAR4 = re.compile(r"^([(\[]?)((?:1[5-9]|20)\d\d)([)\],.;:]*)$")


def read_year(a):
    path, bb = a
    return vision(crop(path, bb, scale=2))


def year_fix(o, v):
    """Vision's reading `v` of a year-like token `o`, if it is the same token with a four-digit year."""
    m, r = YEAR.match(n(o)), YEAR4.match(n(v))
    if not (m and r) or (m[1], m[3]) != (r[1], r[3]): return None
    digits = re.match(r"\d*", m[2])[0]
    return n(v) if r[2].startswith(digits) else None


def baseline(line, x):
    m = re.search(r"baseline ([-0-9.]+) ([-0-9.]+)", line.get("title") or "")
    b = bbox(line)
    return b[3] + (float(m[2]) + float(m[1]) * (x - b[0]) if m else 0)


def ink_end(ink, w):
    """Marks in the right end of a word: (closing quote, '.' or ',' or '', exclamation bar), or None without letters.
    Sizes are in the word's x-height (median height of letters standing on the baseline)."""
    x0, y0, x1, _ = bbox(w); bl = round(baseline(w.getparent(), x1)); top = max(0, y0 - 4)
    lab, _ = ndimage.label(ink[top:bl + 16, x0:x1 + 4])
    comps = [(xs.start + x0 - x1, xs.stop + x0 - x1, ys.start + top - bl, ys.stop + top - bl, int((lab[ys, xs] == i).sum()))
             for i, (ys, xs) in enumerate(ndimage.find_objects(lab), 1)]
    letters = [c[3] - c[2] for c in comps if c[4] > 80 and abs(c[3]) <= 3]
    if not letters: return None
    xh = statistics.median(letters); A = xh * xh
    end = [c for c in comps if c[0] >= -0.75 * xh]
    quote = any(c[3] <= -0.8 * xh and c[3] - c[2] >= 0.35 * xh and 0.045 * A <= c[4] <= 0.125 * A for c in end)
    dot = any(c[2] >= -0.5 * xh and c[3] <= 0.1 * xh + 1 and 0.03 * A <= c[4] <= 0.08 * A for c in end)
    comma = any(c[2] >= -0.5 * xh and c[3] >= 0.15 * xh and 0.075 * A <= c[4] <= 0.15 * A for c in end)
    bang = any(c[3] - c[2] >= 0.8 * xh and c[1] - c[0] <= 0.35 * xh and -0.5 * xh <= c[3] <= -0.1 * xh for c in end)
    return quote, "," if comma else "." if dot else "", bang


def quote_end(t, ink):
    """The word `t` with its end rewritten from `ink` (see ink_end), or None when nothing changes."""
    quote, punct, bang = ink
    if not quote: return None
    m = re.match(r"^(.*?)(\u2019[.,;:]?)$", t)
    if m: core = m[1]   # the OCR saw the quote: what stands before it is real
    else:
        core = t.rstrip(".,;:!'")
        if bang and t.endswith("!"): core += "!"
    new = core + "\u2019" + punct
    return new if core and new != t else None


def read_mark(a):
    path, bb, lang = a
    c = crop(path, bb, scale=4)
    return tess(c, 8, lang)[0], vision(c)


def read_blob(a):
    path, bb, nxt, lang = a
    c = crop(path, bb)
    solo = (tess(c, 8, lang)[0], vision(c))
    if nxt is None: return solo, None
    c = crop(path, (bb[0], min(bb[1], nxt[1]), nxt[2], max(bb[3], nxt[3])))
    return solo, (tess(c, 7, lang)[0], vision(c))


# ---- rules ----

def mark_column(docs, words, img):
    """x range of note marks: small pure-digit words at a line start, on pages that hold three or more of them."""
    import statistics
    xs = []
    for p in docs:
        ws = words[p]
        if not ws: continue
        med = statistics.median(bbox(w)[3] - bbox(w)[1] for w in ws)
        W = page_image(img[p]).width
        m = [bbox(w) for w in ws if (w.text or "").isdigit() and len(w.text) <= 3
             and bbox(w)[3] - bbox(w)[1] < 0.75 * med and bbox(w)[0] < 0.2 * W]
        if len(m) >= 3: xs += m
    if len(xs) < 6: return None
    x0s, x1s = sorted(b[0] for b in xs), sorted(b[2] for b in xs)
    return x0s[len(x0s) // 10] - 8, x1s[-len(x1s) // 10 - 1] + 8


def mark_slots(ink, words, col, med):
    """Small ink marks in the mark column that start a text line: (x0, y0, x1, y1) top to bottom. Ink under a word
    that runs on past the column is body text, not a mark."""
    cx0, cx1 = col
    m = ink[:, cx0:cx1].copy()
    for x0, y0, x1, y1 in words:
        if x0 < cx1 and x1 > cx1 + 10: m[y0:y1, max(0, x0 - cx0):] = False
    rows = np.flatnonzero(m.any(axis=1))
    segs = []
    for r in rows:
        if segs and r - segs[-1][1] <= 6: segs[-1][1] = r
        else: segs.append([r, r])
    out = []
    for a, b in segs:
        sub = m[a:b + 1]; cols = np.flatnonzero(sub.any(axis=0))
        if sub.sum() < 15 or b - a + 1 > 0.75 * med or b - a + 1 < 6: continue
        bb = (cx0 + int(cols[0]), int(a), cx0 + int(cols[-1]) + 1, int(b) + 1)
        if any(w[0] > bb[2] and w[0] - bb[2] < 120 and w[1] < bb[3] and bb[1] < w[3] for w in words):
            out.append(bb)
    return out


def number_marks(slots, known, reads):
    """Counted numbers for the slots (index -> number) from the known marks (index -> number read by the OCR) and
    the engine reads (index -> set of numbers read). See rule 4 in the module docstring."""
    known = {**{i: next(iter(r)) for i, r in reads.items() if len(r) == 1}, **known}   # an engine read where OCR has none
    ks = sorted(known)
    off = {i: known[i] - i for i in ks}
    good = [i for k, i in enumerate(ks) if (k and off[ks[k - 1]] == off[i]) or (k + 1 < len(ks) and off[ks[k + 1]] == off[i])]
    out = {}
    for a, b in zip(good, good[1:]):
        if off[a] == off[b]:
            for i in range(a, b + 1): out[i] = i + off[a]
    if not good: return out
    first, last = good[0], good[-1]
    if 0 + off[first] == 1:
        for i in range(first + 1): out[i] = i + off[first]
    else:
        for i in range(first - 1, -1, -1):
            if i + off[first] < 1 or (i + off[first]) not in reads[i]: break
            out[i] = i + off[first]
    for i in range(last, len(slots)):
        if i > last and (i + off[last]) not in reads[i]: break
        out[i] = i + off[last]
    return out


def choose(o, oc, t, tc, v):
    if not t or n(t) == n(o) or not any(ch.isalnum() for ch in o + t): return None
    return t if (tc > oc and n(v) != n(o)) or n(v) == n(t) else None


def blobs(ink, words, line, cx0, cx1, gap=12):
    """Uncovered ink segments in a line band: (x0, y0, x1, y1), dust and slivers dropped."""
    _, ly0, _, ly1 = line
    m = ink[ly0:ly1, :].copy()
    for x0, y0, x1, y1 in words:
        if y1 > ly0 and y0 < ly1: m[max(0, y0 - ly0 - 2):max(0, y1 - ly0 + 2), max(0, x0 - 3):x1 + 3] = False
    m[:, :cx0] = False; m[:, cx1:] = False
    cols = np.flatnonzero(m.any(axis=0))
    if not len(cols): return []
    segs, s, e = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - e > gap: segs.append((s, e + 1)); s = c
        e = c
    segs.append((s, e + 1))
    out = []
    for s, e in segs:
        sub = m[:, s:e]; rows = np.flatnonzero(sub.any(axis=1))
        if sub.sum() < 40 or e - s < 5 or rows[-1] - rows[0] < 12: continue
        out.append((int(s), ly0 + int(rows[0]), int(e), ly0 + int(rows[-1]) + 1))
    return out


def fix_marks(docs, words, img, lang, ex, changes):
    """Rule 4: number the note marks in `docs` (page -> (file, tree)) in place, appending to `changes`."""
    col = mark_column(docs, words, img)
    slots = []   # (page, bbox) of every mark in reading order, on pages with three or more
    if col:
        import statistics
        for p, (_, d) in docs.items():
            ws = [bbox(w) for w in d.findall(f".//{NS}span[@class='ocrx_word']")]
            if not ws: continue
            med = statistics.median(b[3] - b[1] for b in ws)
            found = mark_slots(np.array(page_image(img[p])) < 128, ws, col, med)
            if len(found) >= 3: slots += [(p, b) for b in found]
    if slots:
        def over(w, b): return bbox(w)[0] < b[2] + 3 and b[0] - 3 < bbox(w)[2] and bbox(w)[1] < b[3] and b[1] < bbox(w)[3]
        at = []
        for p, b in slots:
            ws = [w for w in docs[p][1].findall(f".//{NS}span[@class='ocrx_word']") if over(w, b) and bbox(w)[2] < col[1] + 10]
            at.append(ws[0] if len(ws) == 1 else None)
        known = {i: int(n(w.text)) for i, w in enumerate(at) if w is not None and n(w.text or "").isdigit()}
        reads = {i: {int(x) for x in map(n, r) if x.isdigit()}
                 for i, r in enumerate(ex.map(read_mark, [(img[p], b, lang) for p, b in slots]))}
        nums = number_marks(slots, known, reads)
        for i, v in nums.items():
            (p, b), w, t = slots[i], at[i], str(v)
            if w is not None:
                if n(w.text or "") != t:
                    changes.append((p, *bbox(w), w.text, conf(w), t, 90)); set_word(w, t, 90)
                continue
            lines = [ln for ln in docs[p][1].findall(f".//{NS}span[@class='ocr_line']")
                     if bbox(ln)[1] < b[3] and b[1] < bbox(ln)[3] and bbox(ln)[2] > b[2]]
            if not lines: continue
            ln = max(lines, key=lambda l: min(b[3], bbox(l)[3]) - max(b[1], bbox(l)[1]))
            e = etree.Element(f"{NS}span", {"class": "ocrx_word", "id": f"{ln.get('id')}_note{b[0]}",
                                            "title": f"bbox {b[0]} {b[1]} {b[2]} {b[3]}; x_wconf 90"})
            e.text = t
            kids = list(ln); pos = sum(1 for k in kids if bbox(k)[0] < b[0])
            ln.insert(pos, e)
            if pos == 0 and kids: e.tail = ln.text
            else: e.tail = kids[pos - 1].tail if kids else None
            changes.append((p, *b, "", 0, t, 90))
        print(f"ocrfix: {len(slots)} note marks, {len(known)} read, {len(nums)} numbered", file=sys.stderr)


def correct(wd, tifs, lang="nld", jobs=None):
    """Correct every NNNNNN_ocr_hocr.hocr in `wd` in place; page N was made from tifs[N-1] (TESSDATA_PREFIX must
    name the traineddata of the first phase). Writes wd/changes.tsv (page x0 y0 x1 y1 old oldconf new newconf;
    old '' = inserted word) and returns the number of changes."""
    wd = Path(wd)
    docs = {int(f.name[:6]): (f, etree.parse(str(f))) for f in sorted(wd.glob("*_ocr_hocr.hocr"))}
    img = {p: str(tifs[p - 1]) for p in docs}
    words = {p: d.findall(f".//{NS}span[@class='ocrx_word']") for p, (_, d) in docs.items()}
    changes = []
    ex = ProcessPoolExecutor(jobs or os.cpu_count())

    # 1. re-read low-confidence words
    low = [(p, w) for p in docs for w in words[p] if conf(w) < THRESH]
    print(f"ocrfix: re-reading {len(low)} words under confidence {THRESH}", file=sys.stderr, flush=True)
    for k, ((p, w), (t, tc, v)) in enumerate(zip(low, ex.map(read_word, [(img[p], bbox(w), lang) for p, w in low],
                                                              chunksize=16)), 1):
        if w.getparent() is None: continue   # dropped above as a duplicate
        o, oc = w.text or "", conf(w)
        new = choose(o, oc, t, tc, v)
        if new:
            changes.append((p, *bbox(w), o, oc, new, max(tc, 0))); set_word(w, new, max(tc, 0))
            nx = w.getnext()   # the same ink read twice: tesseract also gave the tail its own, overlapping box
            if (nx is not None and nx.get("class") == "ocrx_word" and bbox(nx)[0] < bbox(w)[2] and n(nx.text or "")
                    and n(new).endswith(n(nx.text)) and not n(o).endswith(n(nx.text))):
                changes.append((p, *bbox(nx), nx.text, conf(nx), "", 0))
                w.tail = nx.tail; w.getparent().remove(nx)
        if k % 500 == 0: print(f"  {k}/{len(low)}", file=sys.stderr, flush=True)

    # 2. fi ligatures read as fh/fm/fn/ft
    lig = [(p, w) for p in docs for w in words[p] if LIG.search(w.text or "") and w.getparent() is not None]
    for (p, w), v in zip(lig, ex.map(read_vision, [(img[p], bbox(w)) for p, w in lig], chunksize=16)):
        o = w.text
        cands = {n(o[:m.start()] + r + o[m.end():]) for m in LIG.finditer(o) for r in ("fi", "ffi")}
        if n(v) in cands:
            changes.append((p, *bbox(w), o, conf(w), n(v), conf(w))); set_word(w, n(v), conf(w))

    # 3. dropped words
    jobs_ = []
    for p, (_, d) in docs.items():
        ink = np.array(page_image(img[p])) < 128
        boxes = [bbox(w) for w in words[p]]
        good = [bbox(w) for w in words[p] if conf(w) >= 50]
        if not good: continue
        cx0, cx1 = max(0, min(b[0] for b in good) - 60), max(b[2] for b in good) + 60
        seen = []
        for ln in d.findall(f".//{NS}span[@class='ocr_line']"):
            for b in blobs(ink, boxes, bbox(ln), cx0, cx1):
                if any(b[0] < s[2] and s[0] < b[2] and b[1] < s[3] and s[1] < b[3] for s in seen): continue
                seen.append(b)
                near = [w for w in boxes if w[1] < b[3] and b[1] < w[3]]
                if min([max(w[0] - b[2], b[0] - w[2]) for w in near] or [999]) < 10: continue  # touches a word
                after = sorted((w for w in words[p] if bbox(w)[0] >= b[2] and abs(bbox(w)[1] - b[1]) < 40),
                               key=lambda w: bbox(w)[0])
                nxt = after[0] if after and bbox(after[0])[0] - b[2] < 60 else None
                jobs_.append((p, ln, b, nxt))
    reads = ex.map(read_blob, [(img[p], b, bbox(x) if x is not None else None, lang) for p, _, b, x in jobs_])
    for (p, ln, b, nxt), (solo, ctx) in zip(jobs_, reads):
        ts, vs = {n(solo[0])}, {n(solo[1])}
        if ctx:   # context read: first token is the blob, trusted only if the second is the known next word
            for out, r in ((ts, ctx[0]), (vs, ctx[1])):
                tok = n(r).split()
                if len(tok) == 2 and tok[1] == n(nxt.text or ""): out.add(tok[0])
        both = sorted(x for x in ts & vs if x and any(ch.isalnum() for ch in x))
        if len(both) != 1: continue
        w = etree.Element(f"{NS}span", {"class": "ocrx_word", "id": f"{ln.get('id')}_gap{b[0]}",
                                        "title": f"bbox {b[0]} {b[1]} {b[2]} {b[3]}; x_wconf 90"})
        w.text = both[0]
        kids = list(ln); pos = sum(1 for k in kids if bbox(k)[0] < b[0])
        ln.insert(pos, w)
        if pos == 0 and kids: w.tail = ln.text
        else: w.tail = kids[pos - 1].tail if kids else None
        changes.append((p, *b, "", 0, both[0], 90))

    # 5. years in old-style figures (before the note marks, which set their own text)
    yrs = [(p, w) for p in docs for w in words[p] if w.getparent() is not None and YEAR.match(n(w.text or ""))]
    k = 0
    for (p, w), v in zip(yrs, ex.map(read_year, [(img[p], bbox(w)) for p, w in yrs], chunksize=8)):
        new = year_fix(w.text, v)
        if new:
            changes.append((p, *bbox(w), w.text, conf(w), new, conf(w))); set_word(w, new, conf(w)); k += 1
    print(f"ocrfix: {len(yrs)} year-like tokens, {k} read as four-digit years", file=sys.stderr, flush=True)

    # 6. closing quotes with a tucked-in period or comma (ink only, no reading engine)
    k = 0
    for p, (_, d) in docs.items():
        ink = None
        for par in d.iter(f"{NS}p"):
            open_ = False
            for w in [w for w in par.iter(f"{NS}span") if w.get("class") == "ocrx_word"]:
                t = w.text or ""
                if t.startswith("\u2018"): open_ = True
                if not open_ or not re.search(r"[\u2019!;.?]$", t) or len(t) < 3: continue
                if ink is None: ink = np.array(page_image(img[p])) < 128
                e = ink_end(ink, w)
                if not e or not e[0]: continue
                open_ = False
                new = quote_end(t, e)
                if new:
                    changes.append((p, *bbox(w), t, conf(w), new, conf(w))); set_word(w, new, conf(w)); k += 1
    print(f"ocrfix: {k} closing quotes rewritten from their ink", file=sys.stderr, flush=True)

    # 4. note numbers
    fix_marks(docs, words, img, lang, ex, changes)
    ex.shutdown()

    for p in {c[0] for c in changes}:
        f, d = docs[p]
        d.write(str(f), xml_declaration=True, encoding="UTF-8")
    with open(wd / "changes.tsv", "w", encoding="utf-8") as fh:
        for c in changes: fh.write("\t".join(map(str, c)) + "\n")
    print(f"ocrfix: {len(changes)} words changed or inserted (list: {wd / 'changes.tsv'})", file=sys.stderr)
    return len(changes)


if __name__ == "__main__":   # ocrfix.py <work-dir> <tif-dir> [lang]
    correct(sys.argv[1], sorted(Path(sys.argv[2]).glob("*.tif")), *sys.argv[3:4])

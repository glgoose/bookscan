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

  7. note marks in the body: small ink that sits raised in a text line (bottom well above the baseline, 0.35 to 0.9
     x-height, no letter ink below it, not shaped like the book's own quotes, which are learnt from words the OCR
     read as opening with \u2018) is read from a 4x crop by tesseract and Vision. The count 1, 2, 3 ... is aligned to
     these candidates in reading order: a read of the number, a read that is part of it (the 2 of 27), or for an
     unread mark an ink gap or line end after it; a number given on weak evidence is dropped when another candidate
     between its neighbours fits as well. The number is glued to its word, as printed (word.5): ink the OCR read as
     part of the word (\u00b0, *, a false \u201d) is cut off by reading the word again up to the mark, and a closing
     quote before it is written from the ink as in rule 6. Runs before rule 6; the body count lets rule 4 number a
     last note the OCR could not read. Writes notes.tsv (mark and note positions) for the link step.
  8. word boxes: tesseract can give a word a box that runs over the next word on the printed line (an italic
     word over the next one, a URL over the rest of its line), which breaks selection and highlighting. When the
     overlap is most of the next word, the box is trimmed to its last ink before the next word starts. When it is
     small, the words interlock (a hook of f or J over or under the next glyph) or one box starts on the other
     word's last glyph, so the boxes end and start at the word space: the widest run of blank columns near the
     overlap in the middle band of the line.
     A word with a brace over the word before it ("(red.)," + "},") is read together with that word by Vision
     (alone it reads nothing); when Vision gives the first word's text, or the two with brackets for braces, the
     pair becomes that one word with their union box.
     changes.tsv lists a trimmed box as old text = new text, with the old box. Runs last.

Rules and their scores: tests/ocr/LOG.md. Change VERSION when a rule changes: it is part of the OCR digest."""
import bisect, os, re, subprocess, sys, tempfile, unicodedata
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import statistics

import numpy as np
from lxml import etree
from PIL import Image
from scipy import ndimage

VERSION = "8"
THRESH = 90
NS = "{http://www.w3.org/1999/xhtml}"
TR = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-"})
LIG = re.compile(r"f[hmnt]")
QUOTES = tuple("\"'\u2018\u2019\u201c\u201d")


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


class VisionError(RuntimeError):
    """Apple Vision refused a request: every rule that compares with a Vision read would degrade, so stop."""


def vision_selftest():
    """Read a rendered word; stop the build when accurate recognition fails; a restart of the Mac is the first thing to try."""
    from PIL import ImageDraw, ImageFont
    img = Image.new("L", (600, 120), 255)
    ImageDraw.Draw(img).text((20, 20), "Hello world", fill=0, font=ImageFont.load_default(size=64))
    try:
        got = vision(img)
    except VisionError as e:
        raise SystemExit(f"ocrfix: Apple Vision accurate recognition fails ({e}); the corrections would silently "
                         "degrade. Restart the Mac and build again.")
    if "hello" not in got.lower():
        raise SystemExit(f"ocrfix: Apple Vision self-test read {got!r} for 'Hello world'; not correcting with it.")


def vision(img):
    import io
    import Vision
    from Foundation import NSData
    buf = io.BytesIO(); img.save(buf, "PNG"); b = buf.getvalue()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(b, len(b)), None)
    r = Vision.VNRecognizeTextRequest.alloc().init()
    r.setRecognitionLevel_(0); r.setRecognitionLanguages_(["nl-NL"]); r.setUsesLanguageCorrection_(False)
    ok, err = h.performRequests_error_([r], None)
    if not ok: raise VisionError(str(err.localizedDescription() if err else "no error object"))
    return " ".join(o.topCandidates_(1)[0].string() for o in (r.results() or []))


def tess(img, psm, lang, chars=None):
    """(text, confidence) of a single-word read (psm 8), or (text, -1) of a line read (psm 7); `chars` limits the
    characters tesseract may output."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name, dpi=(900, 900))
        out = subprocess.run(["tesseract", f.name, "-", "--psm", str(psm), "-l", lang, *(["-c", f"tessedit_char_whitelist={chars}"] if chars else []), "tsv"],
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


def sup_span(path, bb):
    """The x-range of raised ink (a superscript note number) at the left edge of a word box, followed left past
    the box while the raised ink goes on (the OCR box often starts inside the number); None when the word starts
    with full-height ink. Raised = ink above 0.6 of the box height and none below it."""
    x0, y0, x1, y1 = bb
    L = 60
    ink = np.array(page_image(path).crop((x0 - L, y0 - 4, x1, y1))) < 128
    mid = 4 + int(0.6 * (y1 - y0))
    raised = lambda x: ink[:mid, x].any() and not ink[mid:, x].any()
    full = lambda x: ink[mid:, x].any()
    r = L
    while r < ink.shape[1] and not full(r): r += 1
    if r == ink.shape[1] or not any(raised(x) for x in range(L - 3, r)): return None
    l, gap = L, 0
    while l > 0 and gap < 6:   # left until full-height ink or 6 blank columns
        l -= 1
        if full(l): l += 1; break
        gap = 0 if raised(l) else gap + 1
    l += gap
    while r > l and not raised(r - 1): r -= 1
    return (x0 - L + l, y0 - 4, x0 - L + r, y1) if r - l >= 4 else None


def read_sup(a):
    """(tesseract, Vision) reading of the raised ink at a word's left edge, or None if there is none."""
    path, bb, lang = a
    sp = sup_span(path, bb)
    if not sp: return None
    c = crop(path, sp, scale=4)
    return tess(c, 8, lang, "0123456789")[0], vision(c)


def glued(o, new):
    """Rule 1's new reading is the old word with one extra leading glyph that is not a digit, and the old word
    (past any digits) starts with a capital: a superscript note number read as a letter or symbol."""
    a, b = n(o), n(new)
    rest = a.lstrip("0123456789")
    return len(b) == len(a) + 1 and b[1:] == a and not b[0].isdigit() and rest[:1].isupper()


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


def ink_end(ink, w, box=None, pad=4):
    """Marks in the right end of a word: (closing quote, '.' or ',' or '', exclamation bar), or None without letters.
    Sizes are in the word's x-height (median height of letters standing on the baseline). `box` replaces the word's
    own box, `pad` is how far right of it the ink is looked at."""
    x0, y0, x1, _ = box or bbox(w); bl = round(baseline(w.getparent(), x1)); top = max(0, y0 - 4)
    lab, _ = ndimage.label(ink[top:bl + 16, x0:x1 + pad])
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


def number_marks(slots, known, reads, upto=0):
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
        if i > last and (i + off[last]) not in reads[i] and i + off[last] > upto: break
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


def list_slots(docs, words, img):
    """The mark column and the (page, bbox) of every note-list mark in reading order, on pages with three or more."""
    col = mark_column(docs, words, img)
    slots = []
    if col:
        for p, (_, d) in docs.items():
            ws = [bbox(w) for w in d.findall(f".//{NS}span[@class='ocrx_word']")]
            if not ws: continue
            med = statistics.median(b[3] - b[1] for b in ws)
            found = mark_slots(np.array(page_image(img[p])) < 128, ws, col, med)
            if len(found) >= 3: slots += [(p, b) for b in found]
    return col, slots


def fix_marks(docs, words, img, lang, ex, changes, upto=0):
    """Rule 4: number the note marks in `docs` (page -> (file, tree)) in place, appending to `changes`. `upto` is
    the number of notes counted in the body (rule 7). Returns [(page, bbox, number)]."""
    col, slots = list_slots(docs, words, img)
    nums = {}
    if slots:
        def over(w, b): return bbox(w)[0] < b[2] + 3 and b[0] - 3 < bbox(w)[2] and bbox(w)[1] < b[3] and b[1] < bbox(w)[3]
        at = []
        for p, b in slots:
            ws = [w for w in docs[p][1].findall(f".//{NS}span[@class='ocrx_word']") if over(w, b) and bbox(w)[2] < col[1] + 10]
            at.append(ws[0] if len(ws) == 1 else None)
        known = {i: int(n(w.text)) for i, w in enumerate(at) if w is not None and n(w.text or "").isdigit()}
        reads = {i: {int(x) for x in map(n, r) if x.isdigit()}
                 for i, r in enumerate(ex.map(read_mark, [(img[p], b, lang) for p, b in slots]))}
        nums = number_marks(slots, known, reads, upto)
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
    return [(slots[i][0], slots[i][1], v) for i, v in sorted(nums.items())]


# ---- rule 7: note marks in the body text ----

LINE = re.compile(r"baseline ([-\d.]+) ([-\d]+); x_size ([\d.]+); x_descenders ([\d.]+); x_ascenders ([\d.]+)")
SHAPE = (12, 16)


def shape(m):
    """A glyph mask on a fixed grid, zero mean, unit norm (for normalised correlation)."""
    a = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(SHAPE, Image.Resampling.BILINEAR)) / 255.
    a = a - a.mean()
    return a / (np.sqrt((a * a).sum()) + 1e-9)


def quote_shapes(words, img, most=300):
    """The book's own quote shapes: the first glyph of words the OCR read as opening with \u2018 (confidence 90 or
    more), averaged; the closing \u2019 is the same glyph turned 180 degrees. None when the book has too few."""
    got = []
    for p, ws in words.items():
        ink = None
        for w in ws:
            if not (w.text or "").startswith("\u2018") or conf(w) < 90 or len(got) >= most: continue
            if ink is None: ink = np.array(page_image(img[p])) < 128
            x0, y0, x1, y1 = bbox(w)
            box = ink[y0:y1, x0:x1]
            lab, _ = ndimage.label(ndimage.binary_dilation(box, np.ones((5, 1), bool)))
            lab = lab * box
            cs = [(s[1].start, i, s) for i, s in enumerate(ndimage.find_objects(lab), 1)
                  if s is not None and (lab[s] == i).sum() >= 12 and s[0].stop - s[0].start < 0.6 * (y1 - y0)]
            if cs:
                _, i, s = min(cs, key=lambda c: c[0])
                got.append(shape(lab[s] == i))
    if len(got) < 10: return None
    t = np.mean(got, axis=0)
    return np.stack([t, t[::-1, ::-1]])


def raised(a):
    """Rule 7 candidates on one page: clusters of small ink that sit raised in a text line (bottom well above the
    baseline, 0.35 to 0.9 x-height tall, no letter ink below in the x-height band) and are not a quote.
    Returns (line id, bbox, right gap in px or None at the line end)."""
    tif, lines, quotes = a
    im = np.array(page_image(tif)) < 128
    out = []
    for lid, (x0, y0, x1, y1), off, xs, desc, asc in lines:
        base = y1 + off
        xh = xs - desc - asc
        if xh < 10: continue
        x1 = min(im.shape[1] - 1, x1 + 40)   # a mark at the line end lies outside the line box
        band = im[y0:y1 + 1, x0:x1 + 1]
        # glyphs broken in print (a 2 in two pieces): label on a mask closed vertically, measure the ink itself
        lab, _ = ndimage.label(ndimage.binary_dilation(band, np.ones((5, 1), bool)))
        lab = lab * band
        comps = []
        for i, s in enumerate(ndimage.find_objects(lab), 1):
            if s is None: continue
            cy0, cy1, cx0, cx1 = y0 + s[0].start, y0 + s[0].stop, x0 + s[1].start, x0 + s[1].stop
            h = cy1 - cy0
            if (lab[s] == i).sum() < 12 or cy1 > base - 0.4 * xh or h > 0.9 * xh or h < 0.35 * xh: continue
            if im[int(base - 0.45 * xh):int(base) - 1, max(0, cx0 - 1):cx1 + 1].any(): continue
            if quotes is not None and (quotes * shape(lab[s] == i)).sum(axis=(1, 2)).max() >= 0.7: continue
            comps.append([cx0, cy0, cx1, cy1])
        cl = []
        for c in sorted(comps):   # two-digit marks are two components a few px apart
            if cl and c[0] - cl[-1][2] <= 6:
                b = cl[-1]; cl[-1] = [b[0], min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
            else:
                cl.append(c)
        for b in cl:   # the ink gap to the right, in the letter band of the line
            right = im[y0:int(base), b[2]:min(im.shape[1], b[2] + 40)].any(axis=0)
            gap = int(np.argmax(right)) if right.any() else None
            out.append((lid, tuple(b), gap))
    return out


FNUM = re.compile(r"^[(\[]?(\d{1,3})[.)\]]?$|^(\d{1,3})(?=[^\W\d])")


def footnotes(docs):
    """Footnote zones: per page, the lines under the body text that form a block of smaller print after a wider
    gap, and the note numbers that start lines there. A zone needs 3+ body lines above it, a gap of 1.3+ times the
    book's line pitch, a median x-height of at most 0.93 of the book's, and no line in it as large as body text.
    Returns {page: (zone line ids, [(number, bbox of the number word)])}; numbers that break the run of their
    neighbours (n-1 before, n+1 after) are corrected to fit them. Within a zone a number counts only as the
    first one or as the one after the number before it."""
    lines = {p: sorted(page_lines(d), key=lambda l: l[1][1]) for p, (_, d) in docs.items()}
    xs = [l[3] for ls in lines.values() for l in ls]
    if not xs: return {}
    G = statistics.median(xs)
    pitch = [b[1][1] - a[1][1] for ls in lines.values() for a, b in zip(ls, ls[1:])
             if 0 < b[1][1] - a[1][1] < 3 * G and a[3] >= 0.95 * G and b[3] >= 0.95 * G]
    if not pitch: return {}
    P = statistics.median(pitch)
    out = {}
    for p, ls in lines.items():
        best = None
        for j in range(3, len(ls)):
            gap = ls[j][1][1] - ls[j - 1][1][1]
            zone = ls[j:]
            if gap < 1.3 * P or max(l[3] for l in zone) > 1.0 * G: continue
            if statistics.median(l[3] for l in zone) > 0.93 * G: continue
            if statistics.median(l[3] for l in ls[:j]) < 0.97 * G: continue
            if best is None or gap > best[0]: best = (gap, j)
        if best is None: continue
        zone = ls[best[1]:]
        ids = {l[0] for l in zone}
        starts = []
        for l in zone:
            ln = next(e for e in docs[p][1].iter(f"{NS}span") if e.get("id") == l[0])
            w = next((e for e in ln if e.get("class") == "ocrx_word" and (e.text or "").strip()), None)
            m = FNUM.match(w.text.strip()) if w is not None else None
            v = int(m[1] or m[2]) if m else None
            # within one zone the numbers run on (a chapter restart falls between pages): a number that is not
            # the next one is a numbered item or a page reference inside a note
            if v is not None and (not starts or v == starts[-1][0] + 1): starts.append([v, bbox(w)])
        out[p] = (ids, starts)
    seq = [st for p in sorted(out) for st in out[p][1]]
    for a, b, c in zip(seq, seq[1:], seq[2:]):
        if a[0] + 2 == c[0] and b[0] != a[0] + 1: b[0] = a[0] + 1
    return {p: (ids, [(v, b) for v, b in st]) for p, (ids, st) in out.items()}


def number_page(cands, values):
    """Rule 7 on a footnote page: give the page's note numbers (ascending) to its candidates in reading order,
    each at most once and in order, maximising the summed `fit`. cands: [(reads, strong)]. Returns {index: v}."""
    m, k = len(cands), len(values)
    # dp[i][j]: best score using the first i candidates and the first j values
    dp = [[0.0] * (k + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            f = fit(values[j - 1], *cands[i - 1])
            if f is not None: best = max(best, dp[i - 1][j - 1] + f)
            dp[i][j] = best
    out, i, j = {}, m, k
    while i and j:
        f = fit(values[j - 1], *cands[i - 1])
        if f is not None and dp[i][j] == dp[i - 1][j - 1] + f: out[i - 1] = values[j - 1]; i -= 1; j -= 1
        elif dp[i][j] == dp[i - 1][j]: i -= 1
        else: j -= 1
    return out


def fit(v, read, strong):
    """How well a candidate supports note number v: 3 an engine read v, 2 a read is part of v (the 2 of a 27),
    1 nothing was read but the mark stands apart (ink gap or line end); None when it contradicts v."""
    if v in read: return 3
    if any(str(r) in str(v) for r in read): return 2
    return 1 if strong and not read else None


def number_body(read, strong, skip=2, miss=2):
    """Note numbers 1, 2, 3 ... for rule 7 candidates in reading order (index -> number): the best alignment of the
    count to the candidates, scored by `fit`, minus `miss` per number left without a candidate (at most `skip` in a
    row). The count ends on a read number. A number given on weaker evidence (fit < 3) is dropped when another
    candidate between its neighbours fits it as well."""
    m = len(read)
    best = {}   # v -> (score, i) best chain so far whose last number is v at a candidate before the current one
    dp, back = {}, {}
    for i in range(m):
        new = {}
        for v in range(1, m + 1):
            f = fit(v, read[i], strong[i])
            if f is None: continue
            opts = [(-(v - 1) * miss, None)] if v - 1 <= skip else []
            opts += [(best[u][0] - (v - u - 1) * miss, (best[u][1], u)) for u in range(max(1, v - 1 - skip), v) if u in best]
            if not opts: continue
            sc, prev = max(opts, key=lambda o: o[0])
            new[v] = (sc + f, prev)
        for v, (sc, prev) in new.items():
            dp[i, v], back[i, v] = sc, prev
            if v not in best or sc > best[v][0]: best[v] = (sc, i)
    ends = [(sc, i, v) for (i, v), sc in dp.items() if v in read[i]]
    if not ends: return {}
    _, i, v = max(ends)
    out = {}
    while True:
        out[i] = v
        if back[i, v] is None: break
        i, v = back[i, v]
    at = {v: i for i, v in out.items()}
    for i, v in list(out.items()):
        f = fit(v, read[i], strong[i])
        if f == 3: continue
        lo, hi = at.get(v - 1, -1), at.get(v + 1, m)
        if any((fit(v, read[j], strong[j]) or 0) >= f for j in range(lo + 1, hi) if j != i): del out[i]
    return out


def page_lines(d):
    out = []
    for ln in d.findall(f".//{NS}span[@class='ocr_line']"):
        m = LINE.search(ln.get("title") or "")
        if m: out.append((ln.get("id"), bbox(ln), *map(float, m.groups()[1:])))
    return out


def read_cut(a):
    path, bb, lang = a
    c = crop(path, bb)
    return tess(c, 8, lang)[0], vision(c)


def set_box(e, b):
    e.set("title", re.sub(r"bbox \d+ \d+ \d+ \d+", "bbox {} {} {} {}".format(*b), e.get("title")))


BRACE = re.compile(r"[{}]")


def fix_boxes(docs, img, ex, changes):
    """Rule 8: word boxes that run over the next word, and braces read for brackets. Returns (boxes, words) changed."""
    nb = nw = 0
    pairs = []   # a brace word over the word before it: read the two together
    for p, (_, d) in docs.items():
        for b in d.iter(f"{NS}span"):
            a = b.getprevious()
            if (b.get("class") == "ocrx_word" and BRACE.search(b.text or "") and a is not None
                    and a.get("class") == "ocrx_word" and bbox(b)[0] < bbox(a)[2]):
                pairs.append((p, a, b))
    unions = [tuple(f(x, y) for f, x, y in zip((min, min, max, max), bbox(a), bbox(b))) for _, a, b in pairs]
    for (p, a, b), u, v in zip(pairs, unions, ex.map(read_vision, [(img[p], u) for (p, _, _), u in zip(pairs, unions)])):
        v, ta = n(v or ""), n(a.text or "")
        if v in (ta, ta + n(b.text).replace("{", "(").replace("}", ")")):
            changes.append((p, *bbox(a), a.text, conf(a), v, conf(a))); changes.append((p, *bbox(b), b.text, conf(b), "", 0))
            set_word(a, v, conf(a)); set_box(a, u); a.tail = b.tail; b.getparent().remove(b); nw += 1
    for p, (_, d) in docs.items():
        ws = sorted((w for w in d.iter(f"{NS}span") if w.get("class") == "ocrx_word"), key=lambda w: bbox(w)[0])
        box = [bbox(w) for w in ws]
        x0s = [b[0] for b in box]
        ink = None
        for k, (a, A) in enumerate(zip(ws, box)):
            # the leftmost later word on the same printed line that starts inside this box
            m = next((m for m in range(k + 1, bisect.bisect_left(x0s, A[2])) if box[m][0] > A[0]
                      and min(A[3], box[m][3]) - max(A[1], box[m][1]) > 0.3 * min(A[3] - A[1], box[m][3] - box[m][1])), None)
            if m is None: continue
            b, B = ws[m], box[m]
            if ink is None: ink = np.array(page_image(img[p])) < 128
            y0, y1 = max(A[1], B[1]), min(A[3], B[3])
            if A[2] - B[0] < 0.5 * (B[2] - B[0]):
                # a small overlap: the words interlock (a hook over or under the next glyph) or one box starts on
                # the other word's last glyph, so neither box can be trimmed to its own ink alone. The word space
                # is the widest run of blank columns near the overlap in the middle band of the line (no ascenders,
                # descenders or hooks there); the boxes end and start at its edges.
                h = y1 - y0
                lo, hi = max(A[0] + 1, B[0] - h // 3), min(B[2] - 1, A[2] + h // 3)
                blank = ~ink[y0 + h // 3:y1 - h // 4, lo:hi].any(axis=0)
                runs, s0 = [], None
                for c, e in enumerate([*blank, False]):
                    if e and s0 is None: s0 = c
                    elif not e and s0 is not None: runs.append((c - s0, s0, c)); s0 = None
                if not runs or max(runs)[0] < 3: continue
                _, r0, r1 = max(runs)
                if (lo + r0, lo + r1) != (A[2], B[0]):
                    changes.append((p, *A, a.text, conf(a), a.text, conf(a))); set_box(a, (A[0], A[1], lo + r0, A[3]))
                    changes.append((p, *B, b.text, conf(b), b.text, conf(b))); set_box(b, (lo + r1, B[1], B[2], B[3]))
                    box[m] = (lo + r1, *B[1:]); nb += 1
                continue
            cols = np.flatnonzero(ink[A[1]:A[3], A[0]:B[0]].any(axis=0))
            if not len(cols): continue
            x1 = A[0] + int(cols[-1]) + 1
            if x1 >= A[2]: continue
            changes.append((p, *A, a.text, conf(a), a.text, conf(a))); set_box(a, (A[0], A[1], x1, A[3])); nb += 1
    return nb, nw


def fix_body_marks(docs, words, img, lang, ex, changes, pages, fn=None):
    """Rule 7: find, number and write the note marks in the body text of `pages`. With footnote zones `fn`
    (footnotes()), only pages with footnote numbers are searched, above their zone, and each page's marks get that
    page's numbers; else one count 1, 2, 3 ... runs through the book. Returns [(page, bbox, number)]."""
    q = quote_shapes(words, img)
    if fn is not None:
        pages = [p for p in pages if p in fn and fn[p][1]]
    found = [(p, *c) for p, cs in zip(pages, ex.map(raised, [(img[p], [l for l in page_lines(docs[p][1])
                                                                        if fn is None or l[0] not in fn[p][0]], q)
                                                            for p in pages]))
             for c in cs]
    digits = lambda s: re.sub(r"\D", "", s or "")
    reads = [{int(x) for x in map(digits, r) if x and len(x) <= 3}
             for r in ex.map(read_mark, [(img[p], b, lang) for p, _, b, _ in found], chunksize=4)]
    strong = [g is None or g >= 6 for *_, g in found]
    if fn is None:
        nums = number_body(reads, strong)
    else:
        nums = {}
        for p in pages:
            idx = [i for i, f in enumerate(found) if f[0] == p]
            got = number_page([(reads[i], strong[i]) for i in idx], sorted({v for v, _ in fn[p][1]}))
            nums.update({idx[i]: v for i, v in got.items()})
    todo = []   # (page, line, mark bbox, number, base word, words read as the mark itself)
    for i, v in sorted(nums.items()):
        p, lid, b, _ = found[i]
        ln = next(l for l in docs[p][1].iter(f"{NS}span") if l.get("id") == lid)
        ws = [w for w in ln if w.get("class") == "ocrx_word"]
        junk = [w for w in ws if bbox(w)[0] >= b[0] - 3 and bbox(w)[2] <= b[2] + 4]
        before = [w for w in ws if w not in junk and bbox(w)[0] < b[0]]
        todo.append((p, ln, b, v, max(before, key=lambda w: bbox(w)[0]) if before else None, junk))
    # a word box that covers the mark holds its ink in the text: read the word again up to the mark
    cut = [(k, (img[t[0]], (*bbox(t[4])[:2], t[2][0], bbox(t[4])[3]), lang)) for k, t in enumerate(todo)
           if t[4] is not None and bbox(t[4])[2] > t[2][0] + 1]
    cuts = dict(zip((k for k, _ in cut), ex.map(read_cut, [a for _, a in cut])))
    fallback, ink = 0, {}
    for k, (p, ln, b, v, w, junk) in enumerate(todo):
        for j in junk:
            changes.append((p, *bbox(j), j.text, conf(j), "", 0))
            prev = j.getprevious()
            if prev is not None: prev.tail = j.tail
            else: ln.text = (ln.text or "") + (j.tail or "")
            ln.remove(j)
        if w is None:
            e = etree.Element(f"{NS}span", {"class": "ocrx_word", "id": f"{ln.get('id')}_mark{b[0]}",
                                            "title": f"bbox {b[0]} {b[1]} {b[2]} {b[3]}; x_wconf 90"})
            e.text, e.tail = str(v), " "
            ln.insert(0, e)
            changes.append((p, *b, "", 0, str(v), 90))
            continue
        o = w.text or ""
        core = o
        if k in cuts:
            t, vi = (x.strip() for x in cuts[k])
            pre = [x for x in (t, vi) if x and len(n(x)) < len(n(o)) and n(o).startswith(n(x))]
            stem = lambda x: re.sub(r"\W+$", "", n(x))
            if t and n(t) == n(vi): core = t
            elif pre: core = o[:len(max(pre, key=len))]   # the read stops where the mark starts: keep the OCR's letters
            elif stem(t) and stem(t) == stem(vi): core = t   # same letters, the end is taken from the ink below
            else: fallback += 1; print(f"  p{p} {o!r}: cut reads {t!r} / {vi!r}, kept", file=sys.stderr)
            # a closing quote before the mark, with a period or comma tucked under it (rule 6's ink reading)
            if ink.get(p) is None: ink[p] = np.array(page_image(img[p])) < 128
            e = ink_end(ink[p], w, (*bbox(w)[:2], b[0], bbox(w)[3]), pad=0)
            if e and e[0]: core = quote_end(core, e) or core
        ob = bbox(w)
        changes.append((p, *ob, o, conf(w), core + str(v), conf(w)))
        set_word(w, core + str(v), conf(w))
        set_box(w, (ob[0], min(ob[1], b[1]), max(ob[2], b[2]), max(ob[3], b[3])))
    print(f"ocrfix: {len(found)} raised marks in the body, {len(nums)} numbered as notes"
          f" ({len(cuts)} word ends re-read, {fallback} kept as read)", file=sys.stderr, flush=True)
    return [(found[i][0], found[i][2], v) for i, v in sorted(nums.items())]


def correct(wd, tifs, lang="nld", jobs=None):
    """Correct every NNNNNN_ocr_hocr.hocr in `wd` in place; page N was made from tifs[N-1] (TESSDATA_PREFIX must
    name the traineddata of the first phase). Writes wd/changes.tsv (page x0 y0 x1 y1 old oldconf new newconf;
    old '' = inserted word) and returns the number of changes."""
    wd = Path(wd)
    vision_selftest()
    docs = {int(f.name[:6]): (f, etree.parse(str(f))) for f in sorted(wd.glob("*_ocr_hocr.hocr"))}
    img = {p: str(tifs[p - 1]) for p in docs}
    words = {p: d.findall(f".//{NS}span[@class='ocrx_word']") for p, (_, d) in docs.items()}
    changes = []
    ex = ProcessPoolExecutor(jobs or os.cpu_count())

    # 1. re-read low-confidence words
    low = [(p, w) for p in docs for w in words[p] if conf(w) < THRESH]
    sup = []
    print(f"ocrfix: re-reading {len(low)} words under confidence {THRESH}", file=sys.stderr, flush=True)
    for k, ((p, w), (t, tc, v)) in enumerate(zip(low, ex.map(read_word, [(img[p], bbox(w), lang) for p, w in low],
                                                              chunksize=16)), 1):
        if w.getparent() is None: continue   # dropped above as a duplicate
        o, oc = w.text or "", conf(w)
        new = choose(o, oc, t, tc, v)
        if new and glued(o, new): sup.append((p, w, new)); continue
        if new:
            changes.append((p, *bbox(w), o, oc, new, max(tc, 0))); set_word(w, new, max(tc, 0))
            nx = w.getnext()   # the same ink read twice: tesseract also gave the tail its own, overlapping box
            if (nx is not None and nx.get("class") == "ocrx_word" and bbox(nx)[0] < bbox(w)[2] and n(nx.text or "")
                    and n(new).endswith(n(nx.text)) and not n(o).endswith(n(nx.text))):
                changes.append((p, *bbox(nx), nx.text, conf(nx), "", 0))
                w.tail = nx.tail; w.getparent().remove(nx)
        if k % 500 == 0: print(f"  {k}/{len(low)}", file=sys.stderr, flush=True)
    # a superscript note number glued to its word and read as a letter ("⁵Marx," -> "SMarx,"): read the raised ink
    # alone. Both engines give the same digits: they replace the glyph. A quote mark keeps the new reading. Anything
    # else keeps the old word (tiny superscripts read right on both engines in only a few cases: Roberts 3 of 34)
    k = 0
    for (p, w, new), r in zip(sup, ex.map(read_sup, [(img[p], bbox(w), lang) for p, w, _ in sup])):
        o, oc = w.text or "", conf(w)
        if r is None: continue
        t, v = n(r[0]), re.sub(r"\D", "", n(r[1]))
        if t.isdigit() and t == v: new = t + n(o).lstrip("0123456789"); k += 1
        elif not (t[:1] in QUOTES and n(r[1])[:1] in QUOTES + ("",)): continue
        changes.append((p, *bbox(w), o, oc, new, oc)); set_word(w, new, oc)
    print(f"ocrfix: {len(sup)} words with a glued leading glyph, {k} read as superscript numbers", file=sys.stderr, flush=True)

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

    # 7. note marks in the body (before 6: a closing quote's ink check must not see the mark)
    fn = footnotes(docs)
    nfn = sum(len(st) for _, st in fn.values())
    if sum(1 for _, st in fn.values() if st) < 5: fn = None   # a few stray zones do not make a footnote book
    print(f"ocrfix: {'footnotes' if fn else 'endnotes'} ({nfn} numbered footnote lines)", file=sys.stderr, flush=True)
    lp = set() if fn else {p for p, _ in list_slots(docs, words, img)[1]}
    body = [p for p in docs if words[p] and p not in lp]
    marks = fix_body_marks(docs, words, img, lang, ex, changes, body, fn)
    vals = sorted(v for *_, v in marks)
    upto = vals[-1] if vals and vals == list(range(1, len(vals) + 1)) else 0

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
    # rule 4 numbers an endnote list; footnotes keep the numbers the OCR read at their line starts
    notes = [(p, b, v) for p in sorted(fn) for v, b in fn[p][1]] if fn else fix_marks(docs, words, img, lang, ex, changes, upto)

    # 8. word boxes over the next word (last: every word is in place)
    nb, nw = fix_boxes(docs, img, ex, changes)
    print(f"ocrfix: {nb} word boxes trimmed to their ink, {nw} words fixed (braces, read twice)", file=sys.stderr, flush=True)
    ex.shutdown()
    with open(wd / "notes.tsv", "w", encoding="utf-8") as fh:   # for the link step (bookscan/links.py)
        fh.write("kind\tnumber\tpage\tx0\ty0\tx1\ty1\n")
        for kind, rows in (("mark", marks), ("note", notes)):
            for p, b, v in rows: fh.write(f"{kind}\t{v}\t{p}\t" + "\t".join(map(str, b)) + "\n")

    for p in {c[0] for c in changes}:
        f, d = docs[p]
        d.write(str(f), xml_declaration=True, encoding="UTF-8")
    with open(wd / "changes.tsv", "w", encoding="utf-8") as fh:
        for c in changes: fh.write("\t".join(map(str, c)) + "\n")
    print(f"ocrfix: {len(changes)} words changed or inserted (list: {wd / 'changes.tsv'})", file=sys.stderr)
    return len(changes)


if __name__ == "__main__":   # ocrfix.py <work-dir> <tif-dir> [lang]
    correct(sys.argv[1], sorted(Path(sys.argv[2]).glob("*.tif")), *sys.argv[3:4])

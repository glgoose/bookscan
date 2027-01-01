"""Link annotations and reader settings in the finished PDF, so it works in any reader without auto-linking.

  - note links: each body note mark links to its note in the list, each note number links back to its mark.
    Positions come from build/hocr/notes.tsv (ocrfix rules 7 and 4), in image pixels.
  - URL links, two sources. (1) The recipe's [[url]] entries (page = printed page number, uri = the URL as printed),
    for a URL the OCR misread: the build finds the run of text-layer words that best matches it and stops when an
    entry has no good match. (2) Every other URL-like word in the text layer, joined with its continuation when the
    URL breaks over a line (the next line starts with - . / _ ? = & # % ~, or this one ends in - / _), stripped of
    surrounding punctuation and of its #fragment (the check cannot see a misread in it): linked when a GET answers below 400 after redirects. OCR errors inside a URL (é for
    nothing, c for c in lccn) give a 404 or no host, so a misread is not linked; it is listed with "add a [[url]]
    entry" and the build goes on. Answers are cached in build/urls.json, so a rebuild makes no requests; delete it
    to check again. One link per line in both cases (PDFium hit-tests /Rect, so one box over two lines would also
    catch the text beside the URL).
  - contents links: each line of a printed contents page links to the outline entry it names (same /Dest as the
    outline, from toc.tsv), matched by its printed page number and title. The build stops on a numbered line there
    that names no entry (recipe [pdf] contents = { "line" = 63 } states its page, 0 = not in the scan), unless the outline is the automatic one from type size (headings.py), which has chapters
    only.
  - reader settings: open with the outline shown, the title (not the file name) in the window bar, and the build
    (bookscan commit, ocrfix VERSION) in xmp:CreatorTool.

Every link has /F 4 (print: PDF/A requires it), no border, /Dest [page /XYZ 0 top null] with a real null, and a
/Contents text in the book's language that says where it goes (PDF/UA 7.18.5: a screen reader reads it out)."""
import difflib, re, subprocess, sys, time
from pathlib import Path

import pikepdf
import pymupdf
from pikepdf import Array, Dictionary, Name

from .labels import roman_value

URLISH = re.compile(r"^\W*(https?:|www\.|doi:|doi\.org|10\.\d{4,9}/)", re.I)
PAD = 1.5   # a note mark is about 2 pt wide: pad the hit area
# /Contents per link kind, by the document's /Lang (ISO 639-1); other languages get English
SAY = {"nl": ("Naar noot {}", "Terug naar notenteken {}", "Naar {}", "Naar pagina {}"),
       "en": ("To note {}", "Back to note mark {}", "To {}", "To page {}"),
       "de": ("Zu Anmerkung {}", "Zurück zum Anmerkungszeichen {}", "Zu {}", "Zu Seite {}"),
       "fr": ("Vers la note {}", "Retour à l'appel de note {}", "Vers {}", "Vers la page {}")}
LOCATOR = re.compile(r"^(\d{1,4})(?:[-–]\d{1,4})?[,;.]?$")   # an index page reference: 81, 81-86, 166,
INDEX_SHARE = 0.6   # share of an index page's lines that end in a locator (contents pages too; body pages <= 0.15,
                    # endnote pages <= 0.45 in the test books)


def squash(s):
    return re.sub(r"\s+", "", s).lower()


def find_url(words, uri):
    """(ratio, first, last) of the run of words (pymupdf word tuples, reading order) that best matches `uri`."""
    want = {squash(uri), squash(re.sub(r"^https?://", "", uri))}
    best = (0, 0, 0)
    for i, w in enumerate(words):
        s = ""
        for j in range(i, min(len(words), i + 12)):
            s += squash(words[j][4])
            r = max(difflib.SequenceMatcher(None, s, t, autojunk=False).ratio() for t in want)
            if r > best[0]: best = (r, i, j)
            if len(s) > max(map(len, want)) + 8: break
    return best


def url_candidates(ws):
    """[(first, last, url)] for the URL-like words of one page (pymupdf word tuples), a line-broken URL joined."""
    out = []
    for k, w in enumerate(ws):
        if not URLISH.match(w[4]): continue
        t, j = w[4], k
        while (j + 1 < len(ws) and ws[j + 1][5:7] != ws[j][5:7]
               and (re.match(r"[-./_?=&#%~]", ws[j + 1][4]) or re.search(r"[-/_]$", t))):
            j += 1; t += ws[j][4]
        t = re.sub(r"^[\W]+|[)\]>\"'”’,;:.]+$", "", t).split("#")[0]   # a fragment never reaches the server
        if re.match(r"(?i)doi:", t): t = "https://doi.org/" + t[4:].lstrip()
        elif re.match(r"10\.\d", t): t = "https://doi.org/" + t
        elif re.match(r"(?i)www\.|doi\.org", t): t = "https://" + t
        out.append((k, j, t))
    return out


def check_urls(urls, cache_file):
    """{url: HTTP status after redirects, 0 for no answer}, from cache_file where known, the rest fetched side by
    side (independent hosts; polite_http throttles per host) and added to the cache."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    cache = json.loads(cache_file.read_text()) if cache_file.is_file() else {}
    todo = sorted(set(urls) - set(cache))
    def status(u):
        from . import polite_http
        try: return polite_http.get(u, retries=1, timeout=20, max_wait=10).status_code
        except Exception as e: return getattr(getattr(e, "response", None), "status_code", 0) or 0
    if todo:
        with ThreadPoolExecutor(8) as ex: cache.update(zip(todo, ex.map(status, todo)))
        cache_file.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache


def line_rects(words):
    """One rect per printed line over these words (x0, y0, x1, y1, top-left origin, points). Grouped by height, not
    by the text layer's line numbers: tesseract can split one printed line in two (a long URL)."""
    rects = []
    for w in words:
        r = next((r for r in rects if min(r[3], w[3]) - max(r[1], w[1]) > 0.5 * (w[3] - w[1])), None)
        if r is None: rects.append(list(w[:4]))
        else: r[:] = [min(r[0], w[0]), min(r[1], w[1]), max(r[2], w[2]), max(r[3], w[3])]
    return rects


def outline(pdf):
    """[(title, page index, /Dest array)] of every outline entry, any depth."""
    index = {pg.obj.objgen: i for i, pg in enumerate(pdf.pages)}
    out = []
    def walk(it):
        while it is not None:
            d = it.get("/Dest") or (it.A.get("/D") if "/A" in it else None)
            if isinstance(d, Array) and len(d) and d[0].objgen in index:
                out.append((str(it.Title), index[d[0].objgen], d))
            if "/First" in it: walk(it.First)
            it = it.get("/Next")
    if "/Outlines" in pdf.Root and "/First" in pdf.Root.Outlines: walk(pdf.Root.Outlines.First)
    return out


def text_lines(words):
    """[(rect, [words])] per printed line: words grouped by height, left to right."""
    lines = []
    for w in sorted(words, key=lambda w: w[0]):
        ln = next((l for l in lines if min(l[0][3], w[3]) - max(l[0][1], w[1]) > 0.5 * min(w[3] - w[1], l[0][3] - l[0][1])), None)
        if ln is None: lines.append([list(w[:4]), [w]])
        else:
            r = ln[0]; r[:] = [min(r[0], w[0]), min(r[1], w[1]), max(r[2], w[2]), max(r[3], w[3])]; ln[1].append(w)
    return lines


def covers(title, text):
    """Share of the outline title (numbering and 'Inleiding:' prefixes dropped) found in order in the line text."""
    t = squash(re.sub(r"^(\d+(\.\d+)*\.?\s+|[^:]{1,20}:\s+)", "", title))
    m = difflib.SequenceMatcher(None, t, squash(text), autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) / max(1, len(t))


def covers_tail(title, text):
    """A contents entry printed on two lines: the number sits on the second one, which holds only the tail of the
    title. Same share as `covers`, for the last words of the title as many as the line has (8+ letters, or a short
    line would match any title)."""
    n = len([w for w in text.split() if re.search(r"\w", w)])   # a stray ")" is not a word
    tail = " ".join(title.split()[-n:]) if n else ""
    return covers(tail, text) if len(squash(tail)) >= 8 else 0


def toc_lines(fz, entries, labels, stated=None):
    """Printed contents pages: [(page, rect, dest)] for each line that ends in the printed page number of an
    outline entry and names it, plus the numbered lines that match none (the build stops on those). A page counts
    as a contents page when at least 3 of its lines match; there a line without a number is matched on its title.
    stated (recipe [pdf] contents): {line text as reported: printed page of its entry, or 0 when that page is not in
    the scan}, for lines the OCR garbled or that lead outside the scan."""
    stated = stated or {}
    by_label = {}
    for title, p, d in entries: by_label.setdefault(labels[p], []).append((title, d))
    hits, missed = [], []
    for p in range(len(fz)):
        found, numbered, bare, lost = [], [], [], []
        for rect, ws in text_lines(fz[p].get_text("words", sort=False)):
            n = re.fullmatch(r"\d{1,4}", ws[-1][4]) or (roman_value(ws[-1][4]) and re.fullmatch(r"[ivxlc]+", ws[-1][4]))
            if not n: bare.append((rect, " ".join(w[4] for w in ws)))
            if not n or len(ws) < 2: continue
            text = " ".join(w[4] for w in ws[:-1])
            numbered.append(text); lost.append((rect, text))
            best = max(((max(covers(t, text), covers_tail(t, text)), d) for t, d in by_label.get(n[0], [])),
                       default=(0, None), key=lambda x: x[0])
            if stated.get(text) and (to := by_label.get(str(stated[text]))): best = (1, to[0][1])
            if best[0] >= 0.8: found.append((p, rect, best[1], text))
        if len(found) >= 3:
            # a line whose page number the OCR dropped: matched on its title alone, only
            # against entries no numbered line took, and only when it names nearly all of a title of 8+ letters
            used = {id(f[2]) for f in found}
            free = [(t, d) for t, _, d in entries if id(d) not in used and len(squash(t)) >= 8]
            # also a line whose number was read wrong (a small scan): the title must then carry it
            taken = {f[3] for f in found}
            for rect, text in bare + [(rc, t) for rc, t in lost if t not in taken]:
                best = max(((covers(t, text), t, d) for t, d in free), default=(0, "", None), key=lambda x: x[0])
                if best[0] >= 0.9:
                    found.append((p, rect, best[2], text))
                    free = [x for x in free if x[1] is not best[2]]
            hits += found
            done = {f[3] for f in found}
            missed += [f"page {labels[p]}: contents line {t!r} has no outline entry" for t in numbered
                       if t not in done and stated.get(t) != 0]
    return hits, missed


def provenance():
    from ocrfix import VERSION
    repo = Path(__file__).resolve().parent.parent
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    if git("status", "--porcelain", "--untracked-files=no"): rev += "-dirty"
    return f"bookscan {rev} (ocrfix {VERSION})"


def index_words(fz, labels):
    """Index pages: [(page, rect, label)] for each locator word, and the locators that name no page in the scan.
    An index page lies in the last third of the book and has at least INDEX_SHARE of its 4+ lines ending in a
    locator. Every locator word there links (a two-column index read as one line has locators mid-line); a line
    on the page's top or bottom row that holds the page's own folio is the running head or foot and is skipped."""
    hits, missing = [], []
    for p in range(len(fz) * 2 // 3, len(fz)):
        ls = text_lines(fz[p].get_text("words", sort=False))
        if len(ls) < 4 or sum(bool(LOCATOR.match(ws[-1][4])) for _, ws in ls) < INDEX_SHARE * len(ls): continue
        ends = {id(min(ls, key=lambda l: l[0][1])), id(max(ls, key=lambda l: l[0][3]))}
        for ln in ls:
            if id(ln) in ends and any(w[4].strip(".,") == labels[p] for w in ln[1]): continue
            for w in ln[1]:
                if not (m := LOCATOR.match(w[4])): continue
                if m[1] in labels: hits.append((p, w[:4], m[1]))
                else: missing.append(f"{m[1]} (index p{labels[p]})")
    return hits, missing


def add_links(src, dst, notes_tsv, urls, labels, toc_auto=False, contents=None):
    """Write `src` with the links and settings to `dst`; returns counts. Stops the build on an unmatched recipe URL."""
    t0 = time.time()
    fz = pymupdf.open(src)
    pdf = pikepdf.open(src)
    H = [float(pg.mediabox[3]) for pg in pdf.pages]

    say = SAY.get(str(pdf.Root.get("/Lang", "en"))[:2], SAY["en"])

    def annot(p, r, action, text):   # p 0-based, r in points with a top-left origin
        d = Dictionary(Type=Name.Annot, Subtype=Name.Link, F=4, Border=Array([0, 0, 0]),
                       Rect=Array([r[0], H[p] - r[3], r[2], H[p] - r[1]]), Contents=pikepdf.String(text), **action)
        pg = pdf.pages[p]
        if "/Annots" not in pg.obj: pg.obj.Annots = Array()
        pg.obj.Annots.append(pdf.make_indirect(d))

    def dest(p, r):   # to the line, a little above it
        return dict(Dest=Array([pdf.pages[p].obj, Name.XYZ, 0, H[p] - r[1] + 12, None]))

    # note links, both ways
    marks, notes = [], []   # (number, page, bbox); numbers can restart (footnotes per chapter)
    if Path(notes_tsv).is_file():
        for row in Path(notes_tsv).read_text().splitlines()[1:]:
            kind, v, p, *b = row.split("\t")
            (marks if kind == "mark" else notes).append((int(v), int(p) - 1, [int(x) for x in b]))
    else:
        print(f"links: no {notes_tsv} (OCR from before ocrfix 5), no note links", file=sys.stderr)
    px = {}   # page -> points per image pixel, from the hOCR page box
    hocr = Path(notes_tsv).parent
    def scale(p):
        if p not in px:
            m = re.search(r"class=['\"]ocr_page['\"][^>]*bbox 0 0 (\d+) (\d+)", (hocr / f"{p + 1:06d}_ocr_hocr.hocr").read_text())
            px[p] = float(pdf.pages[p].mediabox[2]) / int(m[1])
        return px[p]
    # a mark's note: the first one not yet taken with its number, on its own page or after it (a footnote on the
    # same page, an endnote further on)
    marks.sort(key=lambda m: (m[1], m[2][1], m[2][0])); notes.sort(key=lambda m: (m[1], m[2][1], m[2][0]))
    taken, both = set(), []
    for v, mp, mb in marks:
        k = next((k for k, (u, np_, _) in enumerate(notes) if u == v and np_ >= mp and k not in taken), None)
        if k is not None: taken.add(k); both.append((v, mp, mb, *notes[k][1:]))
    for v, mp, mb, np_, nb in both:
        mr = [c * scale(mp) for c in mb]; nr = [c * scale(np_) for c in nb]
        annot(mp, [mr[0] - PAD, mr[1] - PAD, mr[2] + PAD, mr[3] + PAD], dest(np_, nr), say[0].format(v))
        annot(np_, [nr[0] - PAD, nr[1] - PAD, nr[2] + PAD, nr[3] + PAD], dest(mp, mr), say[1].format(v))
    paired = {(v, mp) for v, mp, *_ in both}
    lone = ([f"mark {v} p{labels[p]}" for v, p, _ in marks if (v, p) not in paired]
            + [f"note {v} p{labels[notes[k][1]]}" for k, (v, _, _) in enumerate(notes) if k not in taken])

    # URL links from the recipe
    words = {}
    covered, bad = set(), []
    nurl = 0
    for u in urls:
        if str(u["page"]) not in labels:
            bad.append(f"page {u['page']}: no such printed page for {u['uri']}"); continue
        p = labels.index(str(u["page"]))
        if p not in words: words[p] = fz[p].get_text("words", sort=False)
        r, i, j = find_url(words[p], u["uri"])
        if r < 0.85:
            bad.append(f"page {u['page']}: {u['uri']} (best match {r:.2f}: "
                       f"{' '.join(w[4] for w in words[p][i:j + 1])!r})")
            continue
        covered |= {(p, k) for k in range(i, j + 1)}
        for rect in line_rects(words[p][i:j + 1]):
            annot(p, rect, dict(A=Dictionary(S=Name.URI, URI=pikepdf.String(u["uri"]))), u["uri"])
            nurl += 1
    found = []   # URL-like words in the text layer that no recipe entry covers
    for p in range(len(fz)):
        if p not in words: words[p] = fz[p].get_text("words", sort=False)
        found += [(p, i, j, t) for i, j, t in url_candidates(words[p]) if (p, i) not in covered]
    st = check_urls([t for *_, t in found], Path(notes_tsv).parent.parent / "urls.json") if found else {}
    unchecked = []
    for p, i, j, t in found:
        if 0 < st[t] < 400:
            for rect in line_rects(words[p][i:j + 1]):
                annot(p, rect, dict(A=Dictionary(S=Name.URI, URI=pikepdf.String(t))), t)
                nurl += 1
        else:
            unchecked.append(f"page {labels[p]}: {t} ({st[t] or 'no answer'})")
    if unchecked:
        print("links: URLs in the text that do not answer, not linked (an OCR misread? add a [[url]] entry with the"
              " printed URL):\n  " + "\n  ".join(unchecked), file=sys.stderr)
    # printed contents pages -> the outline's own targets
    entries = outline(pdf)
    hits, missed = toc_lines(fz, entries, labels, contents)
    titles = {id(d): t for t, _, d in entries}   # same list as toc_lines got, so the ids match
    for p, r, d, text in hits:
        annot(p, [r[0] - PAD, r[1] - PAD, r[2] + PAD, r[3] + PAD], dict(Dest=d), say[2].format(titles.get(id(d), text)))
    if toc_auto and missed:   # the type-size outline has chapters only: section lines have no entry yet
        print(f"links: {len(missed)} contents lines without an entry in the automatic outline (write toc.tsv to add"
              " them)", file=sys.stderr)
    else:
        bad += missed
    # index locators -> the top of the printed page they name
    idx, gone = index_words(fz, labels)
    for p, r, lab in idx:
        q = labels.index(lab)
        annot(p, [r[0] - PAD, r[1] - PAD, r[2] + PAD, r[3] + PAD],
              dict(Dest=Array([pdf.pages[q].obj, Name.XYZ, 0, H[q], None])), say[3].format(lab))
    if bad:
        print("links: not linked:\n  " + "\n  ".join(bad), file=sys.stderr)
        sys.exit(1)

    # reader settings and provenance
    if "/Outlines" in pdf.Root: pdf.Root.PageMode = Name.UseOutlines
    pdf.Root.ViewerPreferences = Dictionary(DisplayDocTitle=True)
    tool = provenance()
    with pdf.open_metadata(set_pikepdf_as_editor=False) as m:
        m["xmp:CreatorTool"] = tool
    pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    print(f"links: {len(both)} notes linked both ways, {nurl} URL links ({len(urls)} from the recipe, {len(found) - len(unchecked)} from the text), "
          f"{len(hits)} contents lines on pages {sorted({labels[p] for p, *_ in hits}, key=lambda t: labels.index(t))}, "
          f"{len(idx)} index locators on {len({p for p, *_ in idx})} pages"
          + (f" ({len(gone)} name a page not in the scan: {', '.join(gone[:8])}{' ...' if len(gone) > 8 else ''})" if gone else "")
          + f", {tool}, "
          f"{time.time() - t0:.1f}s" + (f"; {len(lone)} marks or notes without a partner: {', '.join(lone[:12])}"
                                     + (" ..." if len(lone) > 12 else "") if lone else ""), file=sys.stderr)
    return len(both), nurl

"""Link annotations and reader settings in the finished PDF, so it works in any reader without auto-linking.

  - note links: each body note mark links to its note in the list, each note number links back to its mark.
    Positions come from build/hocr/notes.tsv (ocrfix rules 7 and 4), in image pixels.
  - URL links: the recipe's [[url]] entries (page = printed page number, uri = the URL as printed). The text layer
    has OCR errors inside URLs (spaces, pdt, i for 1), so the URI is read from the page by a person and the build
    only finds where it stands: the run of text-layer words that best matches it, one link per line (PDFium
    hit-tests /Rect, so one box over two lines would also catch the text beside the URL). The build stops when a
    URL-like word in the text layer has no entry, or an entry has no good match.
  - contents links: each line of a printed contents page links to the outline entry it names (same /Dest as the
    outline, from toc.tsv), matched by its printed page number and title. The build stops on a numbered line there
    that names no entry.
  - reader settings: open with the outline shown, the title (not the file name) in the window bar, and the build
    (bookscan commit, ocrfix VERSION) in xmp:CreatorTool.

Every link has /F 4 (print: PDF/A requires it), no border, /Dest [page /XYZ 0 top null] with a real null, and a
/Contents text in the book's language that says where it goes (PDF/UA 7.18.5: a screen reader reads it out)."""
import difflib, re, subprocess, sys, time
from pathlib import Path

import pikepdf
import pymupdf
from pikepdf import Array, Dictionary, Name

URLISH = re.compile(r"^\W*(https?:|www\.|doi:|doi\.org|10\.\d{4,9}/)", re.I)
PAD = 1.5   # a note mark is about 2 pt wide: pad the hit area
# /Contents per link kind, by the document's /Lang (ISO 639-1); other languages get English
SAY = {"nl": ("Naar noot {}", "Terug naar notenteken {}", "Naar {}"),
       "en": ("To note {}", "Back to note mark {}", "To {}"),
       "de": ("Zu Anmerkung {}", "Zurück zum Anmerkungszeichen {}", "Zu {}"),
       "fr": ("Vers la note {}", "Retour à l'appel de note {}", "Vers {}")}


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


def toc_lines(fz, entries, label_start):
    """Printed contents pages: [(page, rect, dest)] for each line that ends in the printed page number of an
    outline entry and names it, plus the numbered lines that match none (the build stops on those). A page counts
    as a contents page when at least 3 of its lines match; there a line without a number is matched on its title."""
    by_label = {}
    for title, p, d in entries: by_label.setdefault(p + label_start, []).append((title, d))
    hits, missed = [], []
    for p in range(len(fz)):
        found, numbered, bare = [], [], []
        for rect, ws in text_lines(fz[p].get_text("words", sort=False)):
            n = re.fullmatch(r"\d{1,4}", ws[-1][4])
            if not n: bare.append((rect, " ".join(w[4] for w in ws)))
            if not n or len(ws) < 2: continue
            text = " ".join(w[4] for w in ws[:-1])
            numbered.append(text)
            best = max(((covers(t, text), d) for t, d in by_label.get(int(n[0]), [])), default=(0, None), key=lambda x: x[0])
            if best[0] >= 0.8: found.append((p, rect, best[1], text))
        if len(found) >= 3:
            # a line whose page number the OCR dropped: matched on its title alone, only
            # against entries no numbered line took, and only when it names nearly all of a title of 8+ letters
            used = {id(f[2]) for f in found}
            free = [(t, d) for t, _, d in entries if id(d) not in used and len(squash(t)) >= 8]
            for rect, text in bare:
                best = max(((covers(t, text), t, d) for t, d in free), default=(0, "", None), key=lambda x: x[0])
                if best[0] >= 0.9:
                    found.append((p, rect, best[2], text))
                    free = [x for x in free if x[1] is not best[2]]
            hits += found
            done = {f[3] for f in found}
            missed += [f"page {p + label_start}: contents line {t!r} has no outline entry" for t in numbered if t not in done]
    return hits, missed


def provenance():
    from .ocrfix import VERSION
    repo = Path(__file__).resolve().parent.parent
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    if git("status", "--porcelain", "--untracked-files=no"): rev += "-dirty"
    return f"bookscan {rev} (ocrfix {VERSION})"


def add_links(src, dst, notes_tsv, urls, label_start):
    """Write `src` with the links and settings to `dst`; returns counts. Stops the build on an unmatched URL."""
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
    marks, notes = {}, {}
    if Path(notes_tsv).is_file():
        for row in Path(notes_tsv).read_text().splitlines()[1:]:
            kind, v, p, *b = row.split("\t")
            p = int(p) - 1
            (marks if kind == "mark" else notes)[int(v)] = (p, [int(x) for x in b])
    else:
        print(f"links: no {notes_tsv} (OCR from before ocrfix 5), no note links", file=sys.stderr)
    px = {}   # page -> points per image pixel, from the hOCR page box
    hocr = Path(notes_tsv).parent
    def scale(p):
        if p not in px:
            m = re.search(r"class=['\"]ocr_page['\"][^>]*bbox 0 0 (\d+) (\d+)", (hocr / f"{p + 1:06d}_ocr_hocr.hocr").read_text())
            px[p] = float(pdf.pages[p].mediabox[2]) / int(m[1])
        return px[p]
    both = sorted(set(marks) & set(notes))
    for v in both:
        (mp, mb), (np_, nb) = marks[v], notes[v]
        mr = [c * scale(mp) for c in mb]; nr = [c * scale(np_) for c in nb]
        annot(mp, [mr[0] - PAD, mr[1] - PAD, mr[2] + PAD, mr[3] + PAD], dest(np_, nr), say[0].format(v))
        annot(np_, [nr[0] - PAD, nr[1] - PAD, nr[2] + PAD, nr[3] + PAD], dest(mp, mr), say[1].format(v))
    lone = sorted(set(marks) ^ set(notes))

    # URL links from the recipe
    words = {}
    covered, bad = set(), []
    nurl = 0
    for u in urls:
        p = int(u["page"]) - label_start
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
    for p in range(len(fz)):   # every URL-like word must belong to a recipe entry
        ws = words.get(p) or fz[p].get_text("words", sort=False)
        bad += [f"page {p + label_start}: {w[4]!r} has no [[url]] entry in the recipe"
                for k, w in enumerate(ws) if URLISH.match(w[4]) and (p, k) not in covered]
    # printed contents pages -> the outline's own targets
    entries = outline(pdf)
    hits, missed = toc_lines(fz, entries, label_start)
    titles = {id(d): t for t, _, d in entries}   # same list as toc_lines got, so the ids match
    for p, r, d, text in hits:
        annot(p, [r[0] - PAD, r[1] - PAD, r[2] + PAD, r[3] + PAD], dict(Dest=d), say[2].format(titles.get(id(d), text)))
    bad += missed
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
    print(f"links: {len(both)} notes linked both ways, {nurl} URL links ({len(urls)} URLs), "
          f"{len(hits)} contents lines on pages {sorted({p + label_start for p, *_ in hits})}, {tool}, "
          f"{time.time() - t0:.1f}s" + (f"; marks or notes without a partner: {lone}" if lone else ""), file=sys.stderr)
    return len(both), nurl

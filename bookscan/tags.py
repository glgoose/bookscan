"""Accessibility tags (a structure tree) in the finished PDF, built mechanically from what the build already knows.

  - text: the text layer has one BT..ET block per hOCR line with text, in hOCR order. Each block becomes a marked
    content sequence with its own MCID; the lines of one hOCR paragraph (ocr_par) become one /P element.
  - headings: each outline entry's /Dest (page, top) names the closest line at or below that top; that line, and
    the next lines of its paragraph while they add to the outline title, become /H1, /H2 or /H3 by outline depth.
    The rest of the paragraph stays /P (tesseract often puts a heading and the text under it in one paragraph).
    A dest at the very top of a page (a title page, an imprint) marks the page and tags no line.
  - running heads and folios: a line on the top or bottom row of the page whose text (folio aside) repeats on 3 or
    more pages, that names an outline entry (a chapter title over alternate pages stands on too few pages to repeat), or that is
    only a number, is marked /Artifact (screen readers skip it), as is the page image itself.
  - notes: in the note list (ocrfix rule 4's numbers in notes.tsv) each note becomes a /Note with a unique /ID, from
    the line that holds its number over the lines that follow it at normal line spacing, on to the next page when
    that page is a note page too. A body note mark's /Link sits inside a /Reference.
  - links: every /Link annotation gets a /Link element with an /OBJR, inside the paragraph that holds its centre
    (else at document level), and the /StructParent key that points back to it.
  - /StructParents on the page and on the text-layer form: pdf.js only finds the tree through the page's key.

Page images and the text are untouched: only marked-content operators are added around the existing blocks."""
import collections, re, sys, time
from pathlib import Path

import pikepdf
from lxml import etree
from pikepdf import Array, Dictionary, Name, Operator

from .links import covers

NS = "{http://www.w3.org/1999/xhtml}"
LINES = ("ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat")
REPEAT = 3        # a band line whose text stands on this many pages is a running head
LINK_KEY = 100000  # /StructParent numbers for annotations start here, above any page index


def bbox(e):
    return tuple(int(v) for v in re.search(r"bbox (\d+) (\d+) (\d+) (\d+)", e.get("title")).groups())


def read_hocr(path):
    """(page height px, page width px, [(par index, line bbox, text)]) for the lines with text, in hOCR order."""
    d = etree.parse(str(path))
    page = next(e for e in d.iter() if e.get("class") == "ocr_page")
    _, _, W, H = bbox(page)
    out = []
    for k, par in enumerate(d.iter(f"{NS}p")):
        for ln in par.iter(f"{NS}span"):
            if ln.get("class") not in LINES: continue
            text = " ".join((w.text or "").strip() for w in ln if w.get("class") == "ocrx_word").strip()
            if text: out.append((k, bbox(ln), text))
    return H, W, out


def outline_depths(pdf):
    """[(page index, top in points, depth 1.., title)] of every outline entry with an /XYZ dest."""
    index = {pg.obj.objgen: i for i, pg in enumerate(pdf.pages)}
    out = []
    def walk(it, depth):
        while it is not None:
            d = it.get("/Dest") or (it.A.get("/D") if "/A" in it else None)
            if isinstance(d, Array) and len(d) >= 4 and d[0].objgen in index and d[1] == Name.XYZ:
                out.append((index[d[0].objgen], float(d[3]), depth, str(it.Title)))
            if "/First" in it: walk(it.First, depth + 1)
            it = it.get("/Next")
    if "/Outlines" in pdf.Root and "/First" in pdf.Root.Outlines: walk(pdf.Root.Outlines.First, 1)
    return out


# PDF/UA-1 identification (ISO 14289-1 §5) plus the extension schema PDF/A requires for a namespace it does not predefine
UA_XMP = """<rdf:Description rdf:about="" xmlns:pdfaExtension="http://www.aiim.org/pdfa/ns/extension/"
  xmlns:pdfaSchema="http://www.aiim.org/pdfa/ns/schema#" xmlns:pdfaProperty="http://www.aiim.org/pdfa/ns/property#">
 <pdfaExtension:schemas><rdf:Bag><rdf:li rdf:parseType="Resource">
  <pdfaSchema:schema>PDF/UA Universal Accessibility Schema</pdfaSchema:schema>
  <pdfaSchema:namespaceURI>http://www.aiim.org/pdfua/ns/id/</pdfaSchema:namespaceURI>
  <pdfaSchema:prefix>pdfuaid</pdfaSchema:prefix>
  <pdfaSchema:property><rdf:Seq><rdf:li rdf:parseType="Resource">
   <pdfaProperty:name>part</pdfaProperty:name><pdfaProperty:valueType>Integer</pdfaProperty:valueType>
   <pdfaProperty:category>internal</pdfaProperty:category>
   <pdfaProperty:description>Part of ISO 14289 the file follows</pdfaProperty:description>
  </rdf:li></rdf:Seq></pdfaSchema:property>
 </rdf:li></rdf:Bag></pdfaExtension:schemas>
</rdf:Description>
<rdf:Description rdf:about="" xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/"><pdfuaid:part>1</pdfuaid:part></rdf:Description>
"""


def claim_pdfua(pdf):
    """Declare PDF/UA-1 and PDF/A level a in the XMP packet, only when every page is tagged (an untagged page fails
    both). ocrmypdf writes level b; the tags, Unicode text and /Lang that level a adds are all in the file by now."""
    xmp = pdf.Root.Metadata.read_bytes().decode("utf-8")
    xmp = xmp.replace("<pdfaid:conformance>B</pdfaid:conformance>", "<pdfaid:conformance>A</pdfaid:conformance>")
    xmp = re.sub(r'pdfaid:conformance="B"', 'pdfaid:conformance="A"', xmp)
    if "pdfuaid:part" not in xmp: xmp = xmp.replace("</rdf:RDF>", UA_XMP + "</rdf:RDF>", 1)
    pdf.Root.Metadata.write(xmp.encode("utf-8"))


def add_tags(src, dst, hocr_dir):
    """Write `src` with a structure tree to `dst`; returns counts."""
    t0 = time.time()
    pdf = pikepdf.open(src)
    pages = [read_hocr(Path(hocr_dir) / f"{i + 1:06d}_ocr_hocr.hocr") for i in range(len(pdf.pages))]
    marks, notes = collections.defaultdict(list), collections.defaultdict(list)   # page index -> [(number, bbox px)]
    tsv = Path(hocr_dir) / "notes.tsv"
    if tsv.is_file():
        for row in tsv.read_text().splitlines()[1:]:
            kind, v, pg_, *b = row.split("\t")
            (marks if kind == "mark" else notes)[int(pg_) - 1].append((int(v), [int(x) for x in b]))

    # running heads: lines on the top or bottom row of the page whose text, folio aside, repeats across pages, or
    # bare numbers. The row, not a band of fixed height: margins differ per book (a head at 9% of the page height)
    def band_rows(ls):
        if not ls: return set()
        t, b = min(l[1][1] for l in ls), max(l[1][3] for l in ls)
        first = min(l[1][3] for l in ls if l[1][1] == t); last = max(l[1][1] for l in ls if l[1][3] == b)
        return {l[1] for l in ls if l[1][1] < first or l[1][3] > last}
    def head(t): return re.sub(r"^[\divxlc]{1,6}\W*\s+|\s+\W*[\divxlc]{1,6}\W*$", "", t, flags=re.I).lower()
    rows = [band_rows(ls) for _, _, ls in pages]
    seen = collections.Counter()
    for (_, _, ls), E in zip(pages, rows):
        seen.update({head(t) for _, b, t in ls if b in E})
    titles = {re.sub(r"\W+", " ", t).strip().lower() for *_, t in outline_depths(pdf)}
    def artifact(E, b, t):
        return b in E and (seen[head(t)] >= REPEAT or re.fullmatch(r"[\divxlc]{1,6}", t, re.I))
    def names_title(E, b, t):
        return b in E and re.sub(r"\W+", " ", t).strip().lower() in titles

    # headings: outline dest (page, top in points) and title
    heads = collections.defaultdict(list)
    for p, top, depth, title in outline_depths(pdf):
        if top < float(pdf.pages[p].mediabox[3]) - 1:   # a dest at the page top marks a page, not a line
            heads[p].append((top, depth, title))

    root = pdf.make_indirect(Dictionary(Type=Name.StructTreeRoot))
    doc = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Document, P=root))
    root.K = doc
    # kids and number trees as Python lists, written once at the end: appending to a pikepdf Array inside a
    # dictionary costs time that grows with the array (the build took 16 s with in-place appends)
    kids = collections.defaultdict(list)   # objgen of a struct elem -> its /K items
    nums, links_nums = [], []
    BMC, BDC, EMC = Operator("BMC"), Operator("BDC"), Operator("EMC")
    H_pt = [float(pg.mediabox[3]) for pg in pdf.pages]
    nlink = nhead = npar = nart = nnote = nref = 0
    note_elem, note_ids, carry = {}, set(), None   # note number -> its /Note on this page or run on; open note at a page end
    fallback, all_elems = [], []
    for i, pg in enumerate(pdf.pages):
        H, W, ls = pages[i]
        k = H_pt[i] / H   # points per pixel (the page box is the image box)
        forms = [v for v in pg.Resources.XObject.values() if v.Subtype == Name.Form]
        ops = pikepdf.parse_content_stream(forms[0]) if forms else []
        # .operator, not tuple unpacking: unpacking an instruction costs ~26 us, ~250x the attribute (2026-11-30)
        names = [str(inst.operator) for inst in ops]
        nbt = names.count("BT")
        if not forms or nbt != len(ls):
            fallback.append(i + 1)   # text layer and hOCR disagree: leave this page untagged rather than guess
            continue
        # line -> heading role: the closest line at or below the dest top, plus the next lines of its paragraph
        # while they add to the outline title (a heading over two lines)
        top_pt = [H_pt[i] - b[1] * k for _, b, _ in ls]
        E = rows[i]
        art = [bool(artifact(E, b, t)) for _, b, t in ls]
        role = {}
        for top, depth, title in heads.get(i, []):
            # the line the dest points at is the heading even where it is the page's top row and its text is a
            # running head elsewhere (a chapter opener has no running head, so its title is the top row)
            below = [j for j in range(len(ls)) if top_pt[j] <= top + 2 and (not art[j] or covers(title, ls[j][2]) >= 0.9)]
            if not below: continue
            j = max(below, key=lambda j: top_pt[j])
            art[j] = False
            role[j] = Name("/H%d" % min(depth, 6))
            text = ls[j][2]
            for n in range(j + 1, min(j + 3, len(ls))):
                if ls[n][0] != ls[j][0] or art[n] or covers(title, text) >= 0.9: break
                if covers(title, text + " " + ls[n][2]) <= covers(title, text) + 0.1: break
                text += " " + ls[n][2]; role[n] = None   # continuation of the heading above
        # a band line naming a chapter is a running head, unless it is the heading the outline points at
        art = [a or (j not in role and names_title(E, ls[j][1], ls[j][2])) for j, a in enumerate(art)]
        # segments: a new element at each paragraph, each heading start and right after a heading
        seg, s_id, prev = [], -1, None
        for j in range(len(ls)):
            kind = "h" if j in role else "p"
            if prev is None or ls[j][0] != ls[prev][0] or (j in role and role[j] is not None) or (kind == "p" and prev in role):
                s_id += 1
            seg.append(s_id); prev = j
        seg_role = {}
        for j in range(len(ls)):
            if role.get(j) is not None: seg_role[seg[j]] = role[j]
        # note list: line -> note number (see the module docstring)
        note_of, starts = {}, {}
        for v, nb in notes.get(i, []):
            cy = (nb[1] + nb[3]) / 2
            for j, (_, b, t) in enumerate(ls):
                if art[j] or j in role or not (b[1] - 3 <= cy <= b[3] + 3) or b[0] > nb[2] + 120: continue
                note_of[j] = v
                if t.strip() != str(v): starts[j] = v   # the number stands in its own line or in the text line
        if notes.get(i):
            order = sorted(range(len(ls)), key=lambda j: ls[j][1][1])
            cur, prev = carry, None   # a note page may open with the rest of the previous page's last note
            for j in order:
                b = ls[j][1]
                if j in note_of:
                    if j in starts: cur, prev = note_of[j], b
                    continue
                if art[j]: continue
                lh = max(b[3] - b[1], prev[3] - prev[1]) if prev else 0   # a short line ("pp. 3-9.") has a low box
                if cur is not None and j not in role and (prev is None or (b[1] - prev[3] < 0.8 * lh and abs(b[0] - prev[0]) < 40)):
                    note_of[j], prev = cur, b
                else:
                    cur, prev = None, None
            carry = cur
        else:
            carry = None
        # elements per paragraph (a note: per note), MCID per line
        elems, mcr_parent, mcid = {}, [], 0
        first_kid = len(kids[doc.objgen])
        pgo = pg.obj
        new, j = [], -1
        for inst, name in zip(ops, names):
            if name == "BT":
                j += 1
                if art[j]:
                    new.append(([Name.Artifact], BMC)); nart += 1
                else:
                    par = ("note", note_of[j]) if j in note_of else seg[j]
                    if par not in elems:
                        if j in note_of and note_of[j] in note_elem:   # a note running on from the page before
                            e = note_elem[note_of[j]]
                        elif j in note_of:
                            nid = f"note-{note_of[j]}"
                            while nid in note_ids: nid += "x"   # numbering that restarts per chapter
                            note_ids.add(nid)
                            e = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Note, P=doc, Pg=pgo,
                                                             ID=pikepdf.String(nid)))
                            note_elem[note_of[j]] = e
                            kids[doc.objgen].append(e); nnote += 1
                        else:
                            s = seg_role.get(par, Name.P)
                            e = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=s, P=doc, Pg=pgo))
                            kids[doc.objgen].append(e)
                            if s == Name.P: npar += 1
                            else: nhead += 1
                        elems[par] = [e, list(ls[j][1])]
                    e, r = elems[par]
                    b = ls[j][1]; r[:] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
                    # an MCID on another page than the element's /Pg needs a marked-content reference
                    kids[e.objgen].append(mcid if e.Pg.objgen == pgo.objgen else
                                          Dictionary(Type=Name.MCR, Pg=pgo, MCID=mcid))
                    mcr_parent.append(e)
                    new.append(([Name.P, Dictionary(MCID=mcid)], BDC)); mcid += 1
            new.append(inst)
            if name == "ET":
                new.append(([], EMC))
        # a note's box takes in its number in the margin, so the number's link lands in the note
        for v, nb in notes.get(i, []):
            if ("note", v) in elems:
                r = elems[("note", v)][1]; r[:] = [min(r[0], nb[0]), min(r[1], nb[1]), max(r[2], nb[2]), max(r[3], nb[3])]
        # notes in page order: tesseract can put a note number in its own line ahead of the notes above it
        tops = {e.objgen: r[1] for e, r in elems.values()}
        dk = kids[doc.objgen]
        slots = [n for n in range(first_kid, len(dk)) if dk[n].S == Name.Note]
        for n, e in zip(slots, sorted((dk[n] for n in slots), key=lambda e: tops[e.objgen])): dk[n] = e
        all_elems += [e for e, _ in elems.values()]
        # only the note still open at the page end runs on; numbers can restart (footnotes per chapter)
        note_elem = {carry: note_elem[carry]} if carry in note_elem else {}
        form = forms[0]
        form.write(pikepdf.unparse_content_stream(new))
        form.StructParents = i
        pg.obj.StructParents = i
        nums.extend([i, pdf.make_indirect(Array(mcr_parent))])
        # the page image is decoration for a screen reader: the text layer carries the words
        body = pikepdf.parse_content_stream(pg)
        out = []
        for inst in body:
            if str(inst.operator) == "Do" and pg.Resources.XObject[inst.operands[0]].Subtype == Name.Image:
                out += [([Name.Artifact], BMC), inst, ([], EMC)]
            else:
                out.append(inst)
        pg.obj.Contents = pdf.make_stream(pikepdf.unparse_content_stream(out))
        # links: inside the paragraph that holds the annotation's centre
        for a in pg.obj.get("/Annots", []):
            if a.get("/Subtype") != Name.Link: continue
            x0, y0, x1, y1 = (float(v) for v in a.Rect)
            cx, cy = (x0 + x1) / 2 / k, (H_pt[i] - (y0 + y1) / 2) / k   # pixels, top-left origin
            host = next((e for e, r in elems.values() if r[0] - 4 <= cx <= r[2] + 4 and r[1] - 4 <= cy <= r[3] + 4), None)
            if host is None:   # a wide link (contents line: title .. page number) can centre in the gap between them
                ax0, ax1, ay0, ay1 = x0 / k, x1 / k, (H_pt[i] - y1) / k, (H_pt[i] - y0) / k
                def overlap(r): return max(0, min(ax1, r[2]) - max(ax0, r[0])) * max(0, min(ay1, r[3]) - max(ay0, r[1]))
                best = max(elems.values(), key=lambda er: overlap(er[1]), default=None)
                host = best[0] if best and overlap(best[1]) > 0 else doc
            if any(b[0] - 4 <= cx <= b[2] + 4 and b[1] - 4 <= cy <= b[3] + 4 for _, b in marks.get(i, [])):
                ref = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Reference, P=host, Pg=pg.obj))
                kids[host.objgen].append(ref); all_elems.append(ref); host = ref; nref += 1
            key = LINK_KEY + nlink
            le = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Link, P=host, Pg=pg.obj,
                                              K=Array([Dictionary(Type=Name.OBJR, Obj=a, Pg=pg.obj)])))
            kids[host.objgen].append(le)
            a.StructParent = key
            links_nums.extend([key, le])
            nlink += 1
        if pg.obj.get("/Annots"): pg.obj.Tabs = Name.S   # tab order follows the structure
    for e in {x.objgen: x for x in [doc, *all_elems]}.values():
        e.K = Array(kids[e.objgen])
    root.ParentTree = pdf.make_indirect(Dictionary(Nums=Array(nums + links_nums)))
    root.ParentTreeNextKey = LINK_KEY + nlink
    pdf.Root.StructTreeRoot = root
    pdf.Root.MarkInfo = Dictionary(Marked=True)
    if not fallback: claim_pdfua(pdf)
    # last write of the build: recompress every Flate stream at zlib level 9 (default 6). Measured on Rummens
    # 2026-12-03: 35 KB smaller (text layer and structure tree), +0.15 s to write, no slower to read.
    # The setting is process-wide and pikepdf has no getter (the setter returns its argument): reset to -1, zlib's default.
    pikepdf.settings.set_flate_compression_level(9)
    try:
        pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate, recompress_flate=True)
    finally:
        pikepdf.settings.set_flate_compression_level(-1)
    print(f"tags:{npar} paragraphs, {nhead} headings, {nnote} notes, {nref} note references, "
          f"{nart} running-head lines as artifacts, {nlink} links, "
          f"{time.time() - t0:.1f}s" + (f"; untagged (text layer and hOCR disagree): pages {fallback}" if fallback else ""),
          file=sys.stderr)
    return npar, nhead, nnote, nref, nart, nlink, fallback

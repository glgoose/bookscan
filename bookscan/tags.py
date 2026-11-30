"""Accessibility tags (a structure tree) in the finished PDF, built mechanically from what the build already knows.

  - text: the text layer has one BT..ET block per hOCR line with text, in hOCR order. Each block becomes a marked
    content sequence with its own MCID; the lines of one hOCR paragraph (ocr_par) become one /P element.
  - headings: each outline entry's /Dest (page, top) names the closest line at or below that top; that line, and
    the next lines of its paragraph while they add to the outline title, become /H1, /H2 or /H3 by outline depth.
    The rest of the paragraph stays /P (tesseract often puts a heading and the text under it in one paragraph).
    A dest at the very top of a page (a title page, an imprint) marks the page and tags no line.
  - running heads and folios: a line in the top or bottom band of the page whose text repeats on 3 or more pages, or
    that is only a number, is marked /Artifact (screen readers skip it), as is the page image itself.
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
BAND = 0.06       # top and bottom share of the page height where running heads and folios stand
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


def add_tags(src, dst, hocr_dir):
    """Write `src` with a structure tree to `dst`; returns counts."""
    t0 = time.time()
    pdf = pikepdf.open(src)
    pages = [read_hocr(Path(hocr_dir) / f"{i + 1:06d}_ocr_hocr.hocr") for i in range(len(pdf.pages))]

    # running heads: band lines whose text repeats across pages, or bare numbers
    seen = collections.Counter()
    for H, _, ls in pages:
        seen.update({t.lower() for _, b, t in ls if b[3] < BAND * H or b[1] > (1 - BAND) * H})
    def artifact(H, b, t):
        band = b[3] < BAND * H or b[1] > (1 - BAND) * H
        return band and (seen[t.lower()] >= REPEAT or re.fullmatch(r"[\divxlc]{1,6}", t, re.I))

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
    nlink = nhead = npar = nart = 0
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
        art = [bool(artifact(H, b, t)) for _, b, t in ls]
        top_pt = [H_pt[i] - b[1] * k for _, b, _ in ls]
        role = {}
        for top, depth, title in heads.get(i, []):
            below = [j for j in range(len(ls)) if not art[j] and top_pt[j] <= top + 2]
            if not below: continue
            j = max(below, key=lambda j: top_pt[j])
            role[j] = Name("/H%d" % min(depth, 6))
            text = ls[j][2]
            for n in range(j + 1, min(j + 3, len(ls))):
                if ls[n][0] != ls[j][0] or art[n] or covers(title, text) >= 0.9: break
                if covers(title, text + " " + ls[n][2]) <= covers(title, text) + 0.1: break
                text += " " + ls[n][2]; role[n] = None   # continuation of the heading above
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
        # elements per paragraph, MCID per line
        elems, mcr_parent, mcid = {}, [], 0
        pgo = pg.obj
        new, j = [], -1
        for inst, name in zip(ops, names):
            if name == "BT":
                j += 1
                if art[j]:
                    new.append(([Name.Artifact], BMC)); nart += 1
                else:
                    par = seg[j]
                    if par not in elems:
                        s = seg_role.get(par, Name.P)
                        e = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=s, P=doc, Pg=pgo))
                        elems[par] = [e, list(ls[j][1])]
                        kids[doc.objgen].append(e)
                        if s == Name.P: npar += 1
                        else: nhead += 1
                    e, r = elems[par]
                    b = ls[j][1]; r[:] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
                    kids[e.objgen].append(mcid)
                    mcr_parent.append(e)
                    new.append(([Name.P, Dictionary(MCID=mcid)], BDC)); mcid += 1
            new.append(inst)
            if name == "ET":
                new.append(([], EMC))
        all_elems += elems.values()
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
            host = next((e for e, r in elems.values() if r[0] - 4 <= cx <= r[2] + 4 and r[1] - 4 <= cy <= r[3] + 4), doc)
            key = LINK_KEY + nlink
            le = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Link, P=host, Pg=pg.obj,
                                              K=Array([Dictionary(Type=Name.OBJR, Obj=a, Pg=pg.obj)])))
            kids[host.objgen].append(le)
            a.StructParent = key
            links_nums.extend([key, le])
            nlink += 1
        if pg.obj.get("/Annots"): pg.obj.Tabs = Name.S   # tab order follows the structure
    for e in [doc, *(e for e, _ in all_elems)]:
        e.K = Array(kids[e.objgen])
    root.ParentTree = pdf.make_indirect(Dictionary(Nums=Array(nums + links_nums)))
    root.ParentTreeNextKey = LINK_KEY + nlink
    pdf.Root.StructTreeRoot = root
    pdf.Root.MarkInfo = Dictionary(Marked=True)
    pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    print(f"tags: {npar} paragraphs, {nhead} headings, {nart} running-head lines as artifacts, {nlink} links, "
          f"{time.time() - t0:.1f}s" + (f"; untagged (text layer and hOCR disagree): pages {fallback}" if fallback else ""),
          file=sys.stderr)
    return npar, nhead, nart, nlink, fallback

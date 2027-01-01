"""Average the many prints of one letter and store each shape once: recipe `[pdf] glyphs = true` (needs render "smooth").

Every letter of the book is cut from the grey page, look-alikes are averaged (that recovers shape the scan blurred) and
the pages are composed from the averages, then coded as JBIG2 symbols with one shared dictionary.
This is lossy, and lossy symbol coding is known for swapping characters, so:
- letters are averaged only with letters that tesseract gave the same label;
- a letter keeps its own shape when it has no label, differs too much from its average (GATE), or lies nearer to a
  large group with another label. Without the label rule italic a became o ("daar" -> "door", 2026-12);
- every coded page is decoded again and compared with the composed page;
- ink of the cleaned page that is missing from the composed page is counted and reported.
A reading copy: keep the original scan. BSI TR-03138 rules out this kind of coding for scans that replace paper."""
import collections, hashlib, html, json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2, numpy as np, pikepdf
from PIL import Image

from . import smooth
from .pagecache import PageCache, source

S = 72               # patch side, px at 300 dpi; larger ink (titles, drawings) is not averaged
TAU, GATE = .05, 90  # cluster distance; most grey difference between a letter and its average
WORKERS = 3          # about 1 GB each on a 600 dpi page
CHAR = re.compile(r"class='ocrx_cinfo'[^>]*title='x_bboxes (\d+) (\d+) (\d+) (\d+)[^']*'[^>]*>(.*?)</span>", re.S)
SAME = {"I": "l", "|": "l", "1": "l", "0": "o", "’": "·", "'": "·", ",": "·", ".": "·"}


def fold(t):
    """Labels that look the same in print count as one in the neighbour test."""
    return t.lower() if t.lower() in set("cosuvwxzkp") else SAME.get(t, t)


INNER = re.compile(r"\s*<span class='ocrx_cinfo'[^>]*>(.*?)</span>(?:\s*(?=</span>))?", re.S)


def take_letters(hocr_dir, out):
    """After the OCR run of the build (tesseract with hocr_char_boxes): move the letter boxes to out/NNN.json, in
    pixels of the page image, so that cut() does not read every page a second time. The hOCR that stays is byte for
    byte what tesseract writes without letter boxes, which every other reader of it expects."""
    out = Path(out); shutil.rmtree(out, ignore_errors=True); out.mkdir()
    for f in sorted(Path(hocr_dir).glob("*_ocr_hocr.hocr")):
        t = f.read_text(encoding="utf8")
        (out / f"{int(f.name[:6]):03d}.json").write_text(json.dumps(letters_in(t), ensure_ascii=False), encoding="utf8")
        f.write_text(INNER.sub(r"\1", t), encoding="utf8")


def letters_in(hocr):
    return [[[int(v) for v in m[:4]], html.unescape(re.sub("<[^>]+>", "", m[4]))] for m in CHAR.findall(hocr)]


def say(msg):
    print("glyphs: " + msg, file=sys.stderr, flush=True)


def cut(job):
    """One page: letters (patches, centres, sizes, labels) and the grey that is left without them."""
    tif, grey, K, lang, tmp, boxes, npz = job
    cv2.setNumThreads(1)
    n = Path(tif).stem
    if Path(boxes).exists(): found = json.loads(Path(boxes).read_text(encoding="utf8"))
    else:   # OCR from before take_letters
        subprocess.run(["tesseract", tif, f"{tmp}/{n}", "-l", lang, "--dpi", str(int(300 * K)), "--psm", "3",
                        "-c", "hocr_char_boxes=1", "hocr"], check=True, capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        found = letters_in(Path(f"{tmp}/{n}.hocr").read_text(encoding="utf8"))
    box = np.array([f[0] for f in found]).reshape(-1, 4) / K
    f = smooth.thin(cv2.imread(grey, 0))
    ink, m = 255 - f, (cv2.GaussianBlur(f, (0, 0), smooth.BLUR) <= smooth.CUT).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    dist, near = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros(near.max() + 1, np.int32); own[near[m > 0]] = lab[m > 0]; own = own[near]; own[dist > 6] = 0
    P, pos, L, cx0 = [], [], [], (box[:, 0] + box[:, 2]) / 2
    taken = np.zeros(k, bool)
    for i in range(1, k):
        x, y, w, h, a = st[i]
        if a < 6 or w > S - 16 or h > S - 16: continue
        x0, y0 = max(x - 6, 0), max(y - 6, 0)
        q = ink[y0:y + h + 6, x0:x + w + 6] * (own[y0:y + h + 6, x0:x + w + 6] == i); s = q.sum()
        cx, cy = (q.sum(0) @ np.arange(q.shape[1])) / s, (q.sum(1) @ np.arange(q.shape[0])) / s
        P.append(cv2.warpAffine(q, np.float32([[1, 0, S / 2 - cx], [0, 1, S / 2 - cy]]), (S, S), flags=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8))
        cx, cy = x0 + cx, y0 + cy; pos.append((cx, cy)); taken[i] = True
        if w < 13 and h < 13: L.append("·"); continue
        hit = np.nonzero((abs(cx0 - cx) < w / 2 + 1) & (box[:, 1] < cy + h * .3) & (box[:, 3] > cy - h * .3))[0]
        L.append("".join(found[j][1] for j in hit[np.argsort(cx0[hit])]) or "?")
    rest = np.where(taken[own], 255, f).clip(0, 255).astype(np.uint8)
    P = np.array(P, np.uint8).reshape(-1, S, S)
    np.savez_compressed(npz, P=P, pos=np.array(pos).reshape(-1, 2), rest=rest, D=np.array([feature(q) for q in P], np.uint8).reshape(-1, 1296))
    return L


def feature(q):
    """Contrast-normalised, lightly blurred, 36x36: what letters are compared on."""
    dark = q[q > 20]
    q = q.astype(np.float32) * (200 / max(np.percentile(dark, 90) if dark.size else 200, 60))
    return cv2.resize(cv2.GaussianBlur(q, (0, 0), 1), (36, 36), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8).ravel()


def cluster(D, tau):
    """Leader clustering: a letter joins the nearest leader within tau (squared distance over own energy)."""
    e = (D ** 2).sum(1) + 1; n = 0; lab = np.empty(len(D), int)
    L = np.empty((1024, D.shape[1]), np.float32); eL = np.empty(1024, np.float32)
    for c in range(0, len(D), 1000):
        w = np.arange(c, min(c + 1000, len(D)))
        if n:
            r = (e[w][:, None] + eL[:n][None] - 2 * D[w] @ L[:n].T) / e[w][:, None]
            b = r.argmin(1); ok = r[np.arange(len(w)), b] < tau; lab[w[ok]] = b[ok]; w = w[~ok]
        s = n
        for i in w:
            if n > s:
                r = (e[i] + eL[s:n] - 2 * L[s:n] @ D[i]) / e[i]; j = r.argmin()
                if r[j] < tau: lab[i] = s + j; continue
            if n == len(L): L = np.concatenate([L, np.empty_like(L)]); eL = np.concatenate([eL, np.empty_like(eL)])
            L[n], eL[n], lab[i] = D[i], e[i], n; n += 1
    return lab, n


def group(D, L):
    """Shape number per letter, by the rules in the module docstring."""
    n = len(L); lab = np.empty(n, int); means, mlab, k = [], [], 0
    by = collections.defaultdict(list)
    for i, l in enumerate(L): by[l].append(i)
    for l, ix in by.items():
        d = D[ix].astype(np.float32); b, m = cluster(d, TAU)
        for _ in range(2):   # two k-means rounds
            M = np.zeros((m, d.shape[1]), np.float32); np.add.at(M, b, d)
            M /= np.maximum(np.bincount(b, minlength=m), 1)[:, None]; e = (M ** 2).sum(1)[None]
            b = np.concatenate([(e - 2 * d[i:i + 2000] @ M.T).argmin(1) for i in range(0, len(d), 2000)])
        lab[ix] = k + b; means.append(M); mlab += [l] * m; k += m
    E = np.concatenate(means); eE = (E ** 2).sum(1); cnt = np.bincount(lab, minlength=k); mlab = np.array(mlab)
    _, fid = np.unique([fold(t) for t in mlab], return_inverse=True)
    big = np.nonzero((cnt >= 20) & (mlab != "?"))[0]
    far, near = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(0, n, 2000):
        d = D[i:i + 2000].astype(np.float32); o = lab[i:i + 2000]
        far[i:i + 2000] = np.abs(d - E[o]).max(1) > GATE
        if len(big):
            q = eE[big][None] - 2 * d @ E[big].T; q[fid[o][:, None] == fid[big][None]] = np.inf
            near[i:i + 2000] = q.min(1) < eE[o] - 2 * (d * E[o]).sum(1)
    alone = (cnt[lab] > 1) & (far | near | (np.array(L) == "?"))
    lab[alone] = k + np.arange(alone.sum())
    return np.unique(lab, return_inverse=True)[1], int(alone.sum())


def shape(job):
    q, K = job
    a = cv2.resize(q, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a, (0, 0), smooth.BLUR * K) >= 255 - smooth.CUT


def compose(job):
    """The page from its shapes plus the rest. Ink that despeckle removed stays away; returns the clean ink not covered."""
    tif, ids, shapes, K, tmp, npz = job
    cv2.setNumThreads(1); n = Path(tif).stem; B = np.load(shapes, mmap_mode="r")
    with np.load(npz) as z: pos, rest = z["pos"], z["rest"]
    page = smooth.threshold(rest.astype(np.float32), K); Z = S * K
    for g, (x, y) in zip(ids, pos):
        X, Y = int(round((x + .5) * K - Z / 2)), int(round((y + .5) * K - Z / 2)); x0, y0 = max(X, 0), max(Y, 0)
        v = page[y0:Y + Z, x0:X + Z]; v |= B[g][y0 - Y:y0 - Y + v.shape[0], x0 - X:x0 - X + v.shape[1]]
    clean = np.array(Image.open(tif).convert("L")) < 128; r = np.ones((6 * K + 1,) * 2, np.uint8)
    k, lab = cv2.connectedComponents(page.astype(np.uint8), connectivity=8)
    keep = np.zeros(k, bool); keep[lab[cv2.dilate(clean.astype(np.uint8), r) > 0]] = True; keep[0] = False
    page = keep[lab]
    cv2.imwrite(f"{tmp}/{n}.pbm", np.where(page, 0, 255).astype(np.uint8))
    lost = clean & (cv2.dilate(page.astype(np.uint8), np.ones((2 * K + 1,) * 2, np.uint8)) == 0)
    st = cv2.connectedComponentsWithStats(lost.astype(np.uint8), connectivity=8)[2][1:, 4]
    return int(st[st > 30 * K * K].sum())   # pieces the size of a dot or an accent; thinner edges always differ a little


def differs(job):
    sym, page, pbm = job
    subprocess.run(["jbig2dec", "-e", "-o", page + ".png", "-t", "png", sym, page], check=True, capture_output=True)
    return int(((cv2.imread(page + ".png", 0) < 128) != (cv2.imread(pbm, 0) < 128)).sum())


def encode(tifs, greydir, K, lang, out, chars):
    """Write out/globals.jb2 and out/NNN.jb2 for the cleaned page TIFFs; reuse them when nothing changed. The letters
    of a page are kept in `<out>-pages/`; `chars` holds the letter boxes of the OCR run (take_letters)."""
    if K != int(K): raise SystemExit("Error: [pdf] glyphs needs a dpi that is a multiple of 300")
    K = int(K); out = Path(out); h = hashlib.sha256(json.dumps([code := source("bookscan.glyphs", "bookscan.smooth"), K, lang]).encode())
    greys = [str(Path(greydir) / (Path(t).stem + ".png")) for t in tifs]
    boxes = [str(Path(chars) / (Path(t).stem + ".json")) for t in tifs]
    for f in (*tifs, *greys, *(b for b in boxes if os.path.exists(b))): h.update(Path(f).read_bytes())
    if (out / "key").exists() and (out / "key").read_text() == h.hexdigest():
        say("reused (pages unchanged)"); return out
    shutil.rmtree(out, ignore_errors=True); out.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        pages = out.with_name(out.name + "-pages"); pages.mkdir(exist_ok=True)
        cache = PageCache(f"{pages}.json", code); npz = [f"{pages}/{Path(t).stem}.npz" for t in tifs]
        keys = [cache.key([t, g, *([b] if os.path.exists(b) else [])], K, lang) for t, g, b in zip(tifs, greys, boxes)]
        labels = [cache.get(Path(t).stem, k) for t, k in zip(tifs, keys)]
        todo = [i for i, l in enumerate(labels) if l is None]
        with ProcessPoolExecutor(WORKERS) as ex:
            for n, (i, l) in enumerate(zip(todo, ex.map(cut, [(tifs[i], greys[i], K, lang, tmp, boxes[i], npz[i]) for i in todo])), 1):
                labels[i] = l; cache.put(Path(tifs[i]).stem, keys[i], [npz[i]], l)
                if n % 25 == 0 or n == len(todo): say(f"letters read {n}/{len(todo)} pages")
        cache.save()
        for f in pages.glob("*.npz"):
            if str(f) not in npz: f.unlink()
        off = np.cumsum([0] + [len(l) for l in labels])
        D = np.concatenate([np.load(f)["D"] for f in npz])
        lab, alone = group(D, sum(labels, [])); del D
        n = int(lab.max()) + 1; cnt = np.bincount(lab); M = np.zeros((n, S, S), np.float32)
        for i, f in enumerate(npz):
            for l, q in zip(lab[off[i]:off[i + 1]], np.load(f)["P"]): M[l] += q
        M /= cnt[:, None, None]
        B = np.lib.format.open_memmap(f"{tmp}/shapes.npy", "w+", bool, (n, S * K, S * K))
        with ThreadPoolExecutor(WORKERS) as ex:
            for i, b in enumerate(ex.map(shape, ((q, K) for q in M))): B[i] = b
        B.flush(); del B, M
        with ProcessPoolExecutor(WORKERS) as ex:
            lost = list(ex.map(compose, [(t, lab[off[i]:off[i + 1]], f"{tmp}/shapes.npy", K, tmp, npz[i]) for i, t in enumerate(tifs)]))
        pbm = [f"{tmp}/{Path(t).stem}.pbm" for t in tifs]
        subprocess.run(["jbig2", "-s", "-p", "-t", "0.97", "-w", "0.9", "-b", f"{tmp}/s", *pbm], check=True, capture_output=True)
        coded = [f"{tmp}/s.{i:04d}" for i in range(len(tifs))]
        with ThreadPoolExecutor(WORKERS) as ex: df = list(ex.map(differs, [(f"{tmp}/s.sym", c, p) for c, p in zip(coded, pbm)]))
        size = sum(os.path.getsize(f) for f in (*coded, f"{tmp}/s.sym"))
        say(f"{len(lab)} letters, {n} shapes, {alone} kept their own shape; {size / 1024:.0f} KB, {size / 1024 / len(tifs):.1f} KB a page; "
            f"coding changed {sum(df)} px")
        for what, v, most in (("coding changed", df, 50), ("averaging lost", lost, 0)):
            if bad := {Path(t).stem: x for t, x in zip(tifs, v) if x > most}: print(f"WARNING: glyphs: {what} ink (px) on pages {bad}", file=sys.stderr)
        for c, t in zip(coded, tifs): shutil.copy(c, out / (Path(t).stem + ".jb2"))
        shutil.copy(f"{tmp}/s.sym", out / "globals.jb2")
        (out / "key").write_text(h.hexdigest())
    return out


def embed(pdf_path, tifs, coded):
    """Replace the page images of a finished PDF (the last step: splice.py cannot read shared dictionaries)."""
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        ims = [v[0] for p in pdf.pages if len(v := list(p.images.values())) == 1 and v[0].get("/Filter") == "/JBIG2Decode"]
        if len(ims) != len(tifs): raise SystemExit(f"Error: glyphs: {len(ims)} page images in the PDF, {len(tifs)} pages coded")
        g = pdf.make_indirect(pikepdf.Stream(pdf, (coded / "globals.jb2").read_bytes()))
        for im, t in zip(ims, tifs):
            if Image.open(t).size != (int(im.Width), int(im.Height)): raise SystemExit(f"Error: glyphs: size of {t} differs from the PDF")
            im.write((coded / (Path(t).stem + ".jb2")).read_bytes(), filter=pikepdf.Name.JBIG2Decode, decode_parms=pikepdf.Dictionary(JBIG2Globals=g))
        pdf.save(pdf_path, object_stream_mode=pikepdf.ObjectStreamMode.generate)

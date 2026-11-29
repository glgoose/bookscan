"""OCR variant harness: score ocrmypdf variants on the pages in truth.tsv, at the build position and rolled +-1 px.
Usage: uv run python tests/ocr/harness.py <book-dir> [variant ...]   (variants: see VARIANTS)"""
import os, subprocess, sys, tempfile, time
import numpy as np, pymupdf
from PIL import Image

BEST = {"TESSDATA_PREFIX": os.path.expanduser(os.environ.get("TDBEST", "~/tdbest"))}
UP = {"up2": 2, "best_up2": 2, "up3": 3}
ENV = {"best": BEST, "best_up2": BEST, "best_os600": BEST, "best_os900": BEST, "best_os1200": BEST}
VARIANTS = {
    "best_os600": ["--oversample", "600"],
    "best_os900": ["--oversample", "900"],
    "best_os1200": ["--oversample", "1200"],
    "best": [],
    "up2": [],
    "best_up2": [],
    "up3": [],
    "base": [],
    "os600": ["--oversample", "600"],
    "os900": ["--oversample", "900"],
    "thr1": ["--tesseract-thresholding", "1"],
    "thr2": ["--tesseract-thresholding", "2"],
    "psm6": ["--tesseract-pagesegmode", "6"],
    "psm4": ["--tesseract-pagesegmode", "4"],
    "os1200": ["--oversample", "1200"],
}
SHIFTS = (0, -1, 1)


def truth(path):
    rows = []
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        p, x, y, e = l.rstrip("\n").split("\t")
        rows.append((int(p), float(x), float(y), e))
    return rows


def make_pdf(tifs, dx, tmp, name, up=1):
    ims = []
    for t in tifs:
        a = np.array(Image.open(t).convert("L")) > 127
        if dx:
            a = np.roll(a, dx, 1)
            if dx > 0: a[:, :dx] = True
            else: a[:, dx:] = True
        f = f"{tmp}/{name}-{os.path.basename(t)}"
        im = Image.fromarray(a.astype(np.uint8) * 255)
        if up > 1:
            im = im.resize((im.width * up, im.height * up), Image.BICUBIC)
            im.save(f.replace(".tif", ".png"), dpi=(300 * up, 300 * up)); f = f.replace(".tif", ".png")
        else:
            im.convert("1").save(f, compression="group4", dpi=(300, 300))
        ims.append(f)
    out = f"{tmp}/{name}.pdf"
    subprocess.run(["img2pdf", *ims, "-o", out], check=True)
    return out


def ocr(pdf, out, extra, lang="nld", env=None):
    t = time.time()
    r = subprocess.run(["ocrmypdf", "-l", lang, "--output-type", "pdf", "--jobs", str(os.cpu_count()), *extra, pdf, out],
                   check=False, capture_output=True, env={**os.environ, **(env or {})})
    if r.returncode:
        sys.exit(f"ocrmypdf failed ({r.returncode}): {r.stderr.decode()[-600:]}")
    return time.time() - t


def score(pdf, rows, pages):
    d = pymupdf.open(pdf)
    ok, bad = 0, []
    for p, x, y, e in rows:
        w = d[pages.index(p)].get_text("words")
        if not w:
            bad.append((p, e, None)); continue
        w = min(w, key=lambda w: (w[0] - x) ** 2 + (w[1] + w[3]) ** 2 / 4 * 0 + ((w[1] + w[3]) / 2 - y) ** 2)
        got = w[4]
        good = (e[1:] in got) if e.startswith("~") else got == e
        if good: ok += 1
        else: bad.append((p, e, got))
    return ok, bad


if __name__ == "__main__":
    book = sys.argv[1]; names = sys.argv[2:] or ["base"]
    rows = truth(os.path.join(os.path.dirname(__file__), "truth.tsv"))
    pages = sorted({r[0] for r in rows})
    tifs = [f"{book}/build/tif/{p:03d}.tif" for p in pages]
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            res = []
            for dx in SHIFTS:
                src = make_pdf(tifs, dx, tmp, f"in{dx}", UP.get(n, 1))
                secs = ocr(src, f"{tmp}/{n}{dx}.pdf", VARIANTS[n], env=ENV.get(n))
                ok, bad = score(f"{tmp}/{n}{dx}.pdf", rows, pages)
                res.append((dx, ok, secs, bad))
            line = "  ".join(f"dx{dx:+d}:{ok}/{len(rows)}" for dx, ok, _, _ in res)
            print(f"{n:8s} {line}  {sum(r[2] for r in res)/3:.0f}s/run", flush=True)
            for dx, ok, _, bad in res:
                if bad: print(f"   dx{dx:+d} wrong: {bad}")

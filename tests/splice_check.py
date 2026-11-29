"""Splice check: mark one TIFF, splice it into a copy of build/ocr.pdf, then verify that exactly that page changed,
every PDF page image equals its TIFF bitmap, and the text layer is unchanged.
Usage: uv run python tests/splice_check.py <book-dir> [page]"""
import glob, os, shutil, subprocess, sys, tempfile

import numpy as np, pikepdf
from PIL import Image

from bookscan.splice import splice


def tif_ink(path):
    return np.array(Image.open(path).convert("L")) < 128


def pdf_inks(pdf_path, tmp):
    pdf = pikepdf.open(pdf_path)
    out = []
    for i, page in enumerate(pdf.pages):
        im = list(page.get_images().values())[0]
        src, png = f"{tmp}/{i}.jb2", f"{tmp}/{i}.png"
        open(src, "wb").write(im.read_raw_bytes())
        subprocess.run(["jbig2dec", "-e", "-o", png, "-t", "png", src], check=True, capture_output=True)
        out.append(np.array(Image.open(png).convert("L")) < 128)
    return out


def text(pdf_path):
    return subprocess.run(["pdftotext", pdf_path, "-"], check=True, capture_output=True).stdout


if __name__ == "__main__":
    book, page = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 79
    build = os.path.join(book, "build")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(f"{build}/tif", f"{tmp}/tif")
        f = f"{tmp}/tif/{page:03d}.tif"
        a = np.array(Image.open(f).convert("L")); a[1000:1040, 300:900] = 0
        Image.fromarray(a).convert("1").save(f, compression="group4", dpi=(300, 300))
        tifs = sorted(glob.glob(f"{tmp}/tif/*.tif"))
        changed = splice(f"{build}/ocr.pdf", tifs, f"{tmp}/out.pdf")
        os.makedirs(f"{tmp}/d")
        bad = [i + 1 for i, (ink, t) in enumerate(zip(pdf_inks(f"{tmp}/out.pdf", f"{tmp}/d"), tifs)) if (ink != tif_ink(t)).any()]
        same_text = text(f"{build}/ocr.pdf") == text(f"{tmp}/out.pdf")
        ok = changed == [page] and not bad and same_text
        print(f"changed pages {changed} (expected [{page}]); PDF image != TIFF on {bad}; text layer unchanged: {same_text}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

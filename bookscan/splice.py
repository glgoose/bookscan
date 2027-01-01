"""Splice re-imaged pages into an existing OCR'd PDF: the text layer, page geometry, labels and outline stay, only
page images whose bitmap changed are replaced (lossless JBIG2 generic region, as pdfdespeckle). Valid only while the
frames are locked, so every TIFF has the canvas size of the image it replaces."""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor

import cv2, numpy as np, pikepdf
from PIL import Image

from .pagecache import sha


def page_image(page):
    ims = [im for im in page.get_images().values() if im.get("/Subtype") == "/Image"]
    if len(ims) != 1:
        raise ValueError(f"expected one image on the page, found {len(ims)}")
    im = ims[0]
    if im.get("/Filter") != "/JBIG2Decode" or int(im.get("/BitsPerComponent", 0)) != 1:
        raise ValueError(f"page image is not 1-bit JBIG2 ({im.get('/Filter')})")
    if "/DecodeParms" in im:
        raise ValueError("page image uses JBIG2Globals, not supported")
    return im


def compare(job):
    """Decode the PDF page image, compare with the TIFF; return (i, changed px, new JBIG2 bytes or None)."""
    i, raw, tif, w, h, tmp = job
    src, png, pbm = f"{tmp}/{i}.jb2", f"{tmp}/{i}.png", f"{tmp}/{i}.pbm"
    with open(src, "wb") as f:
        f.write(raw)
    subprocess.run(["jbig2dec", "-e", "-o", png, "-t", "png", src], check=True, capture_output=True)
    old = cv2.imread(png, cv2.IMREAD_GRAYSCALE) < 128
    new = np.array(Image.open(tif).convert("L")) < 128
    if new.shape != (h, w) or old.shape != (h, w):
        raise ValueError(f"{os.path.basename(tif)}: size {new.shape[::-1]} vs PDF image {w}x{h}; frames changed, rebuild with --reframe")
    diff = int((old != new).sum())
    if not diff:
        return i, 0, None
    cv2.imwrite(pbm, np.where(new, 0, 255).astype(np.uint8))
    return i, diff, subprocess.run(["jbig2", "-p", pbm], check=True, capture_output=True).stdout


def splice(pdf_path, tifs, out_path, pages=None):
    """Replace the image of each page whose TIFF differs. `tifs` is the full ordered list (one per PDF page);
    `pages` limits the check to these 1-based page numbers. Returns the list of replaced page numbers."""
    pdf = pikepdf.open(pdf_path)
    if len(pdf.pages) != len(tifs):
        raise ValueError(f"PDF has {len(pdf.pages)} pages, build has {len(tifs)} TIFFs; frames changed, rebuild with --reframe")
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor() as ex:
        objs, jobs = [], []
        for n, (page, tif) in enumerate(zip(pdf.pages, tifs), 1):
            if pages is not None and n not in pages:
                continue
            im = page_image(page)
            jobs.append((len(objs), im.read_raw_bytes(), tif, int(im.Width), int(im.Height), tmp))
            objs.append((n, im))
        changed = []
        for i, diff, data in ex.map(compare, jobs, chunksize=8):
            if data is None:
                continue
            n, im = objs[i]
            im.write(data, filter=pikepdf.Name.JBIG2Decode)
            changed.append((n, diff))
    changed.sort()
    for n, diff in changed:
        print(f"  splice p{n}: {diff} px changed", file=sys.stderr)
    pdf.save(out_path, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    return [n for n, _ in changed]


def resplice(pdf_path, tifs, state):
    """splice() in place, decoding only the pages whose TIFF changed since the last time (`state`, a JSON file, holds
    the hash of the PDF and of each TIFF). Returns the list of replaced page numbers."""
    now = [sha(t) for t in tifs]
    try: old = json.loads(state.read_text())
    except (OSError, ValueError): old = {}
    pages = None
    if old.get("pdf") == sha(pdf_path) and len(old["tifs"]) == len(now):
        pages = {n for n, (a, b) in enumerate(zip(now, old["tifs"]), 1) if a != b}
        if not pages: return []
    tmp = f"{pdf_path}.part"
    changed = splice(pdf_path, tifs, tmp, pages)
    os.replace(tmp, pdf_path)
    state.write_text(json.dumps({"pdf": sha(pdf_path), "tifs": now}))
    return changed

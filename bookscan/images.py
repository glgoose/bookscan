"""Image audit of a built PDF: what is embedded, and what looks wasteful. Warnings are about the encoding, not the look:

- a JPEG above JPEG_MAX_BPP bits per pixel: usually a lossy scan decoded and encoded again (the Jungclas covers
  were 0.5 and 1.0 bpp at q88 from a q92 source, 0.17 and 0.19 bpp once cut losslessly);
- a JPEG that mozjpeg's jpegtran repacks (lossless, pixel-identical) at least REPACK_MIN smaller;
- a 1-bit image that is not JBIG2 or CCITT; a grey or colour image on a page that is not a cover;
- an image above MAX_PPI.
Resolution is the image width over the page width, which is right for the full-page images this pipeline makes."""
import subprocess, sys, tempfile
from pathlib import Path

import pikepdf

JPEG_MAX_BPP = 0.5
REPACK_MIN = 0.05
MAX_PPI = 410
MAX_PPI_BILEVEL = 610   # render "smooth" draws a low-resolution scan at 600 (bookscan dpi)
BILEVEL = ("JBIG2Decode", "CCITTFaxDecode")


def _jpegtran():
    for c in ("/opt/homebrew/opt/mozjpeg/bin/jpegtran", "/usr/local/opt/mozjpeg/bin/jpegtran"):
        if Path(c).exists():
            return c


def _repack(data):
    """Size of the same JPEG packed progressive and optimised, or None when jpegtran is missing."""
    tran = _jpegtran()
    if not tran:
        return None
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        f.write(data); f.flush()
        r = subprocess.run([tran, "-copy", "none", f.name], capture_output=True)
    return len(r.stdout) if r.returncode == 0 and r.stdout else None


def audit(path, colour_pages=()):
    """(summary line, list of warnings). `colour_pages` are the 1-based pages allowed to carry a grey or colour image."""
    rows, warns, tally = [], [], {}
    with pikepdf.open(path) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            pw = float(page.mediabox[2]) - float(page.mediabox[0])
            for name, obj in page.images.items():
                w, h = int(obj.Width), int(obj.Height)
                filt = str(obj.get("/Filter", "")).replace("/", "")
                if filt.startswith("["):
                    filt = filt.strip("[] ").split()[-1]
                size = len(obj.read_raw_bytes())
                kind = "jpeg" if filt == "DCTDecode" else "bilevel" if filt in BILEVEL else filt or "raw"
                t = tally.setdefault(kind, [0, 0]); t[0] += 1; t[1] += size
                ppi = w / (pw / 72)
                bpc, cs = int(obj.get("/BitsPerComponent", 8)), str(obj.get("/ColorSpace", ""))
                if filt == "DCTDecode":
                    bpp = size * 8 / (w * h)
                    if bpp > JPEG_MAX_BPP:
                        warns.append(f"page {n}: JPEG at {bpp:.2f} bits per pixel ({size // 1024} KB, {w}x{h}); a re-encoded lossy source?")
                    small = _repack(obj.read_raw_bytes())
                    if small and small < size * (1 - REPACK_MIN):
                        warns.append(f"page {n}: JPEG repacks {100 - 100 * small // size}% smaller losslessly ({size // 1024} to {small // 1024} KB)")
                elif bpc == 1 and filt not in BILEVEL:
                    warns.append(f"page {n}: 1-bit image stored as {filt or 'raw'}, not JBIG2 or CCITT ({size // 1024} KB)")
                if bpc > 1 and filt != "DCTDecode":
                    warns.append(f"page {n}: {bpc}-bit {filt or 'raw'} image ({size // 1024} KB), JPEG would be smaller")
                if bpc > 1 and n not in colour_pages and "Gray" not in cs and bpc == 8:
                    warns.append(f"page {n}: colour image on a bilevel page")
                if ppi > (MAX_PPI_BILEVEL if filt in BILEVEL else MAX_PPI):
                    warns.append(f"page {n}: {ppi:.0f} ppi")
    parts = [f"{k} {v[0]} ({v[1] / 1048576:.2f} MB)" for k, v in sorted(tally.items())]
    return "images: " + ", ".join(parts), warns


def report(path, colour_pages=()):
    line, warns = audit(path, colour_pages)
    print(line, file=sys.stderr)
    for w in warns:
        print(f"WARNING: image: {w}", file=sys.stderr)
    return warns

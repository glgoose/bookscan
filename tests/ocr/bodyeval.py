"""Body-text check for OCR variants: 40 evenly spaced pages, words the macOS Dutch spell checker rejects (lower is better).
Run next to harness.py, which scores the hard spots (small marks); a variant has to win on both.
Usage: TDBEST=<dir with tessdata_best+configs> uv run --with pyobjc-framework-Cocoa python tests/ocr/bodyeval.py <book-dir> variant..."""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
from AppKit import NSSpellChecker
import harness as h

sc = NSSpellChecker.sharedSpellChecker(); sc.setLanguage_("nl")
book, names = sys.argv[1], sys.argv[2:]
pages = list(range(8, 240, 6))
tifs = [f"{book}/build/tif/{p:03d}.tif" for p in pages]
with tempfile.TemporaryDirectory() as tmp:
    for n in names:
        src = h.make_pdf(tifs, 0, tmp, f"b{n}", h.UP.get(n, 1))
        secs = h.ocr(src, f"{tmp}/{n}.pdf", h.VARIANTS[n], env=h.ENV.get(n))
        text = subprocess.run(["pdftotext", f"{tmp}/{n}.pdf", "-"], capture_output=True, text=True).stdout
        words = re.findall(r"[^\W\d_]{3,}", text)
        bad = sum(1 for w in words if sc.checkSpellingOfString_startingAt_(w, 0).length)
        print(f"{n:12s} {len(pages)} pages, {len(words)} words, {bad} flagged ({100*bad/len(words):.2f}%), {secs:.0f}s", flush=True)

"""Count words the macOS spell checker rejects, per PDF (a rough OCR error proxy).
Usage: spellcount.py [--lang nl|en|...] [--list] a.pdf b.pdf ... (default nl)"""
import re, subprocess, sys
from AppKit import NSSpellChecker
sc = NSSpellChecker.sharedSpellChecker()
args = sys.argv[1:]
lang = args[args.index("--lang") + 1] if "--lang" in args else "nl"
if not sc.setLanguage_(lang): sys.exit(f"spellcount: no spell checker for {lang!r}")
files = [a for k, a in enumerate(args) if not a.startswith("--") and (k == 0 or args[k - 1] != "--lang")]
for f in files:
    text = subprocess.run(["pdftotext", f, "-"], capture_output=True, text=True).stdout
    text = re.sub(r"(\w)-\n+(?=\w)", r"\1", text)  # join words hyphenated at a line end
    words = re.findall(r"[^\W\d_]{3,}", text)
    uniq = sorted(set(words))
    bad = {w for w in uniq if sc.checkSpellingOfString_startingAt_(w, 0).length}
    n_bad = sum(1 for w in words if w in bad)
    if "--list" in sys.argv: print(" ".join(sorted(bad)))
    print(f"{f.split('/')[-1]}: {len(words)} words, {n_bad} flagged ({100*n_bad/len(words):.2f}%), {len(bad)} distinct")

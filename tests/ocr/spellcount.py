"""Count words the macOS Dutch spell checker rejects, per PDF (a rough OCR error proxy). Usage: spellcount.py a.pdf b.pdf ..."""
import re, subprocess, sys
from AppKit import NSSpellChecker
sc = NSSpellChecker.sharedSpellChecker()
sc.setLanguage_("nl")
for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
    text = subprocess.run(["pdftotext", f, "-"], capture_output=True, text=True).stdout
    text = re.sub(r"(\w)-\n+(?=\w)", r"\1", text)  # join words hyphenated at a line end
    words = re.findall(r"[^\W\d_]{3,}", text)
    uniq = sorted(set(words))
    bad = {w for w in uniq if sc.checkSpellingOfString_startingAt_(w, 0).length}
    n_bad = sum(1 for w in words if w in bad)
    if "--list" in sys.argv: print(" ".join(sorted(bad)))
    print(f"{f.split('/')[-1]}: {len(words)} words, {n_bad} flagged ({100*n_bad/len(words):.2f}%), {len(bad)} distinct")

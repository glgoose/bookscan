"""Contact sheet of a random sample of distinct spell-checker flags: crop of the page image next to the OCR text.
Usage: flagsheet.py book.pdf out.png [n=40] [seed=1]"""
import random, re, subprocess, sys
import fitz
from AppKit import NSSpellChecker
from PIL import Image, ImageDraw, ImageFont
pdf, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
sc = NSSpellChecker.sharedSpellChecker(); sc.setLanguage_("nl")
text = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
text = re.sub(r"(\w)-\n+(?=\w)", r"\1", text)
bad = {w for w in set(re.findall(r"[^\W\d_]{3,}", text)) if sc.checkSpellingOfString_startingAt_(w, 0).length}
doc = fitz.open(pdf)
where = {}
for pn, page in enumerate(doc):
    for x0, y0, x1, y1, w, *_ in page.get_text("words"):
        t = re.sub(r"[^\w]", "", w)
        if t in bad: where.setdefault(t, (pn, (x0, y0, x1, y1), w))
cand = sorted(where)
pick = random.sample(cand, min(n, len(cand)))
print(f"{len(bad)} distinct flagged, {len(cand)} located, sample {len(pick)}")
tiles = []
for t in pick:
    pn, (x0, y0, x1, y1), w = where[t]
    page = doc[pn]
    clip = fitz.Rect(x0 - 40, y0 - 4, x1 + 40, y1 + 4)
    pm = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip, colorspace=fitz.csGRAY)
    im = Image.frombytes("L", (pm.width, pm.height), pm.samples).convert("RGB")
    tile = Image.new("RGB", (560, 110), "white"); im.thumbnail((560, 70)); tile.paste(im, (0, 0))
    d = ImageDraw.Draw(tile); f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    d.text((4, 78), f"p{pn+1}  OCR: {w}", fill="red", font=f)
    tiles.append(tile)
cols = 2; rows = (len(tiles) + 1) // 2
sheet = Image.new("RGB", (cols * 570, rows * 115), "white")
for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * 570, (i // cols) * 115))
sheet.save(out)

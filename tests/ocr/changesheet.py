"""Crop sheets of words an OCR correction changed, for judging each change on the page image.
  changesheet.py <changes.tsv> <tif-dir> <out-prefix> [held-out|gold|all] [per-sheet=20]
changes.tsv: page x0 y0 x1 y1 old oldconf new newconf (bbox in px of build/tif; old '' = inserted word).
Writes <out-prefix>-NN.png and <out-prefix>.tsv (n, page, old, new) so a judge can answer per number."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).parent))
from gold import GOLD, HELD_OUT

src, tif, out = sys.argv[1:4]
which = sys.argv[4] if len(sys.argv) > 4 else "held-out"
per = int(sys.argv[5]) if len(sys.argv) > 5 else 20
keep = {"held-out": set(HELD_OUT), "gold": set(GOLD), "all": set(range(1, 10000))}[which]
rows = [l.rstrip("\n").split("\t") for l in open(src, encoding="utf-8")]
rows = sorted((r for r in rows if int(r[0]) in keep), key=lambda r: (int(r[0]), int(r[2]), int(r[1])))
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
W, H = 760, 150
with open(f"{out}.tsv", "w", encoding="utf-8") as f:
    for k, r in enumerate(rows, 1): f.write(f"{k}\t{r[0]}\t{r[5]}\t{r[7]}\n")
pages = {}
for s in range(0, len(rows), per):
    tiles = []
    for k, r in enumerate(rows[s:s + per], s + 1):
        p, (x0, y0, x1, y1) = int(r[0]), map(int, r[1:5])
        im = pages.setdefault(p, Image.open(f"{tif}/{p:03d}.tif").convert("L"))
        c = im.crop((max(0, x0 - 90), max(0, y0 - 12), x1 + 90, y1 + 12)).convert("RGB")
        d = ImageDraw.Draw(c); d.rectangle((x0 - max(0, x0 - 90) - 2, 10, x0 - max(0, x0 - 90) + x1 - x0 + 2, c.height - 10), outline="red", width=2)
        c.thumbnail((W, H - 40))
        t = Image.new("RGB", (W, H), "white"); t.paste(c, (0, 0))
        ImageDraw.Draw(t).text((4, H - 34), f"#{k} p{p}:  {r[5] or '(none)'}  ->  {r[7]}", fill="blue", font=font)
        tiles.append(t)
    sheet = Image.new("RGB", (2 * (W + 10), ((len(tiles) + 1) // 2) * (H + 6)), "white")
    for i, t in enumerate(tiles): sheet.paste(t, ((i % 2) * (W + 10), (i // 2) * (H + 6)))
    sheet.save(f"{out}-{s // per + 1:02d}.png")
print(f"{len(rows)} changes on {which} pages -> {out}-*.png, {out}.tsv")

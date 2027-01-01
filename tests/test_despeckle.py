"""python3 tests/test_despeckle.py: words are found in tesseract's own hOCR and in a page ocrfix rewrote; bullets and
dotted lines stay, dust goes."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from PIL import Image
from bookscan.assemble import edge_streaks
from bookscan.despeckle import clean_one, word_boxes

for q in "'\"":
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.hocr"
        f.write_text(f"<span class='ocrx_word' id='w1' title={q}bbox 1 2 3 4; x_wconf 92{q}>rights’</span> "
                     f"<span class='ocrx_word' id='w2' title={q}bbox 5 6 7 8; x_wconf 20{q}>dust</span>")
        assert word_boxes(f) == [(1, 2, 3, 4)], q
with tempfile.TemporaryDirectory() as d:
    a = np.full((1200, 1200), 255, np.uint8)
    cv2.rectangle(a, (340, 300), (500, 330), 0, -1)                       # a word, with a bullet before it
    for y in (315, 400): cv2.circle(a, (310, y), 5, 0, -1)                # the second bullet has no word
    for x in range(300, 700, 40): cv2.rectangle(a, (x, 600), (x + 8, 602), 0, -1)   # a fill-in line
    cv2.circle(a, (800, 900), 4, 0, -1)                                   # dust
    f, h, o = (Path(d) / n for n in ("p.tif", "p.hocr", "o.tif"))
    Image.fromarray(a).convert("1").save(f, dpi=(300, 300))
    h.write_text("<span class='ocrx_word' id='w1' title='bbox 340 300 500 330; x_wconf 92'>Filosofie</span>")
    clean_one((f, h, o))
    b = np.array(Image.open(o).convert("L"))
    assert (b[:850] == a[:850]).all(), "print removed"
    assert (b[850:] == 255).all(), "dust kept"
# a "]" that ends a line at the page margin is print; a dashed or long scan edge is not
a = np.zeros((1200, 1200), bool)
for x in range(900, 1060, 40): a[300:330, x:x + 20] = True
a[295:337, 1080:1087] = True
assert not edge_streaks(a, 1).any(), "bracket taken for a scan edge"
e = np.zeros_like(a)
for y in range(200, 900, 90): e[y:y + 50, 1170:1176] = True
assert (edge_streaks(a | e, 1) == e).all(), "dashed scan edge kept"
print("ok")

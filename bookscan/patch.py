"""[[patch]] in recipe.toml: replace one split page image by a page from another scan of the same book.

    [[patch]]
    page   = "p006b"                                       # key of the page in build/out (pNNNa = left, pNNNb = right)
    source = "../other-scan/build/out/p004b.png"           # cleaned, split page image of the other scan
    scale  = 1.3236                                        # source text size -> this book's text size (ratio of median text widths)

The source image is scaled, then moved so its text block starts where this book's frame for that page starts
(build/frames.json), so the page lands exactly where the damaged one sat. Run after the split, before the assembly.
Needs a previous full build (the frame). Idempotent."""
import json, os
import cv2, numpy as np


def apply_patches(patches, book_dir, out_dir, frames_path):
    if not patches: return
    pj = os.path.join(out_dir, "pages.json")
    pages = json.load(open(pj)); by = {os.path.basename(p["file"])[:-4]: p for p in pages}
    if not os.path.exists(frames_path):
        raise SystemExit("Error: [[patch]] needs a previous full build (build/frames.json) to place the page")
    ref = {f["key"]: f["ref"] for f in json.load(open(frames_path))["pages"]}
    for pt in patches:
        key = pt["page"]
        src = os.path.normpath(os.path.join(book_dir, pt["source"]))
        sp = os.path.join(os.path.dirname(src), "pages.json")
        sb = next((p["bbox"] for p in json.load(open(sp)) if os.path.basename(p["file"]) == os.path.basename(src)), None)
        if key not in by or key not in ref or not sb:
            raise SystemExit(f"Error: [[patch]] page {key}: not in this build, has no frame, or source has no text bbox")
        K = float(pt.get("scale", 1.0))
        g = cv2.imread(src, 0)
        g = cv2.resize(g, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
        h, w = cv2.imread(by[key]["file"], 0).shape          # keep the size of the page it replaces
        dx, dy = ref[key][0] - int(sb[0] * K), ref[key][1] - int(sb[1] * K)
        canvas = np.full((h, w), 255, np.uint8)
        x0, y0 = max(0, dx), max(0, dy)                      # destination window
        sx0, sy0 = max(0, -dx), max(0, -dy)                  # source window
        cw, ch = min(w - x0, g.shape[1] - sx0), min(h - y0, g.shape[0] - sy0)
        canvas[y0:y0 + ch, x0:x0 + cw] = g[sy0:sy0 + ch, sx0:sx0 + cw]
        cv2.imwrite(by[key]["file"], canvas)
        by[key]["bbox"] = [int(sb[0] * K) + dx, int(sb[1] * K) + dy, int(sb[2] * K) + dx, int(sb[3] * K) + dy]
        by[key]["skew"] = 0.0
        print(f"patch: {key} <- {os.path.basename(src)} x{K}", file=__import__('sys').stderr)
    json.dump(pages, open(pj, "w"))

"""Colour cover: the cover scan stays in colour, the body pages are bilevel. Recipe table:

    [cover]
    image    = "x-001.jpg"        # one scan of the whole cover spread, path relative to recipe.toml
    rotation = 90                 # degrees clockwise, as [scan] rotation
    front    = [1829, 25, 1666, 2418]   # crop box x, y, w, h in pixels of the ROTATED image
    back     = [113, 25, 1696, 2418]    # optional
    quality  = 88                 # JPEG quality of the crops

Front goes before the first page, back after the last. Both pages are marked as artifacts (no text layer, no
structure), so the PDF/UA check keeps passing; labels become "Cover" and "Back cover", the others shift."""
import io, subprocess
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name, String

PAGE_H = 691.68   # pt, the height of a body page at 300 dpi; the width follows the crop's ratio


def crop_jpeg(image, rotation, box, quality):
    x, y, w, h = box
    r = subprocess.run(["magick", str(image), "-rotate", str(rotation), "-crop", f"{w}x{h}+{x}+{y}", "+repage",
                        "-quality", str(quality), "jpeg:-"], capture_output=True)
    if r.returncode:
        raise SystemExit(f"Error: magick failed on the cover: {r.stderr.decode()[-300:]}")
    return r.stdout


def cover_page(pdf, jpeg, w, h):
    pw = PAGE_H * w / h
    im = pdf.make_stream(jpeg)
    im.Type, im.Subtype, im.Width, im.Height = Name.XObject, Name.Image, w, h
    im.ColorSpace, im.BitsPerComponent, im.Filter = Name.DeviceRGB, 8, Name.DCTDecode
    content = f"/Artifact BMC q {pw:.3f} 0 0 {PAGE_H:.3f} 0 0 cm /Cover Do Q EMC".encode()
    return pdf.make_indirect(Dictionary(Type=Name.Page, MediaBox=[0, 0, pw, PAGE_H],
                                        Resources=Dictionary(XObject=Dictionary(Cover=im)),
                                        Contents=pdf.make_stream(content)))


def add_cover(src, dst, cfg, base):
    from PIL import Image
    image = Path(base) / cfg["image"]
    rot, q = cfg.get("rotation", 0), cfg.get("quality", 88)
    sides = [(k, cfg[k]) for k in ("front", "back") if k in cfg]
    if not sides:
        raise SystemExit("Error: [cover] needs front and/or back")
    with pikepdf.open(src) as pdf:
        n = len(pdf.pages)
        labels = list(pdf.Root.PageLabels.Nums)
        head, tail, shift = [], [], 0
        for side, box in sides:
            jpeg = crop_jpeg(image, rot, box, q)
            w, h = Image.open(io.BytesIO(jpeg)).size
            page = pikepdf.Page(cover_page(pdf, jpeg, w, h))
            if side == "front":
                pdf.pages.insert(0, page); shift = 1
                head = [0, Dictionary(P=String("Cover"))]
            else:
                pdf.pages.append(page)
                tail = [n + shift, Dictionary(P=String("Back cover"))]
        body = []
        for i in range(0, len(labels), 2):
            body += [int(labels[i]) + shift, labels[i + 1]]
        pdf.Root.PageLabels = Dictionary(Nums=Array(head + body + tail))
        pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate)

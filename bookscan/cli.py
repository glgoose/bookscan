"""bookscan build <book-dir>: spread JPEGs -> clean single-page PDF with OCR, page labels and outline."""
import argparse, os, subprocess, sys, shutil, tomllib
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name

from .split import split
from .assemble import assemble


def error(msg):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd), file=sys.stderr, flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode:
        error(f"{cmd[0]} failed (exit {r.returncode})")


def set_labels(src, dst, start):
    """Decimal page labels, numbering `start` on the first PDF page (as the prototype labels.py)."""
    with pikepdf.open(src) as pdf:
        pdf.Root.PageLabels = Dictionary(Nums=Array([0, Dictionary(S=Name.D, St=start)]))
        pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate)


def build(book_dir, only=None, reprocess=False):
    book_dir = Path(book_dir).resolve()
    rf = book_dir / "recipe.toml"
    if not rf.is_file():
        error(f"no recipe.toml in {book_dir}")
    r = tomllib.loads(rf.read_text())
    b, sc, pf = r["book"], r["scan"], r["pdf"]
    for tool in ("img2pdf", "ocrmypdf", "pdftoc-add"):
        if not shutil.which(tool):
            error(f"{tool} not found on PATH")
    work = book_dir / "build"
    out, tif = work / "out", work / "tif"
    shutil.rmtree(tif, ignore_errors=True)
    rawdir = book_dir / sc["raw"]
    stamp = (out / "pages.json")
    newest_raw = max(p.stat().st_mtime for p in rawdir.glob("r-*.jpg"))
    if only or not stamp.exists() or stamp.stat().st_mtime < newest_raw or reprocess:
        split(str(rawdir), str(out), rot=sc.get("rotation", 270), only=only)
    else:
        print("split: reusing build/out (raw scans unchanged, --resplit to redo)", file=sys.stderr)
    assemble(str(out), str(tif), drop=sc.get("drop", []), scale=pf.get("scale", 1.0), bw_median=pf.get("bw_median", True),
             centre=pf.get("centre", True), align=pf.get("align", {}))
    tifs = sorted(str(p) for p in tif.glob("*.tif"))
    raw, ocr, lab, final = (work / n for n in ("raw.pdf", "ocr.pdf", "labelled.pdf", "final.pdf"))
    run(["img2pdf", "--pillow-limit-break", *tifs, "-o", raw])
    run(["ocrmypdf", "-l", b.get("lang", "nld"), "--output-type", "pdf", "--optimize", "3", "--jobs", os.cpu_count(),
         "--title", b["title"], "--author", b["author"], "--subject", b["subject"], "--keywords", b["keywords"], raw, ocr])
    set_labels(ocr, lab, pf["label_start"])
    run(["pdftoc-add", lab, book_dir / pf["toc"], "-o", final])
    print(final)
    return final


def main():
    ap = argparse.ArgumentParser(prog="bookscan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build", help="build the PDF from <book-dir>/recipe.toml")
    bp.add_argument("book_dir")
    bp.add_argument("--resplit", action="store_true", help="redo the split even when build/out is current")
    bp.add_argument("--only", help="comma list of spread indexes (debugging)")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.book_dir, {int(x) for x in a.only.split(",")} if a.only else None, a.resplit)


if __name__ == "__main__":
    main()

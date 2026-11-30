"""bookscan build <book-dir>: spread JPEGs -> clean single-page PDF with OCR, page labels, outline, links and tags."""
import argparse, hashlib, json, os, subprocess, sys, shutil, tomllib, urllib.request
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name

from .split import split
from .assemble import assemble
from .splice import splice
from .ocrfix import VERSION as OCRFIX


def error(msg):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd):
    shown = [str(c) for c in cmd if not str(c).endswith(".tif")]
    n = len(cmd) - len(shown)
    print("+ " + " ".join(shown) + (f"  [{n} TIFFs]" if n else ""), file=sys.stderr, flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode:
        error(f"{cmd[0]} failed (exit {r.returncode})")


ISO639_1 = {"nld": "nl", "eng": "en", "deu": "de", "fra": "fr", "spa": "es", "ita": "it", "por": "pt", "lat": "la"}
"""Tesseract language codes (ISO 639-2) to the ISO 639-1 codes PDF /Lang and dc:language use; others pass as is."""


def set_labels(src, dst, start, book):
    """Decimal page labels, numbering `start` on the first PDF page (as the prototype labels.py), and the
    document metadata from recipe [book] (title, author, subject, keywords, lang; optional publisher, year, isbn,
    rights, which go to XMP only: PDF/A-2B allows dc: but not prism:, measured 2026-11-30). Set here, not in OCR: ocrmypdf's render phase builds its own options and
    wrote an empty Info dict, and a cached ocr.pdf would keep it (2026-11-30). pikepdf mirrors XMP into Info."""
    lang = book.get("lang", "nld").split("+")[0]
    lang = ISO639_1.get(lang, lang)
    with pikepdf.open(src) as pdf:
        pdf.Root.PageLabels = Dictionary(Nums=Array([0, Dictionary(S=Name.D, St=start)]))
        pdf.Root.Lang = pikepdf.String(lang)   # ocrmypdf wrote /Lang (en) whatever the OCR language
        with pdf.open_metadata(set_pikepdf_as_editor=False) as m:
            m["dc:title"], m["dc:creator"] = book["title"], [book["author"]]
            m["dc:description"], m["pdf:Keywords"] = book["subject"], book["keywords"]
            m["dc:language"] = [lang]
            if "publisher" in book: m["dc:publisher"] = [book["publisher"]]
            if "year" in book: m["dc:date"] = [str(book["year"])]
            if "isbn" in book: m["dc:identifier"] = f"urn:isbn:{book['isbn']}"
            if "rights" in book: m["dc:rights"] = book["rights"]
        pdf.save(dst, object_stream_mode=pikepdf.ObjectStreamMode.generate)


def pdfa(path):
    """Report whether `path` passes PDF/A-2B and PDF/UA-1. veraPDF (brew install verapdf) when present: it checks
    every rule of both standards. Without it, pikepdf's PDF/A check (as ocrmypdf uses it) and no PDF/UA check."""
    if shutil.which("verapdf"):
        for flavour, name in (("2b", "PDF/A-2B"), ("ua1", "PDF/UA-1")):
            r = subprocess.run(["verapdf", "--flavour", flavour, "--format", "json", str(path)], capture_output=True, text=True)
            try:
                job = json.loads(r.stdout)["report"]["jobs"][0]
                res = job["validationResult"][0] if isinstance(job["validationResult"], list) else job["validationResult"]
            except (ValueError, KeyError, IndexError, TypeError):
                print(f"{name}: veraPDF gave no report (exit {r.returncode}) {r.stderr.strip()[-300:]}", file=sys.stderr)
                continue
            bad = [f"{x['clause']}-{x['testNumber']} x{x['failedChecks']}: {x['description'][:90]}"
                   for x in res["details"]["ruleSummaries"] if x["status"] == "failed"]
            print(f"{name} (veraPDF): {'passed' if res['compliant'] else 'FAILED'}" + "".join("\n  " + b for b in bad),
                  file=sys.stderr)
        return
    from pikepdf.pdfa import validate_written
    r = validate_written(str(path), "2b")
    print(f"PDF/A-2B: {'passed' if r.passed else 'FAILED'}" + ("" if r.passed else f" {r.findings}"), file=sys.stderr)


# tessdata_best, measured 2026-11-29 (tests/ocr): better on small marks, equal on body text. Oversampling and
# upscaling fix more small marks but add 13-15 spelling errors per 10k words of body text, so they are not used.
BEST_URL = "https://github.com/tesseract-ocr/tessdata_best/raw/main/{}.traineddata"


def best_tessdata(langs):
    """A tessdata dir with the tessdata_best models for `langs` (downloaded once to ~/.cache/bookscan) next to
    tesseract's own configs, which ocrmypdf needs in the same TESSDATA_PREFIX."""
    d = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "bookscan" / "tessdata_best"
    d.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
    stock = Path(out.split('"')[1]).resolve()
    for sub in ("configs", "tessconfigs", "pdf.ttf"):
        if not (d / sub).exists():
            src = (stock / sub).resolve()
            shutil.copytree(src, d / sub) if src.is_dir() else shutil.copy(src, d / sub)
    for lang in (*langs.split("+"), "osd"):
        f = d / f"{lang}.traineddata"
        if not f.exists():
            print(f"downloading tessdata_best {lang}", file=sys.stderr, flush=True)
            urllib.request.urlretrieve(BEST_URL.format(lang), f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)
    return d


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build(book_dir, only=None, reprocess=False, reframe=False, zotero=None, dry_run=False):
    book_dir = Path(book_dir).resolve()
    rf = book_dir / "recipe.toml"
    if not rf.is_file():
        error(f"no recipe.toml in {book_dir}")
    r = tomllib.loads(rf.read_text())
    b, sc, pf = r["book"], r["scan"], r["pdf"]
    for tool in ("img2pdf", "ocrmypdf", "pdftoc-add", "jbig2", "jbig2dec", *(["zotero-replace-pdf"] if zotero else [])):
        if not shutil.which(tool):
            error(f"{tool} not found on PATH")
    work = book_dir / "build"
    out, tif = work / "out", work / "tif"
    frames, state_f = work / "frames.json", work / "state.json"
    raw, ocr, lab, toc, final = (work / n for n in ("raw.pdf", "ocr.pdf", "labelled.pdf", "toc.pdf", "final.pdf"))
    rawdir = book_dir / sc["raw"]
    stamp = out / "pages.json"
    newest_raw = max(p.stat().st_mtime for p in rawdir.glob("r-*.jpg"))
    if only or not stamp.exists() or stamp.stat().st_mtime < newest_raw or reprocess:
        split(str(rawdir), str(out), rot=sc.get("rotation", 270), only=only)
    else:
        print("split: reusing build/out (raw scans unchanged, --resplit to redo)", file=sys.stderr)
    if reframe or not frames.exists():
        shutil.rmtree(tif, ignore_errors=True)
    rendered, locked = assemble(str(out), str(tif), drop=sc.get("drop", []), scale=pf.get("scale", 1.0),
                                bw_median=pf.get("bw_median", True), centre=pf.get("centre", True),
                                align=pf.get("align", {}), only=only, frames_path=str(frames), reframe=reframe)
    tifs = sorted(str(p) for p in tif.glob("*.tif"))
    # OCR is valid for one frame geometry and one set of OCR inputs (language, models, ocrfix). Not the rest of
    # [book]: metadata is set at the labels step, so a new recipe field must not cost an OCR run.
    ocr_key = digest(frames.read_text(), b.get("lang", "nld"), "tessdata_best", "ocrfix", OCRFIX)
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    if locked and ocr.exists() and state.get("ocr") == ocr_key:
        nums = {int(Path(t).stem) for t in rendered}
        tmp = work / "ocr.splice.pdf"
        changed = splice(ocr, tifs, tmp, pages=nums)
        os.replace(tmp, ocr)
        print(f"splice: {len(changed)} of {len(nums)} re-imaged pages changed, OCR kept", file=sys.stderr)
    else:
        if only:
            error("--only needs a previous full build with OCR (build/ocr.pdf for the current frames)")
        run(["img2pdf", "--pillow-limit-break", *tifs, "-o", raw])
        os.environ["TESSDATA_PREFIX"] = str(best_tessdata(b.get("lang", "nld")))
        # two phases with a correction between them: tesseract -> hOCR, ocrfix, hOCR -> text layer (tests/ocr/LOG.md)
        lang, jobs, hocr = b.get("lang", "nld"), os.cpu_count(), work / "hocr"
        py = Path(shutil.which("ocrmypdf")).read_text(errors="replace").splitlines()[0][2:].strip()
        phase = [py, Path(__file__).with_name("ocrphase.py")]
        shutil.rmtree(hocr, ignore_errors=True)
        run([*phase, "hocr", raw, hocr, lang, jobs])
        from .ocrfix import correct
        correct(hocr, tifs, lang, jobs)
        run([*phase, "render", hocr, ocr, jobs])
        raw.unlink()
        state_f.write_text(json.dumps({"ocr": ocr_key}))
    set_labels(ocr, lab, pf["label_start"], b)
    run(["pdftoc-add", lab, book_dir / pf["toc"], "-o", toc])
    lab.unlink()
    from .links import add_links
    linked = work / "linked.pdf"
    add_links(toc, linked, work / "hocr" / "notes.tsv", r.get("url", []), pf["label_start"])
    toc.unlink()
    from .tags import add_tags
    add_tags(linked, final, work / "hocr")
    linked.unlink()
    pdfa(final)
    from .check import acceptance
    flagged, _ = acceptance(str(final), str(work))
    if flagged:
        print(f"WARNING: pen residue on pages {flagged}", file=sys.stderr)
    print(final)
    if zotero:
        run((["zotero-replace-pdf"] + (["--dry-run"] if dry_run else []) + [zotero, final]))
    return final


def main():
    ap = argparse.ArgumentParser(prog="bookscan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cp = sub.add_parser("check", help="acceptance check on a PDF: pen residue per page (0.5 inch; --short adds a 0.2 inch run)")
    cp.add_argument("pdf")
    cp.add_argument("--short", action="store_true", help="also run the 0.2 inch short-residue check (noisy: flags pages without residue, tests/ocr/LOG.md)")
    cp.add_argument("--report-dir", default=None, help="where the contact sheet goes (default: next to the PDF)")
    bp = sub.add_parser("build", help="build the PDF from <book-dir>/recipe.toml")
    bp.add_argument("book_dir")
    bp.add_argument("--resplit", action="store_true", help="redo the split even when build/out is current")
    bp.add_argument("--reframe", action="store_true", help="recompute frames.json (page geometry) and re-run OCR")
    bp.add_argument("--zotero", metavar="ATT_KEY", help="replace this Zotero PDF attachment by the result (annotations kept)")
    bp.add_argument("--dry-run", action="store_true", help="with --zotero: only show what zotero-replace-pdf would do")
    bp.add_argument("--only", help="comma list of spread indexes to re-split and re-image (needs a previous build)")
    a = ap.parse_args()
    if a.cmd == "check":
        from .check import acceptance
        acceptance(a.pdf, a.report_dir or str(Path(a.pdf).resolve().parent), short=a.short)
        return
    if a.cmd == "build":
        build(a.book_dir, {int(x) for x in a.only.split(",")} if a.only else None, a.resplit, a.reframe, a.zotero, a.dry_run)


if __name__ == "__main__":
    main()

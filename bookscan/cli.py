"""bookscan build <book-dir>: spread JPEGs -> clean single-page PDF with OCR, page labels, outline, links and tags."""
import argparse, hashlib, json, os, subprocess, sys, shutil, time, tomllib, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pikepdf
from pikepdf import Dictionary

from . import _rules  # noqa: F401  (puts ~/projects/pdf-tools/lib on sys.path)
from scansplit import split, raw_files
from .assemble import assemble
from .splice import resplice
from .pagecache import sha
from .despeckle import clean_tifs
from .labels import nums, page_labels
from ocrfix import VERSION as OCRFIX
from llmfix import VERSION as LLMFIX, APPLY as LLMFIX_APPLY, MODEL as LLMFIX_MODEL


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


def set_labels(src, dst, labels, book):
    """Page labels (one string per page, from labels.page_labels), and the document metadata from recipe [book] (title,
    author, subject, keywords, lang; optional publisher, year, isbn, rights, which go to XMP only: PDF/A-2B
    allows dc: but not prism:, measured 2026-11-30). Set here, not in OCR: ocrmypdf's render phase builds its
    own options and wrote an empty Info dict, and a cached ocr.pdf would keep it (2026-11-30). pikepdf mirrors
    XMP into Info."""
    lang = book.get("lang", "nld").split("+")[0]
    lang = ISO639_1.get(lang, lang)
    with pikepdf.open(src) as pdf:
        pdf.Root.PageLabels = Dictionary(Nums=nums(labels))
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
    """Report whether `path` passes PDF/A-2A and PDF/UA-1. veraPDF (brew install verapdf) when present: it checks
    every rule of both standards. Without it, pikepdf's PDF/A check (as ocrmypdf uses it), which knows level b only,
    and no PDF/UA check."""
    if shutil.which("verapdf"):
        names = (("2a", "PDF/A-2A"), ("ua1", "PDF/UA-1"))
        with ThreadPoolExecutor() as ex:
            runs = list(ex.map(lambda f: subprocess.run(["verapdf", "--flavour", f[0], "--format", "json", str(path)],
                                                        capture_output=True, text=True), names))
        for (flavour, name), r in zip(names, runs):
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
    print(f"PDF/A-2B (pikepdf, level a needs veraPDF): {'passed' if r.passed else 'FAILED'}" + ("" if r.passed else f" {r.findings}"), file=sys.stderr)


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


class Clock:
    """Seconds per step of a build, printed at the end: says where the time goes before anyone starts speeding it up."""
    def __init__(self): self.t, self.steps = time.time(), []

    def __call__(self, step):
        now = time.time(); self.steps.append((step, now - self.t)); self.t = now

    def report(self):
        print(f"time: {sum(s for _, s in self.steps):.0f} s (" + ", ".join(f"{n} {s:.0f}" for n, s in self.steps if s >= .5) + ")", file=sys.stderr)


def build(book_dir, only=None, reprocess=False, reframe=False, zotero=None, dry_run=False, draft=False):
    """draft: build/draft.pdf without averaged letters and without the veraPDF check, to look at while working on a
    recipe or a rule; build/final.pdf is not touched."""
    clock = Clock()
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
    if draft:
        final = work / "draft.pdf"
    rawdir = book_dir / sc["raw"]
    stamp = out / "pages.json"
    newest_raw = max(os.path.getmtime(f) for f in raw_files(str(rawdir)))
    if only or not stamp.exists() or stamp.stat().st_mtime < newest_raw or reprocess:
        split(str(rawdir), str(out), rot=sc.get("rotation", 270), only=only,
              pages=sc.get("layout", "spreads") == "pages", first_side=sc.get("first_side", 1))
    else:
        print("split: reusing build/out (raw scans unchanged, --resplit to redo)", file=sys.stderr)
    if sc.get("frame"):
        if sc["frame"] != "column":
            error('[scan] frame can only be "column"')
        from .frame import frame
        frame(out)
    from .patch import apply_patches
    apply_patches(r.get("patch", []), str(book_dir), str(out), str(frames))
    if reframe or not frames.exists():
        shutil.rmtree(tif, ignore_errors=True)
    # [pdf] render = "smooth" (low-resolution scans) with dpi, optionally glyphs = true; else the plain threshold with scale
    smooth, glyphs = pf.get("render") == "smooth", pf.get("glyphs", False)
    if pf.get("render", "smooth") != "smooth" or (glyphs or "dpi" in pf) and not smooth:
        error('[pdf] render can only be "smooth"; dpi and glyphs need it')
    K = pf.get("dpi", 600) / 300 if smooth else pf.get("scale", 1.0)
    grey = str(work / "grey") if smooth else None
    rendered, locked = assemble(str(out), str(tif), drop=sc.get("drop", []), scale=K, greydir=grey,
                                bw_median=pf.get("bw_median", True), centre=pf.get("centre", True),
                                align=pf.get("align", {}), only=only, frames_path=str(frames), reframe=reframe)
    tifs = sorted(str(p) for p in tif.glob("*.tif"))
    clock("pages")
    # OCR is valid for one frame geometry and one set of OCR inputs (language, models, ocrfix). Not the rest of
    # [book]: metadata is set at the labels step, so a new recipe field must not cost an OCR run.
    tess_key = digest(frames.read_text(), b.get("lang", "nld"), "tessdata_best")
    # [ocr] llmfix = true: Claude proofreads the hOCR after ocrfix (pdf-tools lib/llmfix.py; costs Claude usage,
    # cached per strip so a rebuild only pays for strips that changed). model = "sonnet" by default.
    oc = r.get("ocr", {})
    llm = oc.get("model", LLMFIX_MODEL) if oc.get("llmfix") else None
    # [ocr] notes = "footnotes", "endnotes" or "none": what the book has; without it ocrfix guesses (wrong on an excerpt)
    notes = oc.get("notes")
    if notes not in (None, "footnotes", "endnotes", "none"):
        error('[ocr] notes can only be "footnotes", "endnotes" or "none"')
    ocr_key = digest(tess_key, "ocrfix", OCRFIX, *(("notes", notes) if notes else ()),
                     *(("llmfix", LLMFIX, LLMFIX_APPLY, llm) if llm else ()))
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    hocr, hocr_raw = work / "hocr", work / "hocr-raw"   # hocr-raw: tesseract's output before ocrfix
    chars = work / "chars"   # letter boxes of the same run, for glyphs
    spliced = work / "splice.json"
    if locked and ocr.exists() and state.get("ocr") == ocr_key:
        nums = {int(Path(t).stem) for t in rendered}
        cleaned = clean_tifs(tifs, hocr, work / "tifclean", r.get("erase", [])); clock("despeckle")
        changed = resplice(ocr, cleaned, spliced); clock("splice")
        print(f"splice: {len(changed)} pages changed ({len(nums)} re-imaged), OCR kept", file=sys.stderr)
    else:
        if only:
            error("--only needs a previous full build with OCR (build/ocr.pdf for the current frames)")
        os.environ["TESSDATA_PREFIX"] = str(best_tessdata(b.get("lang", "nld")))
        # two phases with a correction between them: tesseract -> hOCR, ocrfix, hOCR -> text layer (tests/ocr/LOG.md)
        lang, jobs = b.get("lang", "nld"), os.cpu_count()
        py = Path(shutil.which("ocrmypdf")).read_text(errors="replace").splitlines()[0][2:].strip()
        phase = [py, Path(__file__).with_name("ocrphase.py")]
        images = sha(*tifs)   # after --reframe the frames can be the same and the page images not
        if state.get("tess") == tess_key and (locked or state.get("images") == images) and hocr.is_dir() and hocr_raw.is_dir():
            # only ocrfix changed: start again from tesseract's hOCR (about 3 of 8 min on 244 pages)
            for f in hocr_raw.glob("*.hocr"): shutil.copy2(f, hocr / f.name)
            print("ocr: tesseract hOCR reused (frames and language unchanged), ocrfix rerun", file=sys.stderr)
        else:
            run(["img2pdf", "--pillow-limit-break", *tifs, "-o", raw])
            shutil.rmtree(hocr, ignore_errors=True); shutil.rmtree(hocr_raw, ignore_errors=True)
            conf = work / "letterboxes"; conf.write_text("hocr_char_boxes 1\n")
            run([*phase, "hocr", raw, hocr, lang, jobs, *([conf] if glyphs else [])])
            conf.unlink(); shutil.rmtree(chars, ignore_errors=True)
            if glyphs:
                from .glyphs import take_letters
                take_letters(hocr, chars)
            hocr_raw.mkdir()
            for f in hocr.glob("*_ocr_hocr.hocr"): shutil.copy2(f, hocr_raw / f.name)
            raw.unlink()
            state_f.write_text(json.dumps({"tess": tess_key, "images": images}))   # now: a failing ocrfix must not cost this run
            clock("tesseract")
        from ocrfix import correct
        correct(hocr, tifs, lang, jobs, notes)
        if llm:
            from llmfix import proofread
            proofread(hocr, tifs, lang, pages=None, model=llm)
        clock("ocrfix")
        run([*phase, "render", hocr, ocr, jobs]); clock("text layer")
        cleaned = clean_tifs(tifs, hocr, work / "tifclean", r.get("erase", [])); clock("despeckle")   # after OCR: OCR words protect footnote numbers
        resplice(ocr, cleaned, spliced); clock("splice")
        state_f.write_text(json.dumps({"ocr": ocr_key, "tess": tess_key, "images": images}))
    labels = page_labels(pf, hocr, len(tifs))
    set_labels(ocr, lab, labels, b)
    toc_auto = False
    if pf.get("toc"):
        run(["pdftoc-add", lab, book_dir / pf["toc"], "-o", toc])
        lab.unlink()
    else:   # a new book without toc.tsv: chapter headings from type size, a draft to copy and correct
        from .headings import auto_toc
        if toc_auto := bool(auto_toc(hocr, labels, work / "toc.auto.tsv")):
            run(["pdftoc-add", lab, work / "toc.auto.tsv", "-o", toc])
            lab.unlink()
        else:
            os.replace(lab, toc)
    from .links import add_links
    linked = work / "linked.pdf"
    add_links(toc, linked, work / "hocr" / "notes.tsv", r.get("url", []), labels, toc_auto, pf.get("contents"))
    toc.unlink()
    from .tags import add_tags
    if "cover" in r:   # colour cover pages (cover.py), added last so links, tags and outline are already in place
        from .cover import add_cover
        tagged = work / "tagged.pdf"
        add_tags(linked, tagged, work / "hocr")
        add_cover(tagged, final, r["cover"], book_dir)
        tagged.unlink()
    else:
        add_tags(linked, final, work / "hocr")
    linked.unlink()
    clock("labels, outline, links, tags")
    if glyphs and not draft:
        from .glyphs import embed, encode
        lang = b.get("lang", "nld")
        os.environ["TESSDATA_PREFIX"] = str(best_tessdata(lang))
        embed(final, cleaned, encode(cleaned, grey, K, lang, work / "glyphs", chars)); clock("letters")
    if not draft:
        pdfa(final); clock("veraPDF")
    from .check import acceptance
    flagged, _ = acceptance(str(final), str(work))
    if flagged:
        print(f"WARNING: pen residue on pages {flagged}", file=sys.stderr)
    from .images import report
    with pikepdf.open(final) as pf_:
        n_pages = len(pf_.pages)
    report(str(final), {1, n_pages} if "cover" in r else ())
    clock("checks"); clock.report()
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
    bp.add_argument("--draft", action="store_true", help="quick look: write build/draft.pdf without averaged letters and without the veraPDF check; build/final.pdf stays")
    bp.add_argument("--only", help="comma list of spread indexes to re-split and re-image (needs a previous build)")
    dp = sub.add_parser("dpi", help="measure on sample pages which dpi is worth its size (render = \"smooth\")")
    dp.add_argument("book_dir")
    a = ap.parse_args()
    if a.cmd == "dpi":
        from .dpi import sweep
        sweep(a.book_dir)
        return
    if a.cmd == "check":
        from .check import acceptance
        acceptance(a.pdf, a.report_dir or str(Path(a.pdf).resolve().parent), short=a.short)
        from .images import report
        with pikepdf.open(a.pdf) as d_:
            report(a.pdf, {1, len(d_.pages)})   # a cover may be in colour
        return
    if a.cmd == "build":
        if a.draft and a.zotero:
            error("--draft is for looking, not for --zotero")
        build(a.book_dir, {int(x) for x in a.only.split(",")} if a.only else None, a.resplit, a.reframe, a.zotero, a.dry_run, a.draft)


if __name__ == "__main__":
    main()

"""ocrmypdf in two phases, run with ocrmypdf's own interpreter (it is not a dependency of bookscan):
  ocrphase.py hocr <raw.pdf> <work-dir> <lang> <jobs> <title> <author> <subject> <keywords>
  ocrphase.py render <work-dir> <out.pdf> <jobs>
The work dir keeps one hOCR file per page (NNNNNN_ocr_hocr.hocr, boxes in pixels of the page image), which
bookscan.ocrfix corrects between the phases. Same options as a one-shot `ocrmypdf --output-type pdf --optimize 3`;
measured 2026-11-30 on Rummens: identical text layer and page images, same wall time (tests/ocr/LOG.md)."""
import sys
from pathlib import Path

from ocrmypdf.api import _hocr_to_ocr_pdf, _pdf_to_hocr

if __name__ == "__main__":
    if sys.argv[1] == "hocr":
        raw, wd, lang, jobs, title, author, subject, keywords = sys.argv[2:10]
        Path(wd).mkdir(parents=True, exist_ok=True)
        _pdf_to_hocr(Path(raw), Path(wd), language=lang.split("+"), jobs=int(jobs), output_type="pdf",
                     title=title, author=author, subject=subject, keywords=keywords)
    elif sys.argv[1] == "render":
        wd, out, jobs = sys.argv[2:5]
        _hocr_to_ocr_pdf(Path(wd), Path(out), optimize=3, jobs=int(jobs))
    else:
        sys.exit(f"Error: unknown phase {sys.argv[1]}")

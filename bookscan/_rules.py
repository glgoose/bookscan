"""Import shim: the rules live in ~/projects/pdf-tools/lib (scanrules, pdfquality, tocdraft), shared with pdfdespeckle and pdfgrade."""
import os, sys
from pathlib import Path

sys.path.insert(0, os.environ.get("PDF_TOOLS_LIB", str(Path.home() / "projects" / "pdf-tools" / "lib")))
from scanrules import *  # noqa: E402,F401,F403
from scanrules import pen_mask, grey_strokes, speck_mask  # noqa: E402,F401

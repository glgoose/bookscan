"""Import shim: the rules live in ~/projects/pdf-tools/lib (scanrules, pdfquality, tocdraft), shared with pdfdespeckle and pdfgrade."""
import os, sys
from pathlib import Path

_LIB = os.environ.get("PDF_TOOLS_LIB", str(Path.home() / "projects" / "pdf-tools" / "lib"))
sys.path.insert(0, _LIB)
# the build also runs pdf-tools commands (pdftoc-add): its bin/ beside lib/, so a non-interactive shell finds them
os.environ["PATH"] = str(Path(_LIB).parent / "bin") + os.pathsep + os.environ.get("PATH", "")
from scanrules import *  # noqa: E402,F401,F403
from scanrules import pen_mask, grey_strokes, speck_mask  # noqa: E402,F401

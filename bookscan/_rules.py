"""Import shim: the rules live in ~/dotfiles/lib/python/scanrules.py, shared with pdfdespeckle."""
import os, sys
from pathlib import Path

sys.path.insert(0, os.environ.get("DOTFILES_LIB", str(Path.home() / "dotfiles" / "lib" / "python")))
from scanrules import *  # noqa: E402,F401,F403
from scanrules import pen_mask, grey_strokes, speck_mask  # noqa: E402,F401

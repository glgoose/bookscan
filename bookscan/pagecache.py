"""Skip the work of a page whose inputs did not change since the last build.
A page's key covers everything its result depends on: the input files and settings of that page, and the source of the
code that makes it, so a changed rule is never hidden by an old result. The output files are hashed too: one that is
missing, cut off or edited is made again. Two builds of one book gave identical files (105 pages, 2027-01-01), which
is what makes this safe; a step that is not repeatable must not use it.
The store is a JSON file in build/; deleting it only costs time."""
import hashlib, json, os, sys
from pathlib import Path

import cv2, numpy


def sha(*paths):
    h = hashlib.sha256()
    for p in paths:
        data = Path(p).read_bytes(); h.update(len(data).to_bytes(8, "big")); h.update(data)
    return h.hexdigest()[:24]


def source(*modules):
    """Hash of the source of these modules (names in sys.modules) and the versions of the image libraries."""
    return sha(*(sys.modules[m].__file__ for m in modules)) + cv2.__version__ + numpy.__version__


class PageCache:
    def __init__(self, store, code):
        self.store, self.code = Path(store), code
        try: self.old = json.loads(self.store.read_text())
        except (OSError, ValueError): self.old = {}
        self.new = {}

    def key(self, inputs, *settings):
        return hashlib.sha256(json.dumps([self.code, sha(*inputs), settings], default=str).encode()).hexdigest()[:24]

    def get(self, name, key):
        """The stored result of `name`, or None when it has to be made again."""
        e = self.old.get(name)
        if not e or e["key"] != key or not all(os.path.exists(f) and sha(f) == v for f, v in self.files(e).items()):
            return None
        self.new[name] = e
        return e["result"]

    def files(self, e):
        return {self.store.parent / f: v for f, v in e["files"].items()}   # relative, so a book folder can move

    def put(self, name, key, outputs, result):
        self.new[name] = {"key": key, "result": result, "files": {os.path.relpath(f, self.store.parent): sha(f) for f in outputs}}

    def save(self, keep_old=False):
        tmp = self.store.with_suffix(".part")
        tmp.write_text(json.dumps({**(self.old if keep_old else {}), **self.new})); os.replace(tmp, self.store)

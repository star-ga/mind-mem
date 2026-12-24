# Copyright 2026 STARGA, Inc.
"""The code of the child process of a CLI entry run (see ``tests/_f6_sweep.py``): its hooks record the same pins."""

from __future__ import annotations

import inspect

import _header_reads
from _f6_order import handed, src_name

CHILD = (
    "import importlib, json, os, runpy, sys\n"
    + inspect.getsource(src_name)
    + inspect.getsource(handed)
    + """
src = os.environ.pop("F6_SRC")
watch = set(json.load(open(os.environ.pop("F6_WATCH"), encoding="utf-8")))
index = os.environ.pop("F6_INDEX")
out = os.environ.pop("F6_OUT")
rec = {"opens": [], "built": [], "readers": [], "kdf": 0, "events": []}
HEADER_RULEPASS = ("block_parser.py", "encryption.py", "block_create.py", "file_share.py", "sealed_index.py", "sealed_text.py")
def frame(past=()):
    f = sys._getframe(2)
    while f is not None:
        name = src_name(os.path.realpath(f.f_code.co_filename), src)
        if name and name not in past and not (past and handed(name, f, src)):
            return name + ":" + f.f_code.co_name
        f = f.f_back
    return "<outside src>"
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if in_header_read(sys._getframe(1)):
            rec["headers"].append([p, args[2] if len(args) > 2 else None])
        elif p in watch:
            rec["opens"].append([p, frame(PASS)])
            rec["events"].append(["open", p, frame(PASS)])
        elif p == index:
            rec["opens"].append([p, "<index>"])
sys.addaudithook(hook)
import atexit
atexit.register(lambda: open(out, "w", encoding="utf-8").write(json.dumps(rec)))
from mind_mem.block_store import MarkdownBlockStore
_init = MarkdownBlockStore.__init__
def init(self, *a, **kw):
    rec["built"].append(frame())
    _init(self, *a, **kw)
MarkdownBlockStore.__init__ = init
import mind_mem.storage as storage
_store = storage.corpus_store
def corpus_store(*a, **kw):
    rec["readers"].append(frame(("storage/corpus_files.py", "storage/__init__.py")))
    return _store(*a, **kw)
storage.corpus_store = corpus_store
_local = storage._local_store
def local_store(workspace, backend, *, root=None):
    rec["events"].append(["start", os.path.realpath(root or workspace), frame(("storage/corpus_files.py", "storage/__init__.py"))])
    return _local(workspace, backend, root=root)
storage._local_store = local_store
import mind_mem.storage.corpus_files as corpus_files
_shared = corpus_files._shared
def shared(workspace, root, read):
    rec["events"].append(["shared", os.path.realpath(root or workspace), frame(("storage/corpus_files.py", "storage/__init__.py"))])
    return _shared(workspace, root, read)
corpus_files._shared = shared
import mind_mem.encryption as encryption
_kdf = encryption._pbkdf2
def kdf(*a, **kw):
    rec["kdf"] += 1
    return _kdf(*a, **kw)
encryption._pbkdf2 = kdf
kind, target = sys.argv[1], sys.argv[2]
sys.argv = [target, *sys.argv[3:]]
if kind == "module":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    module, func = target.split(":")
    sys.exit(getattr(importlib.import_module(module), func)())
"""
)
CHILD = CHILD.replace("HEADER_RULE", _header_reads.CHILD.lstrip("\n"))

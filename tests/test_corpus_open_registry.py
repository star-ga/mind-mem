"""Every direct read, copy and replace of a file in src is reviewed: a corpus file goes through corpus_open.

On Windows an open of a corpus file while another process replaces it, and a
replace while a reader holds it open, are refused for a moment.
:mod:`mind_mem.corpus_open` waits through that refusal, so a read or a replace
of a corpus file goes through it. Every other direct ``open`` for reading and
every ``os.replace``, ``os.rename``, ``shutil.move`` and file copy in src is listed in
``tests/fixtures/corpus_open_registry.json`` with the reason that its file is
not a corpus file. A new site, or a count that changed, is red until it is
routed or listed with its reason. The replace side is also held by the write
registry: a replace classed as a corpus write lives in corpus_open only.
"""

from __future__ import annotations

import ast
import collections
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "tests" / "fixtures" / "corpus_open_registry.json"
REPLACES = frozenset({"os.replace", "os.rename", "shutil.move"})
COPIES = frozenset({"shutil.copy", "shutil.copy2", "shutil.copyfile"})  # each reads its source file


def scan(root: Path) -> collections.Counter[str]:
    """``{file::owner::call: count}`` of every direct read open and replace below *root*/src/mind_mem."""
    found: collections.Counter[str] = collections.Counter()
    base = root / "src" / "mind_mem"
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel == "src/mind_mem/corpus_open.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner: dict[int, str] = {}

        def walk(node: ast.AST, name: str) -> None:
            for child in ast.iter_child_nodes(node):
                here = name
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    here = f"{name}.{child.name}" if name else child.name
                owner[id(child)] = here
                walk(child, here)

        walk(tree, "")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else ast.unparse(func) if isinstance(func, ast.Attribute) else ""
            if name in ("open", "io.open", "builtins.open"):
                mode = ast.unparse(node.args[1]) if len(node.args) > 1 else "'r'"
                for keyword in node.keywords:
                    if keyword.arg == "mode":
                        mode = ast.unparse(keyword.value)
                mode = mode.strip("'\"")
                if any(c in mode for c in "wax+"):
                    continue  # a write: the write registry judges it
                call = "open(rb)" if "b" in mode else "open"
            elif name in REPLACES or name in COPIES:
                call = name
            else:
                continue
            found[f"{rel}::{owner.get(id(node)) or '<module>'}::{call}"] += 1
    return found


def test_every_direct_read_open_and_replace_in_src_is_listed_with_its_reason() -> None:
    listed = json.loads(REGISTRY.read_text(encoding="utf-8"))
    found = scan(ROOT)
    new = {k: n for k, n in found.items() if k not in listed}
    changed = {k: (listed[k]["count"], n) for k, n in found.items() if k in listed and listed[k]["count"] != n}
    stale = sorted(k for k in listed if k not in found)
    assert not new and not changed and not stale, (
        "route a read or a replace of a corpus file through mind_mem.corpus_open; list any other with its reason in "
        f"{REGISTRY.name}: new {new}, changed (listed, found) {changed}, stale {stale}"
    )
    assert all(isinstance(v.get("reason"), str) and v["reason"].strip() for v in listed.values())


def test_a_new_direct_read_of_a_corpus_file_is_red(tmp_path: Path) -> None:
    """Positive control: a planted direct open in a copy of src shows up as new."""
    planted = tmp_path / "src" / "mind_mem"
    planted.mkdir(parents=True)
    (planted / "rv_reader.py").write_text(
        "def read(path):\n    with open(path, encoding='utf-8') as fh:\n        return fh.read()\n\n\n"
        "def swap(a, b):\n    import os\n    os.replace(a, b)\n\n\ndef keep(a, b):\n    import shutil\n    shutil.copy2(a, b)\n",
        encoding="utf-8",
    )
    assert scan(tmp_path) == {
        "src/mind_mem/rv_reader.py::read::open": 1,
        "src/mind_mem/rv_reader.py::swap::os.replace": 1,
        "src/mind_mem/rv_reader.py::keep::shutil.copy2": 1,
    }


def test_a_replace_classed_as_a_corpus_write_lives_in_corpus_open_only() -> None:
    rows: dict[str, dict] = {}
    for part in sorted(glob.glob(str(ROOT / "tests" / "fixtures" / "write_raw_registry" / "*.json"))):
        rows.update(json.loads(Path(part).read_text(encoding="utf-8")))
    corpus_replaces = sorted(k for k, v in rows.items() if k.rsplit("::", 1)[-1] in REPLACES and v["class"] == "CORPUS_PRIMITIVE")
    assert corpus_replaces == ["src/mind_mem/corpus_open.py::replace_corpus::os.replace"], corpus_replaces

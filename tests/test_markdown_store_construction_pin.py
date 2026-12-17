# Copyright 2026 STARGA, Inc.
"""Pin: the plain Markdown store is built only by the store factory and inside the encrypted store.

Every other reader takes its store from :func:`mind_mem.storage.get_block_store`
or :func:`mind_mem.storage.corpus_store`, so a failed encrypted start can never
be passed by a plain store built on the side. The walk resolves names, not only
the literal: an import alias, an assignment alias, a module attribute
(``block_store.MarkdownBlockStore``), a ``getattr`` by name and a subclass (in any
module) are each the class. Any use of such a name other than an ``isinstance``
or ``issubclass`` check or a type annotation counts as a construction, because a
reference passed as a value (``functools.partial``, a factory table) constructs
later. Fail-closed: a construction outside the allowed files fails the build,
with no tunable.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
CLASS = "MarkdownBlockStore"
ALLOWED = frozenset({"storage/__init__.py", "block_store_encrypted.py"})
_CHECKS = frozenset({"isinstance", "issubclass"})


def _names(tree: ast.AST, known: set[str]) -> set[str]:
    """The names this module binds to the class or to a subclass of it."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            bound.update(a.asname or a.name for a in node.names if a.name in known)
        elif isinstance(node, ast.Assign) and _refers(node.value, known | bound):
            bound.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.ClassDef) and any(_refers(b, known | bound) for b in node.bases):
            bound.add(node.name)
    return bound


def _refers(node: ast.AST, names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        return node.attr in names
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
        return any(isinstance(a, ast.Constant) and a.value in names for a in node.args[1:2])
    return False


def _exempt(tree: ast.AST) -> set[int]:
    """ids of the nodes in an isinstance/issubclass check or a type annotation."""
    out: set[int] = set()
    for node in ast.walk(tree):
        roots: list[ast.AST] = []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CHECKS:
            roots = node.args[1:]
        elif isinstance(node, ast.AnnAssign):
            roots = [node.annotation]
        elif isinstance(node, ast.arg) and node.annotation is not None:
            roots = [node.annotation]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            roots = [node.returns]
        for root in roots:
            out.update(id(sub) for sub in ast.walk(root))
    return out


def uses(source: str, known: set[str]) -> list[int]:
    """Line numbers where *source* uses the class (by any name in *known* or bound here) other than as a check or annotation."""
    tree = ast.parse(source)
    names = known | _names(tree, known)
    exempt = _exempt(tree)
    lines = []
    for node in ast.walk(tree):
        if id(node) in exempt or isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(getattr(node, "ctx", None), ast.Load) and _refers(node, names):
            lines.append(node.lineno)
        elif isinstance(node, ast.Call) and _refers(node, names) and not _refers(node.func, names):
            lines.append(node.lineno)  # getattr(module, "MarkdownBlockStore")
    return sorted(set(lines))


def _known_names() -> set[str]:
    """The class name and every alias or subclass name bound to it anywhere in the package, to a fixpoint."""
    sources = {p: p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}
    trees = {p: ast.parse(s) for p, s in sources.items()}
    known = {CLASS}
    while True:
        grown = set().union(known, *(_names(t, known) for t in trees.values()))
        if grown == known:
            return known
        known = grown


def violations() -> dict[str, list[int]]:
    known = _known_names()
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        hits = uses(path.read_text(encoding="utf-8"), known)
        if hits and rel not in ALLOWED:
            found[rel] = hits
    return found


def test_the_plain_store_is_built_only_by_the_factory_and_the_encrypted_store() -> None:
    assert violations() == {}, "build the store through mind_mem.storage.get_block_store or corpus_store"


def test_the_allowed_files_still_hold_their_constructions() -> None:
    """The pin is not vacuous: the two allowed files construct the class today."""
    known = _known_names()
    for rel in ALLOWED:
        assert uses((SRC / rel).read_text(encoding="utf-8"), known), rel


PLANTED = {
    "direct": "from mind_mem.block_store import MarkdownBlockStore\nMarkdownBlockStore(ws)\n",
    "import alias": "from mind_mem.block_store import MarkdownBlockStore as Plain\nPlain(ws)\n",
    "assignment alias": "from .block_store import MarkdownBlockStore\nStore = MarkdownBlockStore\nStore(ws)\n",
    "module attribute": "from mind_mem import block_store\nblock_store.MarkdownBlockStore(ws)\n",
    "getattr by name": "import mind_mem.block_store as bs\ngetattr(bs, 'MarkdownBlockStore')(ws)\n",
    "subclass": "from mind_mem.block_store import MarkdownBlockStore\nclass Mine(MarkdownBlockStore):\n    pass\nMine(ws)\n",
    "partial": "import functools\nfrom mind_mem.block_store import MarkdownBlockStore\nmake = functools.partial(MarkdownBlockStore)\n",
}


def test_control_each_planted_construction_is_found() -> None:
    for label, source in PLANTED.items():
        assert uses(source, {CLASS}), f"the pin misses a planted {label} construction"


def test_control_a_check_and_an_annotation_are_not_constructions() -> None:
    source = (
        "from mind_mem.block_store import MarkdownBlockStore\n"
        "def f(s: MarkdownBlockStore) -> MarkdownBlockStore:\n"
        "    return isinstance(s, MarkdownBlockStore)\n"
    )
    assert uses(source, {CLASS}) == []


def test_control_a_planted_file_in_the_package_fails_the_pin(tmp_path, monkeypatch) -> None:
    """The whole walk goes red on a planted module, by a subclass in one module and a construction in another."""
    import shutil

    tree = tmp_path / "mind_mem"
    shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "planted_base.py").write_text(
        "from .block_store import MarkdownBlockStore\nclass Planted(MarkdownBlockStore):\n    pass\n", encoding="utf-8"
    )
    (tree / "planted_use.py").write_text("from .planted_base import Planted\nPlanted('.')\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tree)
    assert set(violations()) == {"planted_base.py", "planted_use.py"}

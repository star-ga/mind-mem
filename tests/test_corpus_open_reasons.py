"""A site left out of corpus_open is not a corpus file by its path, or says that its path is not known statically.

``tests/test_corpus_open_registry.py`` holds each direct open, copy and
replace in src with its reason. This test reads the path that each one names,
from the call itself: string constants, f-strings, ``os.path.join``, ``/`` and
``+`` on paths, and the assignments to a name in the same function or module.
A path that ends in a file of ``corpus_registry.CORPUS_RELPATHS``, or in a
``.md`` file directly inside a ``CORPUS_DIRS`` folder (what
``discover_corpus_files`` walks), is a corpus file, so its reason may not say
that it is not one. A path that this reading cannot name must say so in its
reason, with the words "path not known statically".
"""

from __future__ import annotations

import ast
import json
import posixpath

from test_corpus_open_registry import COPIES, REGISTRY, REPLACES, ROOT

from mind_mem.corpus_registry import CORPUS_DIRS, CORPUS_RELPATHS

UNKNOWN = "*"
DENIES = ("not a corpus file", "not corpus files", "not a live corpus file")
UNNAMED = "path not known statically"


def _assigned(scope: ast.AST) -> dict[str, list[ast.expr]]:
    """``name -> values`` of the plain assignments directly in *scope*, nested blocks included, nested functions not."""
    found: dict[str, list[ast.expr]] = {}
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found.setdefault(node.targets[0].id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found.setdefault(node.target.id, []).append(node.value)
        todo.extend(ast.iter_child_nodes(node))
    return found


def _shapes(node: ast.expr, scopes: list[dict[str, list[ast.expr]]], depth: int = 0) -> list[str]:
    """Every path text *node* can take, with ``*`` for a part that is not known statically."""
    if depth > 8:
        return [UNKNOWN]
    again = lambda sub: _shapes(sub, scopes, depth + 1)  # noqa: E731
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        texts = [""]
        for part in node.values:
            if isinstance(part, ast.Constant):
                pieces = [part.value]
            else:
                pieces = again(part.value) if isinstance(part, ast.FormattedValue) else [UNKNOWN]
            texts = [t + str(p) for t in texts for p in pieces]
        return texts
    if isinstance(node, ast.Name):
        for scope in scopes:
            if node.id in scope:
                return [s for value in scope[node.id] for s in again(value)]
        return [UNKNOWN]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [a + b for a in again(node.left) for b in again(node.right)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return [posixpath.join(a, b) for a in again(node.left) for b in again(node.right)]
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name in ("os.path.join", "posixpath.join", "Path", "pathlib.Path") and node.args:
            parts = [again(a) for a in node.args]
            texts = parts[0]
            for options in parts[1:]:
                texts = [posixpath.join(t, o) for t in texts for o in options]
            return texts
        if name in ("str", "os.fspath", "os.path.abspath", "os.path.realpath", "os.path.normpath") and len(node.args) == 1:
            return again(node.args[0])
    return [UNKNOWN]


def is_corpus(text: str) -> bool:
    """Whether a path text, ``*`` standing for an unknown part, can end in a corpus file."""
    parts = text.replace("\\", "/").rstrip("/").split("/")
    name, folder = parts[-1], parts[-2] if len(parts) > 1 else UNKNOWN
    for relpath in CORPUS_RELPATHS:
        corpus_folder, corpus_name = posixpath.split(relpath)
        if name == corpus_name and folder in (corpus_folder, UNKNOWN):
            return True
    return folder in CORPUS_DIRS and (name == UNKNOWN or name.endswith(".md"))


def is_unknown(text: str) -> bool:
    """Whether the file name of a path text is not known statically."""
    return UNKNOWN in text.replace("\\", "/").rstrip("/").split("/")[-1]


def _sites() -> dict[str, list[str]]:
    """``file::owner::call -> path texts`` of every listed site's path arguments."""
    out: dict[str, list[str]] = {}
    for path in sorted((ROOT / "src" / "mind_mem").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_scope = _assigned(tree)

        def visit(node: ast.AST, owner: str, scopes: list[dict[str, list[ast.expr]]]) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    here = f"{owner}.{child.name}" if owner else child.name
                    inner = [_assigned(child), *scopes] if not isinstance(child, ast.ClassDef) else scopes
                    visit(child, here, inner)
                    continue
                if isinstance(child, ast.Call):
                    func = child.func
                    name = func.id if isinstance(func, ast.Name) else ast.unparse(func) if isinstance(func, ast.Attribute) else ""
                    args: list[ast.expr] = []
                    if name in ("open", "io.open", "builtins.open"):
                        args = child.args[:1] or [k.value for k in child.keywords if k.arg == "file"]
                        mode = ast.unparse(child.args[1]) if len(child.args) > 1 else "'r'"
                        mode = next((ast.unparse(k.value) for k in child.keywords if k.arg == "mode"), mode).strip("'\"")
                        call = None if any(c in mode for c in "wax+") else "open(rb)" if "b" in mode else "open"
                    elif name in REPLACES or name in COPIES:
                        args, call = child.args[:2], name
                    else:
                        call = None
                    if call:
                        key = f"{rel}::{owner or '<module>'}::{call}"
                        out.setdefault(key, []).extend(s for a in args for s in _shapes(a, scopes))
                visit(child, owner, scopes)

        visit(tree, "", [module_scope])
    return out


def test_no_site_whose_path_is_a_corpus_file_says_that_it_is_not_one() -> None:
    listed = json.loads(REGISTRY.read_text(encoding="utf-8"))
    sites = _sites()
    wrong = {k: [t for t in sites.get(k, []) if is_corpus(t)] for k, v in listed.items() if any(d in v["reason"] for d in DENIES)}
    assert {k: v for k, v in wrong.items() if v} == {}


def test_a_site_whose_path_is_not_known_statically_says_so() -> None:
    listed = json.loads(REGISTRY.read_text(encoding="utf-8"))
    sites = _sites()
    silent = sorted(k for k, v in listed.items() if any(is_unknown(t) for t in sites.get(k, [])) and UNNAMED not in v["reason"])
    assert silent == []


def test_the_reading_of_a_path_names_corpus_files_and_unknown_parts() -> None:
    """Positive controls for the reading itself."""
    tree = ast.parse(
        "ws = root\nBASE = 'intelligence'\n"
        "a = os.path.join(ws, BASE, 'SIGNALS.md')\nb = f'{ws}/decisions/{name}.md'\nc = Path(ws) / 'memory' / 'state.json'\n"
        "d = ws + '/tasks/TASKS.md'\ne = path\n"
    )
    scope = _assigned(tree)
    shape = {n: _shapes(scope[n][0], [scope]) for n in "abcde"}
    assert shape["a"] == ["*/intelligence/SIGNALS.md"] and is_corpus(shape["a"][0])
    assert shape["b"] == ["*/decisions/*.md"] and is_corpus(shape["b"][0]) and is_unknown(shape["b"][0])
    assert shape["c"] == ["*/memory/state.json"] and not is_corpus(shape["c"][0]) and not is_unknown(shape["c"][0])
    assert is_corpus(shape["d"][0]) and shape["e"] == ["*"] and is_unknown("*") and not is_corpus("*")
    assert not is_corpus("*/maintenance/DECISIONS.md") and is_corpus("DECISIONS.md")  # a known other folder is not the corpus one

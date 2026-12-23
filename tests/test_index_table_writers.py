# Copyright 2026 STARGA, Inc.
"""One writer for the recall index tables: ``sqlite_index.py``.

A second writer of ``blocks``, the ``blocks_fts`` tables or ``ns_blocks``
can skip the admission step of the index build, and a withheld block it
writes is then served. ``mm doctor --rebuild-cache`` held such a copy. This
test reads every string of every source file under ``src/`` (a statement
split over several lines, in one string or in adjacent strings, is one
string to the parser) and finds each INSERT, REPLACE, DELETE or UPDATE on
those tables by name.

Allowed: ``sqlite_index.py`` (the index builder), and by file a table of
another database that has the same name. ``v4/block_kinds.py`` writes the
``blocks`` table of the v4 side store ``<workspace>/index.db``, not the
recall index. A PostgreSQL table carries its schema (``{s}.blocks``) and
does not match.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
ALLOWED = {"sqlite_index.py", "v4/block_kinds.py"}
#: A file that may only remove index rows: a DELETE serves nothing, so it cannot skip the admission step.
#: ``sealed_index.py`` removes the rows of a file before it is sealed and writes no row.
DELETE_ONLY = {"sealed_index.py"}
_WRITE = re.compile(
    r"\b(?:(?:INSERT(?:\s+OR\s+\w+)?|REPLACE)\s+INTO|DELETE\s+FROM|UPDATE)\s+[\"'`]?(?<![.\w])(blocks|blocks_fts\w*|ns_blocks)\b",
    re.IGNORECASE,
)


def _strings(tree: ast.AST) -> list[tuple[int, str]]:
    """Each string of *tree* with its first line; an f-string keeps its literal parts.

    A string that is a statement alone (a docstring) is prose, never run, and is left out.
    """
    out = []
    parts = {id(v) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for v in node.values}
    parts |= {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in parts:
            out.append((node.lineno, node.value))
        elif isinstance(node, ast.JoinedStr):
            out.append((node.lineno, "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)))
    return out


def index_table_writes(root: Path) -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in ALLOWED:
            continue
        for lineno, text in _strings(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if (hit := _WRITE.search(text)) and not (rel in DELETE_ONLY and hit.group(0).upper().startswith("DELETE")):
                found.append(f"{rel}:{lineno}: {' '.join(hit.group(0).split())}")
    return sorted(found, key=lambda f: (f.split(":")[0], int(f.split(":")[1])))


def test_no_module_but_the_index_builder_writes_an_index_table() -> None:
    assert (SRC / "sqlite_index.py").is_file()  # control: the tree is the package
    assert index_table_writes(SRC) == []


def test_the_search_finds_a_planted_writer(tmp_path: Path) -> None:
    """Control: each table and statement form, planted in a file, is found."""
    lines = [
        'conn.execute("INSERT OR REPLACE INTO blocks (id) VALUES (?)")',
        'sq.execute("DELETE FROM blocks_fts WHERE block_id = ?", (bid,))',
        'conn.execute("INSERT INTO blocks_fts_withheld (block_id) VALUES (?)")',
        'conn.execute("UPDATE ns_blocks SET status = ?")',
        'conn.execute("""INSERT INTO',
        '    blocks (id) VALUES (?)""")',
        'conn.execute("INSERT INTO "',
        '             "blocks_fts (block_id) VALUES (?)")',
        'conn.execute(f"REPLACE INTO blocks (id) VALUES ({marks})")',
        '"""Prose: the old copy ran DELETE FROM',
        'blocks, so a docstring is not a write."""',
    ]
    (tmp_path / "planted.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "store.py").write_text('q = "INSERT INTO {s}.blocks (id) VALUES (%s)"\n', encoding="utf-8")
    (tmp_path / "sealed_index.py").write_text(
        'a = "DELETE FROM blocks WHERE id = ?"\nb = "INSERT INTO blocks (id) VALUES (?)"\n', encoding="utf-8"
    )
    (tmp_path / "v4").mkdir()
    (tmp_path / "v4" / "block_kinds.py").write_text('q = "INSERT INTO blocks (id) VALUES (?)"\n', encoding="utf-8")
    found = index_table_writes(tmp_path)
    assert [f.split(":")[1] for f in found if f.startswith("planted.py:")] == ["1", "2", "3", "4", "5", "7", "9"], found
    assert [f for f in found if not f.startswith("planted.py:")] == ["sealed_index.py:2: INSERT INTO blocks"], found


def test_the_allowed_file_writes_another_database() -> None:
    """The allow-list entry names the v4 side store, not the recall index."""
    text = (SRC / "v4" / "block_kinds.py").read_text(encoding="utf-8")
    assert '"index.db"' in text
    assert "recall.db" not in text.replace("``.mind-mem-index/recall.db``", "")

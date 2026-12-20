# Copyright 2026 STARGA, Inc.
"""One writer for the recall index tables: ``sqlite_index.py``.

A second writer of ``blocks``, the ``blocks_fts`` tables or ``ns_blocks``
can skip the admission step of the index build, and a withheld block it
writes is then served. ``mm doctor --rebuild-cache`` held such a copy. This
test reads every source file under ``src/`` and finds each INSERT, DELETE or
UPDATE on those tables by name.

Allowed: ``sqlite_index.py`` (the index builder), and by file a table of
another database that has the same name. ``v4/block_kinds.py`` writes the
``blocks`` table of the v4 side store ``<workspace>/index.db``, not the
recall index. A PostgreSQL table carries its schema (``{s}.blocks``) and
does not match.
"""

from __future__ import annotations

import re
from pathlib import Path

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
ALLOWED = {"sqlite_index.py", "v4/block_kinds.py"}
_WRITE = re.compile(
    r"\b(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|DELETE\s+FROM|UPDATE)\s+[\"'`]?(?<![.\w])(blocks|blocks_fts\w*|ns_blocks)\b",
    re.IGNORECASE,
)


def index_table_writes(root: Path) -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in ALLOWED:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _WRITE.search(line):
                found.append(f"{rel}:{lineno}: {line.strip()}")
    return found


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
    ]
    (tmp_path / "planted.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "store.py").write_text('q = "INSERT INTO {s}.blocks (id) VALUES (%s)"\n', encoding="utf-8")
    (tmp_path / "v4").mkdir()
    (tmp_path / "v4" / "block_kinds.py").write_text('q = "INSERT INTO blocks (id) VALUES (?)"\n', encoding="utf-8")
    found = index_table_writes(tmp_path)
    assert [f.split(":")[1] for f in found] == ["1", "2", "3", "4"], found
    assert all(f.startswith("planted.py:") for f in found), found


def test_the_allowed_file_writes_another_database() -> None:
    """The allow-list entry names the v4 side store, not the recall index."""
    text = (SRC / "v4" / "block_kinds.py").read_text(encoding="utf-8")
    assert '"index.db"' in text
    assert "recall.db" not in text.replace("``.mind-mem-index/recall.db``", "")

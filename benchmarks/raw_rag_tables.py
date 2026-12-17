# Copyright 2026 STARGA, Inc.
"""Find benchmark tables that list a mind-mem result, and whether each carries a Raw-RAG row.

Every table that lists a mind-mem result must carry a Raw-RAG baseline row
from the same run. This module only finds the tables; the test that holds
the rule, with its pending list of tables still to be filled, is
``tests/test_raw_rag_tables.py``.

Scanned: ``README.md``, ``docs/benchmarks.md`` and every scorecard under
``docs/benchmarks/``. A table counts as a result table when its header, or
the first cell of a row, names a retrieval or answer metric (accuracy, Acc>=,
recall_any, recall_all, recall@, any@, all@, hit@, hit_rate, MRR, score). It counts as listing a mind-mem result
when a cell names mind-mem, or the file is one of the two result pages, or
the scorecard's file name names mind-mem. A Raw-RAG row is a row whose first
cell names Raw-RAG. A table is identified by its file, its header and the
header's occurrence number in that file, so moving a table within a file
keeps its identity.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_PAGES = ("README.md", "docs/benchmarks.md")
SCORECARD_DIR = "docs/benchmarks"
_METRIC = re.compile(r"acc|recall_?any|recall_?all|recall@|any@|all@|hit@|hit_?rate|\bmrr\b|\bscore\b", re.IGNORECASE)
_MIND_MEM = re.compile(r"mind[-_ ]?mem", re.IGNORECASE)
_RAW_RAG = re.compile(r"raw[-_ ]?rag", re.IGNORECASE)
_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


@dataclass(frozen=True)
class Table:
    path: str
    line: int
    header: str
    occurrence: int
    rows: tuple[tuple[str, ...], ...]

    @property
    def table_id(self) -> str:
        return f"{self.path}::{self.header}#{self.occurrence}"

    @property
    def has_raw_rag_row(self) -> bool:
        return any(row and _RAW_RAG.search(row[0]) for row in self.rows)


def _cells(line: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in line.strip().strip("|").split("|"))


def _norm(cells: tuple[str, ...]) -> str:
    return " | ".join(re.sub(r"\s+", " ", re.sub(r"[*`_]", "", c)).strip().lower() for c in cells)


def tables_in(text: str, path: str) -> Iterator[Table]:
    """Markdown tables: a header line, a separator line, then rows (fenced code is skipped)."""
    lines = text.splitlines()
    seen: dict[str, int] = {}
    fenced = False
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and lines[i].lstrip().startswith("|") and i + 1 < len(lines) and _SEPARATOR.match(lines[i + 1].strip()):
            header = _norm(_cells(lines[i]))
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            seen[header] = seen.get(header, 0) + 1
            yield Table(path, i + 1, header, seen[header], tuple(rows))
            i = j
            continue
        i += 1


def lists_mind_mem_result(table: Table) -> bool:
    if not (_METRIC.search(table.header) or any(row and _METRIC.search(row[0]) for row in table.rows)):
        return False
    if table.path in RESULT_PAGES or _MIND_MEM.search(os.path.basename(table.path)):
        return True
    return any(_MIND_MEM.search(cell) for row in table.rows for cell in row) or bool(_MIND_MEM.search(table.header))


def scanned_files(root: str = REPO_ROOT) -> list[str]:
    files = [p for p in RESULT_PAGES if os.path.isfile(os.path.join(root, p))]
    for dirpath, _dirs, names in os.walk(os.path.join(root, SCORECARD_DIR)):
        for name in names:
            if name.endswith(".md"):
                files.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return sorted(set(files))


def result_tables(root: str = REPO_ROOT) -> list[Table]:
    found = []
    for rel in scanned_files(root):
        with open(os.path.join(root, rel), encoding="utf-8") as handle:
            found.extend(t for t in tables_in(handle.read(), rel) if lists_mind_mem_result(t))
    return found

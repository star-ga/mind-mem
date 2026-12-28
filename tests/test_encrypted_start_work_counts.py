# Copyright 2026 STARGA, Inc.
"""The key derivations of each entry on a call that does its work, and the cost line of the changelog.

``tests/_f6_counts.py`` counts each entry on a workspace whose files are
sealed. Many of those calls end early: a recall finds nothing, an apply finds no
proposal. Here each such entry has a row that is measured on a call that
succeeds, and the test asserts the words of the successful answer beside the
count. Each entry of the sealed table is in exactly one list: a row here, the
sealed calls that do their work, or the entries whose work no test call does.
The counts are of one process: a child process of an apply adds its own.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from _f6_counts import COUNTS
from _f6_lists import ANSWERS_WITHOUT_STORE
from _f6_work import build, missing_words, recorded, run_row
from _f6_work_rows import DOOR_ONLY, SEALED_DONE, WORK
from test_encrypted_start_entry_sweep import ENTRIES
from test_encrypted_start_refuses_doors import GOOD

from scripts.doc_join import document_text


def _entry(row: str) -> str:
    """The entry of a row: a row with a suffix (``mcp:recall no index``) is one more call of the entry before it."""
    return row if row in ENTRIES else row.split(" ")[0]


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(kind: str) -> dict[str, str]:
        if kind not in built:
            built[kind] = build(str(tmp_path_factory.mktemp("f6-work") / kind.replace(" ", "-")), kind)
        return built[kind]

    return get


@pytest.mark.parametrize("name", list(WORK))
def test_each_row_does_its_work_and_stays_under_its_count(templates, tmp_path, monkeypatch, name) -> None:
    row = WORK[name]
    answer, seen = run_row(ENTRIES[_entry(name)], row, templates(row.on), tmp_path, monkeypatch)
    missing = missing_words(row.done, answer)
    assert missing == [], f"{name} did not do its work: {missing} not in {answer[:600]}"
    recorded(name, seen["kdf"])
    assert seen["kdf"] <= row.count, f"{name} derived the key {seen['kdf']} times, above its ceiling {row.count}"


def test_each_entry_of_the_sealed_table_is_in_one_list() -> None:
    lists = [{e for e in WORK if e in ENTRIES}, set(SEALED_DONE), set(DOOR_ONLY)]
    listed = [e for names in lists for e in names]
    assert sorted(listed) == sorted(set(listed)), "an entry is in two lists"
    assert set(COUNTS) - set(listed) - set(ANSWERS_WITHOUT_STORE) == set(), "an entry with no row and no reason"
    assert set(listed) <= set(COUNTS), "a list names an entry that the sealed table does not have"


def test_control_a_call_that_does_no_work_is_red(templates, tmp_path, monkeypatch) -> None:
    """A question that no block answers takes no more derivations than the row, and its answer has not the words of the row."""
    from mind_mem.block_store_encrypted import encrypt_workspace

    row = WORK["mcp:recall no index"]
    sealed = dict(templates(row.on), ws=str(tmp_path / "sealed"))
    shutil.copytree(templates(row.on)["ws"], sealed["ws"], symlinks=True)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert encrypt_workspace(sealed["ws"])["failed"] == 0
    nothing = row._replace(args={"query": "zeppelin moratorium"})
    answer, seen = run_row(ENTRIES["mcp:recall"], nothing, sealed, tmp_path / "nothing", monkeypatch)
    assert missing_words(row.done, answer) and seen["kdf"] <= row.count
    answer, seen = run_row(ENTRIES["mcp:recall"], row, sealed, tmp_path / "found", monkeypatch)
    assert not missing_words(row.done, answer) and seen["kdf"] <= row.count, "a search on the sealed files does the same work"


#: The words of the cost line of the changelog for each call it names, with the rows behind the number before them.
_CHANGELOG_COST = {
    "derivations for an MCP `recall`": ("mcp:recall two questions", "mcp:recall two questions full"),
    "for a question that it does not split into parts": (
        "mcp:recall",
        "mcp:recall no index",
        "mcp:recall sweep no index",
        "mcp:recall full",
    ),
    "for a `propose_update`": (
        "mcp:propose_update#1",
        "mcp:propose_update#1 sweep no index",
        "mcp:propose_update#1 entity",
        "mcp:propose_update#1 full",
        "mcp:propose_update#1 entity full",
    ),
    "for one with `supersedes`": ("mcp:propose_update supersedes", "mcp:propose_update supersedes entity"),
    "for an applied `approve_apply`": ("mcp:approve_apply#1",),
    "for `scan`": ("mcp:scan", "mcp:scan sweep no index", "mcp:scan full"),
    "for one index build": ("sub:sqlite_index build", "sub:sqlite_index build --full"),
    "for `mm anchor`": ("sub:mm anchor",),
}


def test_the_changelog_cost_line_gives_the_largest_row_of_each_call_it_names() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = " ".join(document_text(Path(root), "CHANGELOG.md").split())
    line = text.split("one call can derive the key", 1)[1].split("A plain workspace", 1)[0]
    assert "we measured up to" in line and "at most" not in line
    largest = {words: max(WORK[row].count for row in rows) for words, rows in _CHANGELOG_COST.items()}
    wrong = {words: count for words, count in largest.items() if f"{count} {words}" not in line}
    assert wrong == {}, f"the changelog cost line differs from the rows: {wrong}"

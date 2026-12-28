# Copyright 2026 STARGA, Inc.
"""The list of entries that answer without the store: each entry has one of two closed classes, and the list only shrinks.

Class 1, "takes no workspace": proved by measurement here. On the plain twin
with the good passphrase, the entry opens no file under the workspace root (the
hook watches every file there, not only the corpus). Class 2: an operator entry
(the key tools, the liveness, metrics, key-store and sign-in routes, and the
schema migration, which is the operator way back before the store can start).
The failed-start sweep runs every list entry in every case too: 0 opens of the
set, every file under the workspace equal, and no token.
"""

from __future__ import annotations

import pytest
from _f6_lists import ANSWER_CLASS, ANSWERS_WITHOUT_STORE, NO_ENTRY_PATH
from _f6_sites import build
from _f6_sweep import call_child, copy, everything, fill
from test_encrypted_start_entry_sweep import ENTRIES

#: The measured size of each list at this head. A list only goes down.
MAX_ANSWERS_WITHOUT_STORE = 30  # 29, and ``mm trace-diff``: a new command that compares two trace files and takes no workspace
MAX_NO_ENTRY_PATH = 28
CLASS_1 = sorted(e for e, c in ANSWER_CLASS.items() if c == 1)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-class-1")), "backend")


def test_each_list_entry_has_one_closed_class_and_the_lists_only_go_down() -> None:
    assert set(ANSWER_CLASS) == set(ANSWERS_WITHOUT_STORE) and set(ANSWER_CLASS.values()) <= {1, 2}
    assert len(ANSWERS_WITHOUT_STORE) <= MAX_ANSWERS_WITHOUT_STORE, "the list of answers without the store only goes down"
    assert len(NO_ENTRY_PATH) <= MAX_NO_ENTRY_PATH, "the list of rows with no entry path only goes down"
    assert set(ANSWERS_WITHOUT_STORE) <= set(ENTRIES)


@pytest.mark.parametrize("entry", CLASS_1)
def test_a_class_1_entry_opens_no_file_under_the_workspace_root(template, tmp_path, monkeypatch, entry) -> None:
    """Run from a foreign folder with no ``MIND_MEM_WORKSPACE``: the workspace reaches the entry only by its argv (``--repo``, a path)."""
    kind, target, argv = ENTRIES[entry]
    assert kind in ("script", "module"), f"{entry}: class 1 is measured for a CLI entry"
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    monkeypatch.delenv("MIND_MEM_WORKSPACE")
    away = tmp_path / "away"
    away.mkdir()
    watch = everything(ws)
    answer, seen = call_child(kind, target, [fill(a, ws, template["staged"]) for a in argv], ws, tmp_path, cwd=str(away), watch=watch)
    opened = sorted({p for p, _f in seen["opens"] if p in watch})
    assert opened == [], f"{entry} takes no workspace by its row, but it opened {opened[:5]} -> {answer[:300]}"


def test_each_row_with_no_entry_path_carries_its_caller_search_result() -> None:
    from _f6_callers import callers_of

    found = callers_of(sorted(NO_ENTRY_PATH))
    stale = {row: sorted(found[row]) for row, (recorded, _why) in NO_ENTRY_PATH.items() if set(recorded) != found[row]}
    assert stale == {}, f"the caller search of these rows changed; search again and name the guard: {stale}"
    assert all(why for _callers, why in NO_ENTRY_PATH.values())
    assert [row for row, (_c, why) in NO_ENTRY_PATH.items() if "OPEN" in why] == [], "each row names its guard"

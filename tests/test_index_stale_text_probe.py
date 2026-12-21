# Copyright 2026 STARGA, Inc.
"""How many indexed hits serve text that is no longer their source's text.

Twenty decisions go in through the governed store and the index is built. Five
of them are then edited through the governed store, and the index is not
rebuilt (the query path does not rebuild it). Each original word is queried
once. A hit whose excerpt is not the current statement of its block is a hit
that a rule "serve only the current text of the named source" would withhold.
The test asserts that no such hit is served; the failure message gives the
count, which is the measurement.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.block_parser import parse_file
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

WORDS = ("alder", "birch", "cedar", "dogwood", "elm", "fir", "ginkgo", "hazel", "ilex", "juniper")
WORDS += ("larch", "maple", "nutmeg", "oak", "pine", "quince", "rowan", "spruce", "teak", "willow")
EDITED = 5


def _decision(number: int, statement: str) -> dict:
    return {
        "_id": f"D-20261201-{number:03d}",
        "Statement": statement,
        "Date": "2026-12-01",
        "Status": "active",
        "Type": "decision",
        "Scope": "global",
        "Rationale": "seed",
        "Supersedes": "none",
        "Tags": "seed",
        "Sources": ["seed"],
    }


@pytest.fixture
def edited_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    init(ws)
    path = config_path_for(ws)
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config.setdefault("recall", {})["backend"] = "sqlite"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    SpecBindingManager(path).rebind(path)
    store = get_block_store(ws)
    for number, word in enumerate(WORDS, 1):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {word} team ships plan {number}."))
    sqlite_index.build_index(ws, incremental=False)
    for number in range(1, EDITED + 1):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {WORDS[number - 1]}renamed group moved to plan {number + 100}."))
    assert sqlite_index.is_stale(ws)
    return ws


def _ids(numbers: range) -> set[str]:
    return {f"D-20261201-{number:03d}" for number in numbers}


def test_each_block_is_served_with_its_current_text_by_a_word_it_holds(edited_workspace: str) -> None:
    blocks = {b["_id"]: b for b in parse_file(os.path.join(edited_workspace, "decisions", "DECISIONS.md"))}
    for number in range(1, EDITED + 1):  # control: the old word is in no field of an edited block
        fields = " ".join(str(v) for v in blocks[f"D-20261201-{number:03d}"].values()).lower()
        assert WORDS[number - 1] not in re.findall(r"[a-z0-9]+", fields)
    by_old: set[str] = set()
    by_new: set[str] = set()
    stale: list[str] = []
    for number, word in enumerate(WORDS, 1):
        block_id = f"D-20261201-{number:03d}"
        queries = [(word, by_old)] + ([(f"{word}renamed", by_new)] if number <= EDITED else [])
        for query, found in queries:
            for hit in recall(edited_workspace, query, limit=5):
                hit_id = str(hit.get("_id"))
                if hit_id in blocks and blocks[hit_id]["Statement"] not in str(hit.get("excerpt") or ""):
                    stale.append(f"{query}:{hit_id}")
                if hit_id == block_id:
                    found.add(block_id)
    assert stale == [], f"{len(stale)} served hits carry text their source no longer holds: {stale}"
    assert by_old == _ids(range(EDITED + 1, len(WORDS) + 1))
    assert by_new == _ids(range(1, EDITED + 1))
    assert by_old | by_new == _ids(range(1, len(WORDS) + 1))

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


def test_no_served_hit_carries_text_its_source_no_longer_holds(edited_workspace: str) -> None:
    current = {b["_id"]: b["Statement"] for b in parse_file(os.path.join(edited_workspace, "decisions", "DECISIONS.md"))}
    served = 0
    stale: list[str] = []
    for number, word in enumerate(WORDS, 1):
        block_id = f"D-20261201-{number:03d}"
        for hit in recall(edited_workspace, word, limit=5):
            if hit.get("_id") != block_id:
                continue
            served += 1
            if current[block_id] not in str(hit.get("excerpt") or ""):
                stale.append(block_id)
    assert served == len(WORDS) - EDITED
    assert stale == [], f"{len(stale)} of {served} served hits carry text their source no longer holds: {stale}"


def test_the_new_text_finds_each_edited_block(edited_workspace: str) -> None:
    found = [
        number
        for number in range(1, EDITED + 1)
        if any(h.get("_id") == f"D-20261201-{number:03d}" for h in recall(edited_workspace, f"{WORDS[number - 1]}renamed", limit=5))
    ]
    assert found == list(range(1, EDITED + 1))

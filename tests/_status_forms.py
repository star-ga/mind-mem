# Copyright 2026 STARGA, Inc.
"""The ``Status`` form table and the workspaces the status-cell tests share.

The index binds one text per block into its ``status`` column, and five
readers put that cell to the admission predicate (graph-boost destinations,
the admitted/withheld counts, the chain-head fetch, the fact-parent
injection and the Merkle leaf set). Admission itself is decided on the RAW
``Status`` value. Each test here checks that the two give one verdict for
every form a parser or a store can hand the index.
"""

from __future__ import annotations

import json
import os
from typing import Any

from mind_mem.admissibility import is_admissible_status
from mind_mem.init_workspace import init

ABSENT = object()  # the block has no Status field at all

#: (label, raw Status). One table, used by every status-cell test.
FORMS: tuple[tuple[str, object], ...] = (
    ("text-active", "active"),
    ("text-spaced-Active", " Active "),
    ("text-quarantined", "quarantined"),
    ("text-zzz", "zzz"),
    ("text-empty", ""),
    ("text-spaces", "   "),
    ("text-tab-active-newline", "\tactive\n"),
    ("text-newline-Active", "\nActive"),
    ("absent", ABSENT),
    ("none", None),
    ("empty-list", []),
    ("empty-tuple", ()),
    ("empty-set", set()),
    ("empty-frozenset", frozenset()),
    ("empty-dict", {}),
    ("list-active", ["active"]),
    ("list-empty-text", [""]),
    ("list-empty-list", [[]]),
    ("list-active-empty", ["active", ""]),
    ("tuple-active", ("active",)),
    ("set-active", {"active"}),
    ("frozenset-active", frozenset({"active"})),
    ("dict-state", {"state": "active"}),
    ("int-0", 0),
    ("int-1", 1),
    ("bool-false", False),
    ("bool-true", True),
    ("bytes-active", b"active"),
)
FORM_IDS = [label for label, _raw in FORMS]

#: The Markdown spelling of each form the block parser can produce, measured
#: with ``parse_file`` (each test re-checks it). ``Status:  Active `` parses
#: to ``"Active"`` and ``Status:`` then ``- `` lines never give ``[""]``, so
#: the other rows reach the index only through a block store. ``Status:`` with
#: two spaces after it and then an indented line keeps a leading newline.
MARKDOWN: dict[str, str] = {
    "text-active": "Status: active\n",
    "text-quarantined": "Status: quarantined\n",
    "text-zzz": "Status: zzz\n",
    "absent": "",
    "empty-list": "Status:\n",
    "list-active": "Status:\n- active\n",
    "text-newline-Active": "Status:  \n  Active\n",  # two spaces, then an indented line
}

A_ID = "D-20260101-001"  # always admitted; B names it, and edges run both ways
B_ID = "IMP-20260101-001"  # carries the form under test (a releasable id)
RELEASE_ID = "D-20260101-009"
OTHER = "IMP-20260101-099"  # what the release names when B is not released


def raw_status(raw: object) -> object:
    return None if raw is ABSENT else raw


def verdict(raw: object, released: bool) -> bool:
    """The RAW admission verdict: the allow-list, or a release naming the id."""
    return is_admissible_status(raw_status(raw)) or released


def write_config(ws: str, recall: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["recall"] = {**(cfg.get("recall") or {}), "vector_enabled": False, **recall}
    cfg.update(extra or {})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle)


def new_workspace(root: Any, files: dict[str, str], *, backend: str = "scan", extra: dict[str, Any] | None = None) -> str:
    ws = str(root)
    os.makedirs(ws)
    init(ws)
    for rel, text in files.items():
        path = os.path.join(ws, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n" + text)
    write_config(ws, {"backend": backend}, extra)
    return ws


def release_block(released: bool) -> str:
    target = B_ID if released else OTHER
    return f"[{RELEASE_ID}]\nStatus: active\nReleases: {target}\nStatement: release\n\n"


def markdown_workspace(root: Any, label: str, released: bool, *, backend: str = "scan") -> str:
    """B names A in ``Sources`` and holds the Markdown spelling of *label*.

    Every Statement is 15 characters or less, so no fact row is indexed and
    the counts are the root rows alone.
    """
    a = f"[{A_ID}]\nStatus: active\nStatement: zebras note\n\n"
    b = f"[{B_ID}]\nStatement: owls payload\nSources: {A_ID}\n{MARKDOWN[label]}\n"
    return new_workspace(
        root,
        {"decisions/DECISIONS.md": a + release_block(released), "memory/IMPORTED.md": b},
        backend=backend,
    )


def store_blocks(raw: object, released: bool) -> list[dict[str, Any]]:
    b: dict[str, Any] = {"_id": B_ID, "Statement": "owls payload", "Sources": A_ID, "_source_file": "memory/IMPORTED.md"}
    if raw is not ABSENT:
        b["Status"] = raw
    return [
        {"_id": A_ID, "Status": "active", "Statement": "zebras note", "_source_file": "decisions/DECISIONS.md"},
        {
            "_id": RELEASE_ID,
            "Status": "active",
            "Releases": B_ID if released else OTHER,
            "Statement": "release",
            "_source_file": "decisions/DECISIONS.md",
        },
        b,
    ]


class StandInStore:
    """A block store that hands back fixed rows (no database behind it)."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]


def store_workspace(root: Any, monkeypatch: Any, raw: object, released: bool) -> str:
    """A store-backed workspace: the rows come from :class:`StandInStore`.

    The release decision is also on disk, where the index build reads the
    release set from.
    """
    ws = new_workspace(
        root,
        {"decisions/DECISIONS.md": release_block(released)},
        extra={"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}},
    )
    store = StandInStore(store_blocks(raw, released))
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    return ws

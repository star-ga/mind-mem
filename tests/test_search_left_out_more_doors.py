# Copyright 2026 STARGA, Inc.
"""A corpus file that cannot be read now, at five more doors: MCP ``recall_with_axis`` and ``prefetch``, Python
``prefetch_context``, ``mm inject`` and ``mm context``. Each says how many files it could not read; the two local
commands also name the file, and the MCP doors never do. The open fails through the audit hook of
``test_search_left_out``, also for a process that runs as root.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _search_exits import DECISIONS, DER, KEPT, QUERY, SRC, make
from test_search_left_out import NAMED, SAID, _command, unreadable  # noqa: F401 - the fixture is used by name


def _axis(root: str, **_: Any) -> str:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import recall_with_axis

    with use_workspace(root):
        return recall_with_axis(QUERY, axes="lexical")


def _prefetch(root: str, **_: Any) -> str:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import prefetch

    with use_workspace(root):
        return prefetch("zebra,launch")


def _python(root: str, **_: Any) -> str:
    from mind_mem.recall import prefetch_context

    rows = prefetch_context(root, ["zebra", "launch"], limit=8)
    return json.dumps({"rows": [r.get("_id") for r in rows], "degraded": getattr(rows, "degraded", None)})


def _mm(verb: str) -> Callable[..., str]:
    def door(root: str, *, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> str:
        from mind_mem import mm_cli

        return _command(lambda: mm_cli.main([verb, QUERY]), [], capsys, monkeypatch)

    return door


REMOTE = {"MCP recall_with_axis": _axis, "MCP prefetch": _prefetch}
DOORS: dict[str, Callable[..., str]] = {**REMOTE, "prefetch_context": _python, "mm inject": _mm("inject"), "mm context": _mm("context")}


@pytest.mark.parametrize("door", list(DOORS))
def test_each_door_says_that_it_left_out_the_rows_of_a_file_it_could_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unreadable: Callable[[], None],  # noqa: F811 - the fixture imported above
    door: str,
) -> None:
    root = make(tmp_path, monkeypatch, "scan")

    def ask() -> str:
        return DOORS[door](root, capsys=capsys, monkeypatch=monkeypatch)

    ours = (SRC, DER, KEPT)  # the blocks of the decisions file
    assert any(block in ask() for block in ours)  # control: served while the file can be read
    unreadable()
    answer = ask()
    assert not any(block in answer for block in ours) and SAID in answer, answer[:1500]
    if door in REMOTE:
        assert DECISIONS not in answer and "DECISIONS" not in answer, answer[:1500]  # a remote door never names the file
        warnings = json.loads(answer).get("warnings") or []  # said beside the rows, not only in the attestation's record
        assert any(SAID in line for line in warnings), warnings
    if door.startswith("mm "):
        assert NAMED in answer, answer[-1500:]

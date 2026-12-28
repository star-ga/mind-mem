# Copyright 2026 STARGA, Inc.
"""How many times one call opens ``mind-mem.json``: a number that may go down and not up."""

from __future__ import annotations

import json
import os
import sys
import traceback
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

_seen: list[str] | None = None

#: Opens of the settings in one call, after the first call of the process.
MOST = {"recall": 1, "get_block": 1, "chat_with_memory": 1, "propose_edge": 1, "observe_signal": 1}


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or _seen is None or not isinstance(args[0], (str, os.PathLike)):
        return
    if os.path.basename(os.fspath(args[0])) == "mind-mem.json":
        frames = [f for f in traceback.extract_stack() if "mind_mem" in f.filename and "file_share" not in f.filename]
        _seen.append(" < ".join(f"{Path(f.filename).stem}.{f.name}:{f.lineno}" for f in reversed(frames[-4:])))


@pytest.fixture(scope="module", autouse=True)
def _watch() -> None:
    sys.addaudithook(_hook)  # it stays for the process, and is silent outside of a measured call


def _calls() -> dict[str, Callable[[], str]]:
    from mind_mem.mcp.tools.chat import chat_with_memory
    from mind_mem.mcp.tools.graph import propose_edge
    from mind_mem.mcp.tools.memory_ops import get_block
    from mind_mem.mcp.tools.recall import recall
    from mind_mem.mcp.tools.signal import observe_signal

    return {
        "recall": lambda: recall("frost gauge berth"),
        "get_block": lambda: get_block("D-20260101-001"),
        "chat_with_memory": lambda: chat_with_memory("which frost gauge?"),
        "propose_edge": lambda: propose_edge("gauge", "related_to", "berth", "D-20260101-001"),
        "observe_signal": lambda: observe_signal("s", "the frost gauge of the berth", "the frost gauge of the berth now"),
    }


@pytest.mark.parametrize("name", sorted(MOST))
def test_one_call_opens_the_settings_this_often(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    global _seen
    from mind_mem import sqlite_index

    root = tmp_path / "ws"
    init(str(root))
    block = "\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: The frost gauge of the berth.\nRationale: measured.\n\n"
    with open(root / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(block)
    sqlite_index.build_index(str(root))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    call = _calls()[name]
    call()
    _seen = []
    try:
        answer = call()
        seen = _seen
    finally:
        _seen = None
    assert "error" not in json.loads(answer) or name != "get_block", answer
    where = "\n".join(f"{count} x {place}" for place, count in Counter(seen).most_common())
    assert len(seen) <= MOST[name], f"{len(seen)} opens:\n{where}"


def test_the_next_call_sees_a_changed_setting_and_no_reader_changes_what_another_sees(tmp_path: Path) -> None:
    from mind_mem.settings_text import one_call
    from mind_mem.storage import _load_workspace_config

    path = tmp_path / "mind-mem.json"
    path.write_text('{"note": 1}', encoding="utf-8")
    with one_call():
        first = _load_workspace_config(str(tmp_path))
        path.write_text('{"note": 2}', encoding="utf-8")
        first["note"] = 3
        assert _load_workspace_config(str(tmp_path)) == {"note": 1}
    assert _load_workspace_config(str(tmp_path)) == {"note": 2}
    with one_call():
        assert _load_workspace_config(str(tmp_path)) == {"note": 2}


def test_two_workspaces_in_one_call_keep_their_own_settings(tmp_path: Path) -> None:
    from mind_mem._recall_core import _get_config
    from mind_mem.settings_text import one_call
    from mind_mem.storage import _load_workspace_config

    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "mind-mem.json").write_text(json.dumps({"note": name}), encoding="utf-8")
    with one_call():
        for read in (_load_workspace_config, _get_config):
            assert [read(str(tmp_path / name))["note"] for name in ("a", "b")] == ["a", "b"]


def test_the_engine_and_the_store_have_one_state_of_the_settings_in_a_call(tmp_path: Path) -> None:
    from mind_mem._recall_core import _get_config
    from mind_mem.settings_text import one_call
    from mind_mem.storage import _load_workspace_config

    path = tmp_path / "mind-mem.json"
    path.write_text('{"note": 1, "recall": {"vector_enabled": "true"}}', encoding="utf-8")
    with one_call():
        assert _load_workspace_config(str(tmp_path))["note"] == 1
        path.write_text('{"note": 2}', encoding="utf-8")
        assert _get_config(str(tmp_path)) == {"note": 1, "recall": {"vector_enabled": True}}, "the types are right there too"
    os.utime(path, (1, 1))
    assert _get_config(str(tmp_path))["note"] == 2


def test_a_thread_that_outlives_its_call_reads_the_settings_again(tmp_path: Path) -> None:
    import contextvars

    from mind_mem.settings_text import one_call, settings_text

    path = tmp_path / "mind-mem.json"
    path.write_text("old", encoding="utf-8")
    with one_call():
        assert settings_text(path) == "old"
        taken_along = contextvars.copy_context()
    path.write_text("new", encoding="utf-8")
    assert taken_along.run(settings_text, path) == "new"


def test_a_compaction_section_that_is_no_object_does_not_stop_the_compaction(tmp_path: Path) -> None:
    from mind_mem.compaction import _load_config

    (tmp_path / "mind-mem.json").write_text('{"compaction": 5}', encoding="utf-8")
    assert _load_config(str(tmp_path)) == {}


def test_a_section_that_is_no_object_starts_no_feature_and_a_text_can_name_a_switch(tmp_path: Path) -> None:
    from mind_mem.config_types import typed
    from mind_mem.cron_runner import is_job_enabled

    for wrong in (5, "off", [], False):
        assert typed({"extraction": wrong, "cache": wrong}, "w") == {"extraction": {"enabled": False}, "cache": {"enabled": False}}
        assert is_job_enabled({"auto_ingest": wrong}, "intel_scan") is False
    assert typed({"recall": {"strict_hybrid": "True", "vector_enabled": "false", "llm_rerank": "maybe"}}, "w") == {
        "recall": {"strict_hybrid": True, "vector_enabled": False}
    }

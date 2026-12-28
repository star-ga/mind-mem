# Copyright 2026 STARGA, Inc.
"""A setting of a wrong type never stops a recall or a chat: the default is used, and one warning names the field."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from scripts.doc_join import document_text

ROOT = Path(__file__).resolve().parents[1]
_ROW = re.compile(r"\| `([a-z][a-z_0-9]*(?:\.[a-z_0-9]+)+)` \| (bool|boolean|string|int|integer|float|number|object|list of \w+) \|")
#: The settings that a recall or a chat reads. A flag of ``v4`` has a reader of its own, where a wrong value is "off".
KEYS = {key: kind for key, kind in _ROW.findall(document_text(ROOT, "docs/configuration.md")) if not key.startswith("v4.")}
SECTIONS = sorted({key.rsplit(".", cut)[0] for key in KEYS for cut in range(1, key.count(".") + 1)})
#: Settings that choose where the memories are and who sees them: a wrong one is refused with its cause, never replaced by a default.
STORE = ("block_store", "encryption", "recall.namespace_properties")
WRONG: dict[str, Any] = {"number": 5, "text": "x", "list": ["x"], "object": {"x": 1}, "yes": True, "nothing": None}
_RIGHT = {"bool": ("yes",), "boolean": ("yes",), "string": ("text",), "int": ("number",), "integer": ("number",), "float": ("number",)}
_RIGHT |= {"number": ("number",), "object": ("object",)}


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    from mind_mem import sqlite_index
    from mind_mem.init_workspace import init

    root = tmp_path_factory.mktemp("types") / "ws"
    init(str(root))
    text = "\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: Use the frost gauge.\nRationale: measured.\nTags: frost\n\n"
    with open(root / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(text)
    sqlite_index.build_index(str(root))
    yield root


@pytest.fixture
def ws(template: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """One workspace for the module, with its settings put back: each workspace of a process keeps files open."""
    settings = template / "mind-mem.json"
    before = settings.read_text(encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(template))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    yield template
    settings.write_text(before, encoding="utf-8")


def _set(ws: Path, key: str, value: Any) -> None:
    path = ws / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    node = config
    *above, last = key.split(".")
    for part in above:
        node = node.setdefault(part, {})
    node[last] = value
    path.write_text(json.dumps(config), encoding="utf-8")


def _answers(ws: Path) -> dict[str, Any]:
    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.tools.chat import chat_with_memory
    from mind_mem.mcp.tools.recall import find_similar, hybrid_search, prefetch, recall

    rate_limit._rate_limiters.clear()
    calls = {"recall": lambda: recall("frost gauge"), "hybrid": lambda: hybrid_search("frost gauge")}
    calls |= {"chat": lambda: chat_with_memory("which gauge?"), "similar": lambda: find_similar("D-20260101-001")}
    calls |= {"prefetch": lambda: prefetch("frost")}
    out: dict[str, Any] = {}
    for name, call in calls.items():
        try:
            answer = json.loads(call())
            out[name] = answer.get("error") if isinstance(answer, dict) else None
        except Exception as exc:  # noqa: BLE001 - the test names whatever came out
            out[name] = f"{type(exc).__name__}: {exc}"
    return {name: problem for name, problem in out.items() if problem}


def test_the_documents_name_the_settings() -> None:
    assert len(KEYS) > 80 and {"recall", "limits", "recall.rm3"} <= set(SECTIONS)


@pytest.mark.parametrize("key", sorted({*KEYS, *SECTIONS}))
def test_a_wrong_type_stops_nothing(ws: Path, key: str) -> None:
    if key.startswith(STORE):
        pytest.skip("this setting is refused with its cause")
    right = _RIGHT.get(KEYS.get(key, "object"), ("list",))
    problems = {}
    for name, value in WRONG.items():
        if name not in right:
            _set(ws, key, value)
            if found := _answers(ws):
                problems[name] = found
    assert problems == {}


@pytest.mark.parametrize("key,value", [("limits", 5), ("recall", "x"), ("recall.rrf_k", "x"), ("limits.max_recall_results", [1])])
def test_one_warning_names_the_field(ws: Path, key: str, value: Any, caplog: pytest.LogCaptureFixture) -> None:
    from mind_mem import config_types

    config_types.forget_warnings()
    _set(ws, key, value)
    with caplog.at_level(logging.WARNING):
        assert _answers(ws) == {} and _answers(ws) == {}
    named = [record for record in caplog.records if "config_field_ignored" in record.getMessage()]
    assert len(named) == 1, [record.getMessage() for record in named]

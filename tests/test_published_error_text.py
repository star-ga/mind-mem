# Copyright 2026 STARGA, Inc.
"""An error text that is published names no server path and holds no secret-shaped value, whoever publishes it.

``test_mcp_reply_edge.py`` holds the edge, which knows the folders of this
server. This file holds the sources: the text of an error that leaves a tool,
the ``ledger_error`` of each recall door, the text of a feature that is off,
the cause in the local log, and the rule that decides (:func:`withholds`).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp.exceptions import ToolError
from test_delete_failure_reply import FAILURE_TEXT, SECRET, SERVER_PATH
from test_mcp_failure_replies import SOURCE, _no_path, ws  # noqa: F401 - a fixture

from mind_mem.mcp.infra import raised_errors, replies
from mind_mem.mcp.infra.server_roots import ServerRoots
from mind_mem.path_redact import holds_host_path, public_cause, redacted_cause
from mind_mem.v4 import feature_flags

# --- an error that leaves a tool ----------------------------------------------


def test_an_os_error_is_withheld_for_its_type_also_when_its_text_names_no_path() -> None:
    """``OSError`` text is written by the system or a library, never for the caller."""
    text = _raised_through_the_edge(OSError("cannot use the stored words"))
    assert "stored words" not in text and "the server log holds the cause" in text, text
    assert "stored words" not in replies.caller_text("probe", OSError("cannot use the stored words"))
    assert _raised_through_the_edge(ValueError("cannot use the stored words")) == "Error calling tool 'probe': cannot use the stored words"


def test_a_damaged_binding_that_leaves_a_tool_is_a_governance_refusal() -> None:
    from mind_mem.spec_binding import SpecBindingCorruptedError

    text = _raised_through_the_edge(SpecBindingCorruptedError("the stored words"))
    assert text.startswith(replies.GOVERNANCE_REFUSED) and "mm bind" in text and "stored words" not in text, text


def test_a_secret_shaped_value_is_withheld_with_no_path_near_it() -> None:
    error = ValueError(f"cannot use {SECRET}")
    for text in (_raised_through_the_edge(error), replies.caller_text("probe", error), public_cause(error)):
        assert SECRET not in text and "ValueError" in text, text


def test_a_file_uri_of_the_workspace_in_a_raised_text_is_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "private-tenant" / "ws"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(folder))
    text = _raised_through_the_edge(ValueError(f"bad link {folder.as_uri()}/a.md in the note"))
    assert "private-tenant" not in text, text
    if os.name != "nt":  # there the drive in the URI reads as a host path, and the whole text is withheld
        assert "<workspace>/a.md in the note" in text, text


def test_a_reply_of_the_oldest_supported_library_is_read(tmp_path: Path) -> None:
    """Its result object has no ``is_error``."""
    reply = SimpleNamespace(content=[SimpleNamespace(text='{"ok": true}')], structured_content=None)
    assert raised_errors._tool_reply(reply, ServerRoots(str(tmp_path))) is reply


def _raised_through_the_edge(cause: Exception) -> str:
    """The error text of a tool that raised *cause*, as the library builds it, after the middleware."""

    async def _refused(_context: Any) -> None:
        raise ToolError(f"Error calling tool 'probe': {cause}") from cause

    class _Context:
        class message:  # noqa: N801 - the attribute name of the library
            name, arguments = "probe", {}

    with pytest.raises(ToolError) as caught:
        asyncio.run(raised_errors.RaisedErrorText().on_call_tool(_Context, _refused))
    return str(caught.value)


# --- the recall doors and a feature that is off --------------------------------

RECALL_DOORS: dict[str, dict[str, Any]] = {
    "recall": {"query": "probe store copy"},
    "recall_with_axis": {"query": "probe store copy"},
    "prefetch": {"signals": "probe,store"},
    "chat_with_memory": {"question": "which probe store copy?"},
}


@pytest.mark.parametrize("cause", [PermissionError(13, "denied", f"{SERVER_PATH}"), RuntimeError(FAILURE_TEXT), RuntimeError(SECRET)])
@pytest.mark.parametrize("door", sorted(RECALL_DOORS))
def test_the_ledger_error_of_each_recall_door_holds_no_path_and_no_secret(ws: str, monkeypatch, door: str, cause: Exception) -> None:  # noqa: F811
    from mind_mem.mcp.server import mcp

    def _refuse(*_args: Any, **_kwargs: Any) -> None:
        raise cause

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{SOURCE}]\nStatement: the probe store keeps one copy\nDate: 2026-12-21\nStatus: active\n\n---\n")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setattr("mind_mem.recall_attestation.derive_recall_attestation_for_workspace", _refuse)
    reply = asyncio.run(mcp.call_tool(door, RECALL_DOORS[door])).content[0].text
    assert '"served_proof": "unproven"' in reply and '"ledger_error"' in reply, reply
    assert f"attestation derivation failed: {type(cause).__name__}" in reply, reply
    assert SERVER_PATH not in reply and SECRET not in reply, reply


@pytest.mark.parametrize(("scope", "tool"), [("user", "entity_observations"), ("admin", "entity_add_observation")])
def test_a_feature_that_is_off_for_a_broken_config_names_the_file_and_not_its_folder(ws: str, monkeypatch, scope: str, tool: str) -> None:  # noqa: F811
    from mind_mem.mcp.tools import graph

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)  # it would name another config
    assert "error" not in json.loads(graph.graph_add_edge("alpha", "related_to", "beta", SOURCE))
    Path(ws, "mind-mem.json").write_text('{"v4": {},}', encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_SCOPE", scope)
    error = json.loads(getattr(graph, tool)("alpha", **({"fact": "seen"} if scope == "admin" else {})))["error"]
    # A call that stores is refused at its door by the policy, which nobody can read from such a file; a look names the parse error.
    expected = "compliance_config_invalid: " if scope == "admin" else "could not be read (mind-mem.json: JSONDecodeError: "
    assert expected in error and "mind-mem.json" in error, error
    _no_path(error, ws)


def test_a_feature_that_is_off_for_one_workspace_names_only_its_folder_name(ws: str) -> None:  # noqa: F811
    with pytest.raises(feature_flags.FeatureDisabledError) as caught:
        feature_flags.require_enabled_for_workspace(ws, "lint")
    assert str(caught.value).endswith("is disabled for workspace ws")


def test_the_index_state_that_a_user_reads_names_no_folder(ws: str, monkeypatch) -> None:  # noqa: F811
    from mind_mem.mcp.server import mcp

    config = Path(ws, "mind-mem.json")
    flags = {"hnsw_kind_index": {"enabled": True}, "pq": {"enabled": True}, "online_training": {"enabled": True}}
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "v4": flags}), encoding="utf-8")
    Path(ws, "index.db").touch()
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    text = asyncio.run(mcp.call_tool("index_stats", {})).content[0].text
    assert json.loads(text)["v4_indexes"]["hnsw_kind_index"]["workspace"] == "ws"
    _no_path(text, ws)


# --- the local log and the rule ------------------------------------------------


def test_the_logged_cause_is_readable_and_holds_no_secret(tmp_path: Path) -> None:
    error = OSError(f"cannot open {tmp_path}/decisions/DECISIONS.md with {SECRET}")
    assert redacted_cause(error, str(tmp_path)) == "OSError: cannot open decisions/DECISIONS.md with [REDACTED:github_token]"


@pytest.mark.parametrize(
    "text",
    [
        "cannot open '/srv/a/b'",
        "Config not found: /srv/x",
        "in ~/keys/k.sk",
        "'C:\\\\Users\\\\x'",
        "Config not found: C:\\Users\\x\\mind-mem.json",
        "in ~\\keys\\k.sk",
        "C:/Users/x",
        "at \\\\host\\share",
        "/srv",
        "db=/a",
    ],
)
def test_a_host_path_is_seen(text: str) -> None:
    assert holds_host_path(text)
    assert public_cause(ValueError(text)) == "ValueError"


@pytest.mark.parametrize("convert", [int, float, lambda text: int(text, 16)])
def test_the_text_of_a_refused_number_is_withheld(convert: Any) -> None:
    """Python repeats the text that is no number, so a value of the wrong configuration field would come back."""
    with pytest.raises(ValueError) as caught:
        convert("a stored value")
    assert "a stored value" in str(caught.value), "control: the text of the error holds it"
    assert public_cause(caught.value) == "ValueError"
    assert "a stored value" not in _raised_through_the_edge(caught.value)


@pytest.mark.parametrize("text", ["memory/x.md is gone", "and/or", "https://host/x", "a / b", "ratio 1/2", "No module named 'x'"])
def test_a_text_with_no_host_path_is_kept(text: str) -> None:
    assert not holds_host_path(text)
    assert public_cause(ValueError(text)) == f"ValueError: {text}"
    assert public_cause(OSError(text)) == f"OSError: {text}"

# Copyright 2026 STARGA, Inc.
"""A workspace with sealed files and no passphrase takes no new clear text, and serves what is plain as before."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from _storing_doors import ADMIN, stored_by
from test_acl_user_scope_read_only import D1, _build_template
from test_redaction_door_walk import LISTED

from mind_mem.storage.refusal import StoreRefused
from mind_mem.v4.feature_flags import ALL_V4_FLAGS

PASS = "a-passphrase-of-this-test-only"
#: Doors that still keep a text there, and why it is no clear memory beside a sealed one.
STILL = {
    "rest:POST /v1/admin/api_keys": "the names of a key, in the key database of the operator",
    "mm:config set": "the settings of the operator",
    "mcp:vault_sync": "a folder of the operator outside of the workspace",
    "mm:vault write": "a folder of the operator outside of the workspace",
}
#: A search is a read. Its log keeps the question, as before.
ASKS = {"mcp:chat_with_memory", "mcp:compile_truth_walkthrough", "mcp:prefetch", "mcp:recall_with_axis", "mcp:recall_with_guardrails"}
ASKS |= {"mm:context", "mm:explain", "mm:inject", "mm:recall"}


@pytest.fixture(scope="module")
def template() -> Iterator[str]:
    yield from _build_template({flag: {"enabled": True} for flag in ALL_V4_FLAGS if flag != "redaction"})


@pytest.fixture
def ws(template: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem.mcp.tools.encryption import encrypt_file

    shutil.copytree(template, tmp_path / "root")
    root = tmp_path / "root" / "ws"
    (root / "entities" / "secret.md").write_text("[ENT-1]\nStatus: active\nStatement: The sealed berth.\n", encoding="utf-8")
    for name in ("MIND_MEM_TOKENS", "MIND_MEM_TOKEN", "MIND_MEM_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", str(tmp_path / "keys.db"))
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(tmp_path / "root" / "ext"))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASS)
    assert "error" not in json.loads(encrypt_file(str(root / "entities" / "secret.md")))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    return str(root)


@pytest.mark.parametrize("door", sorted(door for door, kept in LISTED.items() if kept and door not in ASKS))
def test_no_door_keeps_a_clear_text(ws: str, tmp_path: Path, door: str) -> None:
    kept = stored_by(door, ws, os.path.join(os.path.dirname(ws), "ext"), str(tmp_path), os.environ["HOME"])
    assert (kept == {}) is (door not in STILL), kept


def _proposal(path: str) -> None:
    from mind_mem.proposal_sink import stage_proposal_block

    stage_proposal_block(path, "[P-20261227-001]\nProposalId: P-20261227-001\nStatus: staged\nStatement: new clear text\n\n")


def _status(path: str) -> None:
    from mind_mem.proposal_sink import write_proposal_status

    write_proposal_status(path, "P-20261227-001", "rejected", [("Reason", "new clear text")])


def _append(path: str) -> None:
    from mind_mem.sealed_text import append_text

    append_text(path, "new clear text\n")


def _write(path: str) -> None:
    from mind_mem.sealed_text import write_text

    write_text(path, "new clear text\n")


def _atomic(path: str) -> None:
    from mind_mem.block_store import _atomic_write

    _atomic_write(path, "new clear text\n")


@pytest.mark.parametrize("write", [_proposal, _status, _append, _write, _atomic], ids=lambda f: f.__name__.lstrip("_"))
def test_each_writer_of_a_corpus_file_refuses(ws: str, write: Callable[[str], None], monkeypatch: pytest.MonkeyPatch) -> None:
    path = os.path.join(ws, "intelligence", "proposed", "TASKS_PROPOSED.md")
    if write is _status:
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASS)
        _proposal(path)
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    before = Path(path).read_bytes()
    with pytest.raises(StoreRefused, match="set MIND_MEM_ENCRYPTION_PASSPHRASE") as caught:
        write(path)
    assert caught.value.cause == "passphrase_missing" and Path(path).read_bytes() == before
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASS)
    write(path)  # the control: with the passphrase the same write lands
    assert Path(path).read_bytes() != before


def test_the_answer_says_what_is_missing(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem.mcp.tools.governance import propose_update
    from mind_mem.mcp.tools.graph import propose_edge
    from mind_mem.mm_cli import main

    for raw in (propose_edge("a", "related_to", "b", D1), propose_update("decision", "Use the harbour gauge", "measured in the review")):
        reply = json.loads(raw)
        assert reply["cause"] == "passphrase_missing" and ws not in raw, raw
    with pytest.raises(SystemExit) as end:
        main(["send", "a plain note", "--to", "bot"])
    assert end.value.code == 1 and "set MIND_MEM_ENCRYPTION_PASSPHRASE" in capsys.readouterr().err
    assert main(["tool-run", "--", sys.executable, "-c", "raise SystemExit(3)"]) == 3
    assert "not stored" in capsys.readouterr().err


def test_a_search_refuses_and_a_look_at_a_plain_block_goes_on(ws: str) -> None:
    from mind_mem.mcp.tools.memory_ops import get_block
    from mind_mem.mcp.tools.recall import recall

    assert "frost telemetry for alpha" in get_block(D1)
    assert "passphrase_missing" in recall("frost telemetry alpha")


def test_a_sealed_file_below_a_corpus_folder_counts_for_a_write_and_a_search(ws: str) -> None:
    from mind_mem.agent_messaging import send_message
    from mind_mem.mcp.tools.recall import recall

    below = Path(ws, "decisions", "2025")
    below.mkdir()
    Path(ws, "entities", "secret.md").rename(below / "OLD.md")
    with pytest.raises(StoreRefused):
        send_message(ws, "a plain note", to="bot")
    assert "passphrase_missing" in recall("frost telemetry alpha")


def test_a_workspace_with_no_sealed_file_is_written_as_before(ws: str) -> None:
    os.remove(os.path.join(ws, "entities", "secret.md"))
    shutil.rmtree(os.path.join(ws, ".mind-mem-sealed"))
    from mind_mem.agent_messaging import send_message

    send_message(ws, "a plain note", to="bot")

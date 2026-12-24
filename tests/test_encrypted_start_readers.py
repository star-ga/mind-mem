# Copyright 2026 STARGA, Inc.
"""The seam of the corpus readers, its refusal and its cause codes, and the pass-throughs of the broad handlers.

``is_refusal`` is the one decision of each broad handler on a read path: a start
refusal and a decrypt refusal pass, ``CorpusEncodingError`` (one unreadable file)
is skipped. A sealed file that does not decrypt (another key) is a refusal at
every handler that holds one, never a list of ids. Each start cause gives its
cause code, and the body of a network answer names no path and no passphrase.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil

import pytest

from mind_mem.block_store import BlockStoreError, CorpusEncodingError
from mind_mem.encryption import EncryptionManager
from mind_mem.init_workspace import init
from mind_mem.storage import corpus_files as seam
from mind_mem.storage.refusal import CAUSES, StoreRefused, cause_of_start, refusal_body

GOOD = "a-passphrase-long-enough-for-the-kdf"
OTHER_KEY = "another-passphrase-long-enough"
QUERY = "What does Alice say about the alpha service plan"


def test_is_refusal_on_the_three_types() -> None:
    assert seam.is_refusal(StoreRefused("x", cause="passphrase_too_short", workspace="/w"))
    assert seam.is_refusal(StoreRefused("x", cause="decrypt_failed", workspace="/w"))
    assert not seam.is_refusal(CorpusEncodingError("a.md", "byte 0xb1"))


def test_corpus_blocks_skips_an_encoding_error_and_keeps_the_other_files(monkeypatch) -> None:
    def read(path: str) -> list[dict]:
        if path == "bad.md":
            raise CorpusEncodingError("bad.md", "byte 0xb1")
        return [{"_id": path}]

    monkeypatch.setattr(seam, "corpus_files", lambda ws, root=None: (["a.md", "bad.md", "c.md"], read))
    skipped: list[Exception] = []
    blocks = seam.corpus_blocks("/w", skip=skipped.append)
    assert [b["_id"] for b in blocks] == ["a.md", "c.md"]
    assert len(skipped) == 1 and isinstance(skipped[0], CorpusEncodingError)


def test_corpus_blocks_raises_a_refusal(monkeypatch) -> None:
    def read(path: str) -> list[dict]:
        raise StoreRefused("cannot decrypt", cause="decrypt_failed", workspace="/w")

    monkeypatch.setattr(seam, "corpus_files", lambda ws, root=None: (["a.md"], read))
    with pytest.raises(StoreRefused):
        seam.corpus_blocks("/w", skip=lambda exc: None)


@pytest.mark.parametrize(
    ("exc", "cause"),
    [
        (ValueError("Passphrase must be at least 8 characters"), "passphrase_too_short"),
        (ValueError("salt file '/w/.mind-mem-keys/salt' is 4 bytes, expected 16"), "salt_damaged"),
        (FileExistsError(17, "File exists"), "key_dir_unwritable"),
        (RuntimeError("anything else"), "start_failed"),
    ],
)
def test_each_start_error_has_its_cause_code(exc, cause) -> None:
    assert cause_of_start(exc) == cause


def test_the_refusal_body_names_the_code_the_cause_and_the_base_name_only() -> None:
    exc = StoreRefused(f"the encrypted store of '/srv/ws' cannot start (ValueError: {GOOD})", cause="salt_damaged", workspace="/srv/ws")
    body = refusal_body(exc)
    assert body == {"error": "encrypted store cannot start", "code": "encrypted_store_refused", "cause": "salt_damaged", "workspace": "ws"}
    assert "/srv" not in json.dumps(body) and GOOD not in json.dumps(body)
    with pytest.raises(ValueError):
        StoreRefused("x", cause="not-a-cause", workspace="/w")
    assert set(CAUSES) >= {"passphrase_missing", "passphrase_too_short", "salt_damaged", "key_dir_unwritable", "decrypt_failed"}


@pytest.mark.parametrize(
    ("passphrase", "backend", "selected"),
    [("", "markdown", False), ("", "encrypted", True), (GOOD, "markdown", True), (GOOD, "encrypted", True), ("  ", "markdown", False)],
)
def test_one_predicate_selects_encryption(monkeypatch, passphrase, backend, selected) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    assert seam.encryption_selected(backend) is selected


def _workspace(tmp_path, backend: str = "encrypted") -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend=backend)
    return ws


def test_the_mcp_check_refuses_the_encrypted_backend_with_no_passphrase(tmp_path, monkeypatch) -> None:
    """Selection by the backend alone (no passphrase) starts the store; the answer is the refusal body."""
    from mind_mem.mcp.infra.workspace import _check_encrypted_start

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path)
    body = json.loads(_check_encrypted_start(ws) or "{}")
    assert body.get("cause") == "passphrase_missing" and body.get("workspace") == "ws"
    plain = str(tmp_path / "plain")
    os.makedirs(plain)
    with contextlib.redirect_stdout(io.StringIO()):
        init(plain)
    assert _check_encrypted_start(plain) is None  # no passphrase, the plain backend: no start


def test_the_cli_door_prints_error_the_cause_and_the_workspace_and_exits_1(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    ws = _workspace(tmp_path)
    with pytest.raises(SystemExit) as stop, seam.cli_door(ws):
        pass
    err = capsys.readouterr().err
    assert stop.value.code == 1
    assert err.startswith("ERROR: ") and "cause: passphrase_too_short" in err and ws in err and "short1" not in err


def test_start_reader_refuses_before_any_read_and_gives_the_reader_of_the_store(tmp_path, monkeypatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    ws = _workspace(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    read = seam.start_reader(ws)
    assert isinstance(read.__self__, EncryptedBlockStore) and read.__func__ is EncryptedBlockStore._parse_maybe_encrypted
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    with pytest.raises(BlockStoreError) as raised:
        seam.start_reader(ws)
    assert raised.value.cause == "passphrase_too_short"


def _sealed_under_another_key(tmp_path) -> str:
    """A plain entity file and a DECISIONS.md sealed under another workspace's key."""
    ws = _workspace(tmp_path)
    with open(os.path.join(ws, "entities", "people.md"), "a", encoding="utf-8") as fh:
        fh.write("\n[PER-ALICE]\nType: Person\nName: Alice\nStatus: active\nStatement: Alice owns alpha.\n")
    decisions = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(decisions, "a", encoding="utf-8") as fh:
        fh.write("\n[D-20261201-001]\nStatement: Alice says the alpha service uses plan 1.\nStatus: active\nDate: 2026-12-01\n")
    EncryptionManager(ws, GOOD)  # the workspace's own salt: a sealed file with no salt at all is a missing salt
    other = str(tmp_path / "other")
    os.makedirs(other)
    shutil.copy(decisions, os.path.join(other, "D.md"))
    EncryptionManager(other, OTHER_KEY).encrypt_file(os.path.join(other, "D.md"))
    shutil.copy(os.path.join(other, "D.md"), decisions)
    return ws


def test_entity_prefetch_refuses_a_file_sealed_under_another_key(tmp_path, monkeypatch) -> None:
    """Both pass-throughs of entity_prefetch: the refusal, never a list of entity ids."""
    from mind_mem.entity_prefetch import prefetch_entity_blocks

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _sealed_under_another_key(tmp_path)
    with pytest.raises(StoreRefused) as raised:
        prefetch_entity_blocks(QUERY, ws, corpus=None)
    assert raised.value.cause == "decrypt_failed"


def _item():
    from mind_mem.review_queue import ReviewItem

    rel = os.path.join("decisions", "DECISIONS.md")
    op = {"op": "append_block", "file": rel, "patch": "[D-20261217-901]\nStatement: preview probe\nStatus: active\nDate: 2026-12-17\n"}
    return ReviewItem("P-PREVIEW", rel, "edit", "D-20261201-001", "low", "staged", "2026-12-17", "", "fp", files_touched=(rel,), ops=(op,))


def test_review_evidence_refuses_a_file_sealed_under_another_key(tmp_path, monkeypatch) -> None:
    from mind_mem.review_evidence import gather

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _sealed_under_another_key(tmp_path)
    with pytest.raises(StoreRefused):
        gather(ws, _item())


def test_review_preview_refuses_a_file_sealed_under_another_key(tmp_path, monkeypatch) -> None:
    from mind_mem.review_preview import preview_diff

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _sealed_under_another_key(tmp_path)
    with pytest.raises(StoreRefused):
        preview_diff(ws, _item())


def test_the_mcp_envelope_carries_the_refusal_body(tmp_path, monkeypatch) -> None:
    """A refusal raised inside a tool is the tool's answer: the code and the cause, no path."""
    from mind_mem.mcp.infra.observability import mcp_tool_observe

    def recall() -> str:  # a registered tool name, so the ACL lets the call through to the body
        raise StoreRefused(f"the encrypted store of {str(tmp_path)!r} cannot start", cause="salt_damaged", workspace=str(tmp_path))

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    answer = mcp_tool_observe(recall)()
    body = json.loads(answer)
    assert body["code"] == "encrypted_store_refused" and body["cause"] == "salt_damaged"
    assert str(tmp_path) not in answer


def test_propose_slot_update_with_a_declared_closed_slot_refuses_before_any_read(tmp_path, monkeypatch) -> None:
    """The closed-slot path read SIGNALS.md and the staged proposals before any start; a sealed one answered a decode error."""
    from test_encrypted_start_refuses_doors import _as_admin, _counting_opens

    from mind_mem.mcp.tools.governance import propose_slot_update

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = _workspace(tmp_path)
    config_path = os.path.join(ws, "mind-mem.json")
    with open(config_path, encoding="utf-8") as fh:
        config = json.load(fh)
    config["closed_slots"] = {"version": 1, "namespaces": {"profile": {"version": 1, "slots": ["status"]}}}
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    signals = os.path.join(ws, "intelligence", "SIGNALS.md")
    with open(signals, "a", encoding="utf-8") as fh:
        fh.write("\n[SIG-20261201-001]\nDate: 2026-12-01\nStatus: pending\nExcerpt: a signal\n")
    EncryptionManager(ws, GOOD).encrypt_file(signals)
    watch = {os.path.realpath(signals), os.path.realpath(os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md"))}
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    with _counting_opens(watch) as opens, _as_admin(ws):
        answer = propose_slot_update(namespace="profile", slot="status", value="active", rationale="the profile is active now")
    assert opens == []
    body = json.loads(answer)
    assert body.get("code") == "encrypted_store_refused" and body.get("cause") == "passphrase_too_short", body


def _short_start(tmp_path, monkeypatch) -> str:
    """A workspace with the ``encrypted`` backend and a passphrase under 8 characters (a failed start)."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    return ws


def _tree(ws: str) -> dict[str, tuple[int, int]]:
    out = {}
    for root, _dirs, names in os.walk(ws):
        for name in names:
            st = os.stat(os.path.join(root, name))
            out[os.path.relpath(os.path.join(root, name), ws)] = (st.st_size, st.st_mtime_ns)
    return out


def test_the_recent_window_starts_the_store_before_its_raw_read(tmp_path, monkeypatch) -> None:
    """A caller with no door in front (the closed-slot path) still gets the refusal, outside the empty-window handlers."""
    from test_encrypted_start_refuses_doors import _counting_opens

    from mind_mem.mcp.tools.governance import _recent_statements

    ws = _short_start(tmp_path, monkeypatch)
    with _counting_opens({os.path.realpath(os.path.join(ws, "intelligence", "SIGNALS.md"))}) as opens, pytest.raises(StoreRefused):
        _recent_statements(ws)
    assert opens == []


def test_the_index_build_refuses_before_it_makes_or_changes_the_index(tmp_path, monkeypatch) -> None:
    from mind_mem.sqlite_index import build_index

    ws = _short_start(tmp_path, monkeypatch)
    before = _tree(ws)
    with pytest.raises(StoreRefused):
        build_index(ws, incremental=False)
    assert _tree(ws) == before


def test_the_backup_refuses_before_it_reads_a_corpus_file(tmp_path, monkeypatch) -> None:
    from mind_mem.backup_restore import backup_workspace

    ws = _short_start(tmp_path, monkeypatch)
    out = str(tmp_path / "backup.tar.gz")
    with pytest.raises(StoreRefused):
        backup_workspace(ws, out)
    assert not os.path.exists(out)

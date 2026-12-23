# Copyright 2026 STARGA, Inc.
"""The CLI door: a wrapper that starts each root, runs the body, and answers a refusal from any depth.

A folder is a workspace when it can hold a file of the set (its config, or any
corpus folder). A folder inside a workspace starts that workspace (``mm vault
scan $WS/decisions``). A folder in no workspace has no store to start, and the
seam then gives no reader. A refusal at the door or late in the body is one
``ERROR:`` line with the cause and the workspace, and exit status 1.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest

from mind_mem.init_workspace import init
from mind_mem.storage import corpus_files as seam
from mind_mem.storage.refusal import StoreRefused

GOOD = "a-passphrase-long-enough-for-the-kdf"


def _workspace(root, name: str = "ws") -> str:
    ws = str(root / name)
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend="encrypted")
    return ws


def _damage_salt(ws: str) -> None:
    seam.start_reader(ws)  # the first start makes the key folder and its salt
    with open(os.path.join(ws, ".mind-mem-keys", "salt"), "wb") as fh:
        fh.write(b"torn")


@pytest.mark.parametrize("folder", ["decisions", "tasks", "entities", "intelligence"])
def test_any_corpus_folder_makes_a_workspace(tmp_path, folder) -> None:
    (tmp_path / folder).mkdir()
    assert seam.is_workspace(str(tmp_path))
    assert not seam.is_workspace(str(tmp_path / folder))


def test_store_root_is_the_folder_itself_or_the_workspace_above_it_or_none(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    assert seam.store_root(ws) == os.path.realpath(ws)
    assert seam.store_root(os.path.join(ws, "decisions")) == os.path.realpath(ws)
    (tmp_path / "away").mkdir()
    assert seam.store_root(str(tmp_path / "away")) is None


def test_start_root_gives_no_reader_without_a_start(tmp_path, monkeypatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    (tmp_path / "away").mkdir()
    assert seam.start_root(str(tmp_path / "away")) is None
    assert seam.start_root(ws).__func__ is EncryptedBlockStore._parse_maybe_encrypted
    assert seam.start_root(os.path.join(ws, "decisions")) is None  # the workspace above starts, but its reader is not for this walk
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    with pytest.raises(StoreRefused):
        seam.start_root(os.path.join(ws, "decisions"))


def test_the_door_starts_every_root_not_only_the_first(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    good, bad = _workspace(tmp_path, "good"), _workspace(tmp_path, "bad")
    _damage_salt(bad)
    with pytest.raises(SystemExit) as stop, seam.cli_door(good, bad):
        pass
    err = capsys.readouterr().err
    assert stop.value.code == 1 and "cause: salt_damaged" in err and os.path.realpath(bad) in err


def test_a_late_refusal_in_the_body_is_the_door_answer_never_a_traceback(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    with pytest.raises(SystemExit) as stop, seam.cli_door(ws):
        raise StoreRefused("cannot decrypt decisions/DECISIONS.md", cause="decrypt_failed", workspace=ws)
    err = capsys.readouterr().err
    assert stop.value.code == 1
    assert err.startswith("ERROR: ") and "cause: decrypt_failed" in err and ws in err and err.count("\n") == 1


def test_the_door_lets_any_other_error_through(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    with pytest.raises(KeyError), seam.cli_door(ws):
        raise KeyError("not a refusal")


def test_the_door_gives_the_reader_of_its_first_root_only_when_that_root_is_a_workspace(tmp_path, monkeypatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    with seam.cli_door(ws) as read:
        assert read.__func__ is EncryptedBlockStore._parse_maybe_encrypted
    with seam.cli_door(os.path.join(ws, "decisions")) as read:
        assert read is None
    with seam.cli_door(None) as read:
        assert read is None


def test_a_foreign_folder_with_a_short_passphrase_makes_no_key_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    away = tmp_path / "away"
    away.mkdir()
    with seam.cli_door(str(away)) as read:
        assert read is None
    assert not (away / ".mind-mem-keys").exists()


def test_mm_vault_scan_of_a_corpus_folder_starts_its_workspace(tmp_path, monkeypatch, capsys) -> None:
    """``mm vault scan $WS/decisions`` with a failed start: the workspace above refuses, and no note is read."""
    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    (tmp_path / "away").mkdir()
    monkeypatch.chdir(tmp_path / "away")
    with pytest.raises(SystemExit) as stop:
        mm_cli.main(["vault", "scan", os.path.join(ws, "decisions")])
    assert stop.value.code == 1 and "cause: passphrase_too_short" in capsys.readouterr().err


def _no_config(tmp_path) -> str:
    """A sealed workspace with its config removed: its corpus folders still make it a workspace."""
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = _workspace(tmp_path)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write("\n[D-20261217-001]\nStatement: the zetaftoken plan\nStatus: active\n")
    encrypt_workspace(ws)
    os.remove(os.path.join(ws, "mind-mem.json"))
    return ws


def test_a_corpus_folder_of_a_workspace_with_no_config_starts_that_workspace(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _no_config(tmp_path)
    for folder in ("decisions", "intelligence", os.path.join("intelligence", "proposed")):
        assert seam.store_root(os.path.join(ws, folder)) == os.path.realpath(ws), folder
    (tmp_path / "away" / "notes").mkdir(parents=True)
    assert seam.store_root(str(tmp_path / "away" / "notes")) is None


@pytest.mark.parametrize("folder", ["decisions", "intelligence"])
def test_mm_vault_scan_of_a_corpus_folder_with_no_config_refuses_and_reads_nothing(tmp_path, monkeypatch, capsys, folder) -> None:
    from _f6_sites import counting

    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _no_config(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    (tmp_path / "away").mkdir()
    monkeypatch.chdir(tmp_path / "away")
    with counting(ws) as opens, pytest.raises(SystemExit) as stop:
        mm_cli.main(["vault", "scan", os.path.join(ws, folder)])
    captured = capsys.readouterr()
    assert stop.value.code == 1 and "cause: passphrase_too_short" in captured.err
    assert opens == [] and "zetaftoken" not in captured.out


def test_mcp_vault_scan_of_a_corpus_folder_with_no_config_refuses_and_reads_nothing(tmp_path, monkeypatch) -> None:
    import json

    from _f6_sites import counting
    from _f6_sweep import call_mcp

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _no_config(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOW_ANY", "true")
    (tmp_path / "away").mkdir()
    with counting(ws) as opens:
        answer = call_mcp("vault_scan", {"vault_root": os.path.join(ws, "decisions")}, str(tmp_path / "away"), "")
    body = json.loads(answer)
    assert body.get("cause") == "passphrase_too_short", answer[:300]
    assert opens == [] and "zetaftoken" not in answer

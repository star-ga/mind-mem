# Copyright 2026 STARGA, Inc.
"""The roots of an ``mm`` verb: the workspace that the verb names, else the current folder, never both.

A verb that names a workspace (a positional ``workspace``, ``--workspace`` or a
``vault_root``) serves that folder only. The current folder (or
``MIND_MEM_WORKSPACE``) is a root only when the verb names none. So a verb that
names a good workspace, run from a folder that holds a corpus folder, makes no
key folder in the current folder, and a damaged salt there does not refuse it.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest

from mind_mem import mm_cli
from mind_mem.init_workspace import init

GOOD = "a-passphrase-long-enough-for-the-kdf"
#: Verbs that name their workspace as a positional argument (measured repros of the defect).
NAMED_VERBS = ("wal-replay", "record-integrity", "wal-status")


def _workspace(root, name: str) -> str:
    ws = str(root / name)
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend="encrypted")
    return ws


def _here(root, *, damaged: bool) -> str:
    """A current folder that holds only ``intelligence/`` (a corpus folder), with a damaged salt when *damaged*."""
    here = root / "here"
    (here / "intelligence").mkdir(parents=True)
    if damaged:
        (here / ".mind-mem-keys").mkdir()
        (here / ".mind-mem-keys" / "salt").write_bytes(b"torn")
    return str(here)


def _run(argv: list[str], cwd: str, monkeypatch, capsys) -> tuple[int, str]:
    monkeypatch.chdir(cwd)
    try:
        rc = mm_cli.main(argv)
    except SystemExit as stop:
        rc = int(stop.code or 0)
    return rc, capsys.readouterr().err


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_NO_AUTO_UPDATE", "1")
    return monkeypatch


@pytest.mark.parametrize("verb", NAMED_VERBS)
def test_a_named_verb_makes_no_key_folder_in_the_current_folder(tmp_path, env, capsys, verb) -> None:
    ws = _workspace(tmp_path, "ws")
    away = tmp_path / "away"
    away.mkdir()
    rc_ref, _ = _run([verb, ws], str(away), env, capsys)
    here = _here(tmp_path, damaged=False)
    rc, err = _run([verb, ws], here, env, capsys)
    assert not os.path.lexists(os.path.join(here, ".mind-mem-keys")), f"mm {verb} <ws> made a key folder in the current folder"
    assert rc == rc_ref, f"mm {verb} <ws> gave rc {rc} from a corpus folder, rc {rc_ref} from a plain folder: {err[-300:]}"


@pytest.mark.parametrize("verb", NAMED_VERBS)
def test_a_damaged_salt_in_the_current_folder_does_not_refuse_a_named_good_workspace(tmp_path, env, capsys, verb) -> None:
    ws = _workspace(tmp_path, "ws")
    away = tmp_path / "away"
    away.mkdir()
    rc_ref, _ = _run([verb, ws], str(away), env, capsys)
    here = _here(tmp_path, damaged=True)
    rc, err = _run([verb, ws], here, env, capsys)
    assert "salt_damaged" not in err, f"mm {verb} <ws> refused on the salt of the current folder: {err[-300:]}"
    assert rc == rc_ref
    with open(os.path.join(here, ".mind-mem-keys", "salt"), "rb") as fh:
        assert fh.read() == b"torn", "the verb changed the key folder of the current folder"


def test_a_verb_that_names_no_workspace_still_starts_the_current_folder(tmp_path, env, capsys) -> None:
    """The control: with no named workspace the current folder is the root, so its damaged salt refuses."""
    here = _here(tmp_path, damaged=True)
    rc, err = _run(["status"], here, env, capsys)
    assert rc == 1 and "cause: salt_damaged" in err, err[-300:]


def test_the_variable_is_the_root_of_a_verb_that_names_no_workspace(tmp_path, env, capsys) -> None:
    bad = _here(tmp_path, damaged=True)
    away = tmp_path / "away"
    away.mkdir()
    env.setenv("MIND_MEM_WORKSPACE", bad)
    rc, err = _run(["status"], str(away), env, capsys)
    assert rc == 1 and "cause: salt_damaged" in err and os.path.realpath(bad) in err, err[-300:]


def test_a_named_damaged_workspace_still_refuses_from_a_good_current_folder(tmp_path, env, capsys) -> None:
    """The named root is started: a damaged salt in the named workspace refuses, whatever the current folder holds."""
    good = _workspace(tmp_path, "good")
    bad = _here(tmp_path, damaged=True)
    rc, err = _run(["record-integrity", bad], good, env, capsys)
    assert rc == 1 and "cause: salt_damaged" in err and os.path.realpath(bad) in err, err[-300:]

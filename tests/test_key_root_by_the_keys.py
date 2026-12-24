"""A workspace with no ``mind-mem.json`` of its own or above: the key folders above a file decide its keys.

A sealed file goes to the nearest key folder whose key opens it (the MAC decides, not the place). A new file goes to
the one key folder above it; with two or more it refuses and names them. With one key folder nothing is opened to
decide, so the normal case derives no key more than before.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD, NEW, _seal

from mind_mem import encryption
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_text import append_text, key_root, write_lock
from mind_mem.storage.refusal import StoreRefused

SRC = str(Path(__file__).resolve().parents[1] / "src")
THIRD = "the passphrase of a third workspace"


def _no_config(tmp_path: Path) -> Path:
    """A workspace made before it had a config: its key folder, a daily log and a corpus file, both sealed."""
    ws = tmp_path / "ws"
    for d in ("memory", "decisions", "intelligence"):
        (ws / d).mkdir(parents=True)
    (ws / "memory" / "2026-12-23.md").write_text("# 2026-12-23\n\n- decided: plan nine for the alpha service\n", encoding="utf-8")
    (ws / "decisions" / "DECISIONS.md").write_text("[D-20261223-001]\nStatement: plan nine\nStatus: active\n", encoding="utf-8")
    for rel in ("memory/2026-12-23.md", "decisions/DECISIONS.md"):
        _seal(str(ws), str(ws / rel))
    return ws


def _second_key(ws: Path) -> tuple[Path, Path]:
    """An older version made ``memory/.mind-mem-keys``; a file under it is sealed with that key."""
    EncryptionManager(str(ws.parent / "apart"), GOOD)  # made apart: a start makes no second key over sealed files any more
    os.rename(ws.parent / "apart" / ".mind-mem-keys", ws / "memory" / ".mind-mem-keys")
    second = EncryptionManager(str(ws / "memory"), GOOD)
    note = ws / "memory" / "NOTE.md"
    note.write_bytes(second.encrypt(b"only the second key opens this"))
    return ws / "memory", note


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "mind_mem.compaction", "{ws}", "--dry-run"],
        ["-m", "mind_mem._recall_core", "--workspace", "{ws}", "--query", "plan nine"],
        ["-m", "mind_mem.capture", "{ws}", "--scan-all"],
    ],
    ids=["compaction", "recall", "capture"],
)
def test_a_command_on_a_workspace_with_keys_and_no_config_runs_and_keeps_its_files_sealed(tmp_path: Path, command: list[str]) -> None:
    ws = _no_config(tmp_path)
    env = dict(os.environ, PYTHONPATH=SRC, MIND_MEM_ENCRYPTION_PASSPHRASE=GOOD)
    proc = subprocess.run(
        [sys.executable, *(a.format(ws=ws) for a in command)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=tmp_path,
    )
    assert proc.returncode == 0 and "Traceback" not in proc.stderr, proc.stdout + proc.stderr
    em = EncryptionManager(str(ws), GOOD)
    for rel in ("memory/2026-12-23.md", "decisions/DECISIONS.md"):
        assert b"plan nine" in em.decrypt_file(str(ws / rel))  # still sealed, still opens with the workspace key
    assert not (ws / "memory" / ".mind-mem-keys").exists()


def test_a_log_of_the_second_key_folder_is_read_with_its_key_and_the_logs_beside_it_with_theirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.sealed_text import tail_by, text_by
    from mind_mem.storage.corpus_files import start_reader

    ws = _no_config(tmp_path)
    second, note = _second_key(ws)
    foreign = ws / "memory" / "FOREIGN.md"
    (tmp_path / "other").mkdir()
    foreign.write_bytes(EncryptionManager(str(tmp_path / "other"), THIRD).encrypt(b"no key of this workspace opens this"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    read = start_reader(str(ws))
    assert text_by(read, str(note)) == "only the second key opens this"
    assert tail_by(read, str(note), 5) == (" this", True)
    assert "plan nine" in text_by(read, str(ws / "memory" / "2026-12-23.md"))
    with pytest.raises(StoreRefused, match=r"\(2 tried\)"):
        text_by(read, str(foreign))


def test_the_logs_of_a_second_key_folder_cost_its_key_one_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import encryption
    from mind_mem.sealed_text import text_by
    from mind_mem.storage.corpus_files import start_reader

    ws = _no_config(tmp_path)
    second, _note = _second_key(ws)
    manager = EncryptionManager(str(second), GOOD)
    logs = [second / f"2026-11-{day}.md" for day in range(10, 16)]
    for log in logs:
        log.write_bytes(manager.encrypt(log.name.encode("utf-8")))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    read, made, real = start_reader(str(ws)), [], encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *a, **k: made.append(1) or real(*a, **k))
    assert text_by(read, str(logs[0])) == logs[0].name
    first = len(made)
    assert first >= 1
    assert [text_by(read, str(log)) for log in logs[1:]] == [log.name for log in logs[1:]]
    assert len(made) == first, "a key was derived again for a later log"


def test_with_a_config_a_file_of_a_second_key_folder_refuses_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_text import text_by
    from mind_mem.storage.corpus_files import start_reader

    ws = _no_config(tmp_path)
    _second, note = _second_key(ws)
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    with pytest.raises(StoreRefused, match="cannot decrypt 'NOTE.md'"):
        text_by(start_reader(str(ws)), str(note))


def test_with_one_key_folder_the_file_is_not_opened_to_decide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    calls: list[int] = []
    real = encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert key_root(str(ws / "memory" / "2026-12-23.md")) == os.path.realpath(ws)
    assert calls == []


def test_the_nearest_key_folder_whose_key_opens_the_file_decides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second key folder in ``memory/`` keeps its file; a log there sealed with the workspace key goes to the workspace."""
    ws = _no_config(tmp_path)
    second, note = _second_key(ws)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    calls: list[int] = []
    real = encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert key_root(str(note)) == os.path.realpath(second)
    assert len(calls) == 1  # the nearest opened it
    calls.clear()
    log = ws / "memory" / "2026-12-23.md"
    assert key_root(str(log)) == os.path.realpath(ws)
    assert len(calls) == 2  # one derivation for each key folder tried
    with write_lock(str(log)):
        append_text(str(log), NEW)
    assert EncryptionManager(str(ws), GOOD).decrypt_file(str(log)).decode("utf-8").endswith(NEW)


def test_a_file_that_no_key_above_opens_refuses_and_counts_the_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    _second, _note = _second_key(ws)
    other = tmp_path / "other"
    other.mkdir()
    foreign = ws / "memory" / "FOREIGN.md"
    foreign.write_bytes(EncryptionManager(str(other), THIRD).encrypt(b"no key of this workspace opens this"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    with pytest.raises(StoreRefused, match=r"no key folder above it opens the file \(2 tried\)") as info:
        key_root(str(foreign))
    assert "mind-mem.json" not in str(info.value)


def test_a_new_file_under_two_key_folders_refuses_and_names_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    _second_key(ws)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    with pytest.raises(StoreRefused, match=r"more than one key folder is above it \(memory, ws\): add a mind-mem.json"):
        key_root(str(ws / "memory" / "NEW.md"))


def test_a_new_file_under_one_key_folder_goes_to_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert key_root(str(ws / "memory" / "NEW.md")) == os.path.realpath(ws)


def test_with_a_config_above_the_five_rules_hold_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ws/memory`` holds a corpus folder and no config, under a configured ``ws``: the keys do not decide here."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory" / "intelligence").mkdir(parents=True)
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    EncryptionManager(str(ws), GOOD)
    assert key_root(str(ws / "memory" / "intelligence" / "SIGNALS.md")) == os.path.realpath(ws / "memory")
    assert not (ws / "memory" / ".mind-mem-keys").exists()


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_mode, p.stat().st_size) for p in [folder, *folder.rglob("*")]}


def test_an_empty_key_folder_above_and_below_is_not_a_holder_and_is_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Key folders left by an interrupted start, above the workspace and in ``memory/``: no salt, no mode, nothing made."""
    ws = _no_config(tmp_path)
    above, below = tmp_path / ".mind-mem-keys", ws / "memory" / ".mind-mem-keys"
    for folder in (above, below):
        folder.mkdir(mode=0o755)
        folder.chmod(0o755)
    before = {**_snapshot(above), **_snapshot(below)}
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    log = ws / "memory" / "2026-12-23.md"
    assert key_root(str(log)) == os.path.realpath(ws)
    assert {**_snapshot(above), **_snapshot(below)} == before
    assert b"plan nine" in EncryptionManager(str(ws), GOOD).decrypt_file(str(log))
    assert key_root(str(ws / "memory" / "NEW.md")) == os.path.realpath(ws)  # one holder: a new file goes to it


def test_a_damaged_salt_in_the_nearest_key_folder_is_named_and_written_never(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    second, _note = _second_key(ws)
    salt = second / ".mind-mem-keys" / "salt"
    salt.write_bytes(b"short")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert key_root(str(ws / "memory" / "2026-12-23.md")) == os.path.realpath(ws)  # the workspace key still opens the log
    other = tmp_path / "other"
    other.mkdir()
    foreign = ws / "memory" / "FOREIGN.md"
    foreign.write_bytes(EncryptionManager(str(other), THIRD).encrypt(b"no key of this workspace opens this"))
    with pytest.raises(StoreRefused, match=r"\(2 tried\); the salt of 'memory' is damaged"):
        key_root(str(foreign))
    assert salt.read_bytes() == b"short"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a file with no read right")
def test_a_salt_with_no_right_to_read_is_named_with_its_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _no_config(tmp_path)
    second, _note = _second_key(ws)
    salt = second / ".mind-mem-keys" / "salt"
    salt.chmod(0)
    other = tmp_path / "other"
    other.mkdir()
    foreign = ws / "memory" / "FOREIGN.md"
    foreign.write_bytes(EncryptionManager(str(other), THIRD).encrypt(b"no key of this workspace opens this"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    try:
        with pytest.raises(StoreRefused, match=r"the salt of 'memory' cannot be read \(PermissionError\)") as info:
            key_root(str(foreign))
        assert str(tmp_path) not in str(info.value)
    finally:
        salt.chmod(0o600)

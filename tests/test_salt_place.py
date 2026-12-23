"""No second salt inside a workspace: five commands on ``ws/memory`` refuse, an old second salt still opens, doctor names it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem.encryption import EncryptionManager
from mind_mem.storage.refusal import StoreRefused

GOOD = "the right passphrase of this store"
SRC = str(Path(__file__).resolve().parents[1] / "src")

COMMANDS = {
    "recall": ["-m", "mind_mem._recall_core", "--workspace", "{mem}", "--query", "alpha"],
    "intel_scan": ["-m", "mind_mem.intel_scan", "{mem}"],
    "compaction": ["-m", "mind_mem.compaction", "{mem}"],
    "cron_runner": ["-m", "mind_mem.cron_runner", "{mem}"],
    "capture": ["-m", "mind_mem.capture", "{mem}"],
}


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    """A sealed workspace ``ws``, and ``ws/memory`` holding a corpus folder, as an earlier run of 5.0.4 leaves it."""
    ws = tmp_path / "ws"
    for d in ("decisions", "tasks", "entities", "intelligence", "memory/intelligence"):
        (ws / d).mkdir(parents=True)
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    (ws / "decisions" / "DECISIONS.md").write_text("[D-20261223-001]\nStatement: alpha beta\nStatus: active\n", encoding="utf-8")
    EncryptionManager(str(ws), GOOD)
    return ws, ws / "memory"


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_a_command_on_a_folder_inside_the_workspace_refuses_and_makes_no_second_salt(tmp_path: Path, name: str) -> None:
    ws, mem = _workspace(tmp_path)
    env = dict(os.environ, PYTHONPATH=SRC, MIND_MEM_ENCRYPTION_PASSPHRASE=GOOD)
    args = [a.format(mem=mem) for a in COMMANDS[name]]
    proc = subprocess.run(
        [sys.executable, *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, cwd=tmp_path
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "is inside the workspace 'ws'" in proc.stderr, proc.stderr
    assert not (mem / ".mind-mem-keys").exists()


def test_the_refusal_comes_before_any_folder_is_made(tmp_path: Path) -> None:
    ws, mem = _workspace(tmp_path)
    with pytest.raises(StoreRefused, match="'memory' has no mind-mem.json and is inside the workspace 'ws'") as info:
        EncryptionManager(str(mem), GOOD)
    assert info.value.cause == "start_failed"
    assert not (mem / ".mind-mem-keys").exists()


def _old_second_salt(tmp_path: Path) -> tuple[Path, Path, Path]:
    """An older version made ``ws/memory/.mind-mem-keys`` and sealed a file under it."""
    ws, mem = _workspace(tmp_path)
    os.rename(ws / "mind-mem.json", ws / "config.away")
    keys = os.rename(ws / ".mind-mem-keys", ws / "keys.away")
    old = EncryptionManager(str(mem), GOOD)
    os.rename(ws / "config.away", ws / "mind-mem.json")
    os.rename(ws / "keys.away", ws / ".mind-mem-keys")
    sealed = mem / "intelligence" / "NOTE.md"
    sealed.write_bytes(old.encrypt(b"only the second key opens this"))
    assert keys is None
    return ws, mem, sealed


def test_an_existing_second_salt_is_not_touched_and_still_opens_its_file(tmp_path: Path) -> None:
    _ws, mem, sealed = _old_second_salt(tmp_path)
    salt = (mem / ".mind-mem-keys" / "salt").read_bytes()
    assert EncryptionManager(str(mem), GOOD).decrypt(sealed.read_bytes()) == b"only the second key opens this"
    assert (mem / ".mind-mem-keys" / "salt").read_bytes() == salt


def test_doctor_names_the_second_key_folder_and_counts_the_files_only_it_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.doctor_cache import second_keys

    ws, _mem, _sealed = _old_second_salt(tmp_path)
    workspace_key = EncryptionManager(str(ws), GOOD)
    (ws / "decisions" / "SEALED.md").write_bytes(workspace_key.encrypt(b"the workspace key opens this"))
    (ws / "memory" / "intelligence" / "OURS.md").write_bytes(workspace_key.encrypt(b"under memory, but the workspace key opens it"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert second_keys(str(ws)) == {
        "second_key_folders": [
            {
                "folder": "memory",
                "note": "a second key folder in memory, made by an older version",
                "files_only_it_opens": 1,
                "checked": True,
            }
        ]
    }


def test_doctor_reports_the_second_key_folder(tmp_path: Path) -> None:
    ws, _mem, _sealed = _old_second_salt(tmp_path)
    env = dict(os.environ, PYTHONPATH=SRC, MIND_MEM_ENCRYPTION_PASSPHRASE=GOOD, MIND_MEM_WORKSPACE=str(ws))
    proc = subprocess.run(
        [sys.executable, "-m", "mind_mem.mm_cli", "doctor"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=ws,
    )
    report = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert report["second_key_folders"][0]["note"] == "a second key folder in memory, made by an older version", proc.stdout


def test_a_new_workspace_with_no_config_and_nothing_above_works_as_before(tmp_path: Path) -> None:
    ws = tmp_path / "fresh"
    ws.mkdir()
    em = EncryptionManager(str(ws), GOOD)
    assert (ws / ".mind-mem-keys" / "salt").is_file()
    assert em.decrypt(em.encrypt(b"x")) == b"x"


def _assert_named(entry: dict[str, object], kind: str, where: str) -> None:
    assert entry["folder"] == "memory" and entry["checked"] is False, entry
    assert entry["why"] == f"{kind} at {where}", entry
    assert GOOD not in str(entry) and "only the second key opens" not in str(entry), entry


def test_doctor_names_a_damaged_salt_and_runs_its_other_checks(tmp_path: Path) -> None:
    ws, mem, _sealed = _old_second_salt(tmp_path)
    (mem / ".mind-mem-keys" / "salt").write_bytes(b"short")
    env = dict(os.environ, PYTHONPATH=SRC, MIND_MEM_ENCRYPTION_PASSPHRASE=GOOD, MIND_MEM_WORKSPACE=str(ws))
    proc = subprocess.run(
        [sys.executable, "-m", "mind_mem.mm_cli", "doctor"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=ws,
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    report = json.loads(proc.stdout[proc.stdout.index("{") :])
    _assert_named(report["second_key_folders"][0], "ValueError", os.path.join("memory", ".mind-mem-keys"))
    assert "sqlite_recall_db" in report and "in_sync" in report, report  # the checks after it ran
    assert (mem / ".mind-mem-keys" / "salt").read_bytes() == b"short"  # nothing written into the old folder


def test_doctor_names_a_short_passphrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.doctor_cache import second_keys

    ws, _mem, _sealed = _old_second_salt(tmp_path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short")
    (entry,) = second_keys(str(ws))["second_key_folders"]
    _assert_named(entry, "ValueError", os.path.join("memory", ".mind-mem-keys"))
    assert "short" not in str(entry)


def test_doctor_counts_on_past_a_file_that_cannot_be_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file gone between the walk and the open (here a link to nothing): it is named, and the others are counted."""
    from mind_mem.doctor_cache import second_keys

    ws, mem, _sealed = _old_second_salt(tmp_path)
    (mem / "intelligence" / "GONE.md").symlink_to(mem / "intelligence" / "nowhere.md")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    (entry,) = second_keys(str(ws))["second_key_folders"]
    _assert_named(entry, "FileNotFoundError", os.path.join("memory", "intelligence", "GONE.md"))
    assert (entry["files_only_it_opens"], entry["files_not_read"]) == (1, 1), entry


def test_doctor_names_a_key_service_that_does_not_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for a key service set up for the folder that does not answer: the key does not start."""
    from mind_mem import encryption
    from mind_mem.doctor_cache import second_keys

    ws, _mem, _sealed = _old_second_salt(tmp_path)

    def no_answer(_keys_dir: str) -> None:
        raise ConnectionError("the key service at kms.internal does not answer")

    monkeypatch.setattr(encryption, "_kms_envelope_cipher", no_answer)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    (entry,) = second_keys(str(ws))["second_key_folders"]
    _assert_named(entry, "ConnectionError", os.path.join("memory", ".mind-mem-keys"))
    assert "kms.internal" not in str(entry)

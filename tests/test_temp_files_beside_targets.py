# Copyright 2026 STARGA, Inc.
"""A link that waits under a temporary or backup name next to a target is never written through.

A cloned or unpacked folder can hold any link. Every writer below is run through its own function with links under
the names that a temporary file of its target could have; each linked file must stay as it was, and the target must
be a regular file with the new content.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import pytest
from test_file_share import PASSPHRASE, _workspace
from test_file_share_state_files import WRITERS as STATE_WRITERS

from mind_mem import (
    apply_engine,
    client_config_io,
    encryption,
    hash_chain_v2,
    init_workspace,
    intel_scan,
    mm_cli,
    model_pin,
    proposal_sink,
    self_update,
    served_ledger,
    spec_binding,
    undo_journal,
    write_ids,
)
from mind_mem.ingestion_pipeline import WriteAheadLog

ROOT = Path(__file__).resolve().parents[1]
CANARY = "a file of the user, outside the folder, that must stay\n"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the test plants symbolic links")


@pytest.fixture(autouse=True)
def _own_state(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path_factory.mktemp("state")
    monkeypatch.setattr(self_update, "STATE_DIR", folder)
    monkeypatch.setattr(self_update, "STATE_FILE", folder / "update_state.json")
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(folder / "gate.json"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)


def _text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _put(path: str | Path, data: object) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return str(path)


def _temp_names(path: str) -> list[str]:
    """The names that a temporary file of *path* could have if it were built from the name of *path*."""
    return [f"{path}{tail}" for tail in (".tmp", f".{os.getpid()}.tmp", ".part", ".rotate.tmp", ".restore_tmp", ".migrating")]


def _plant(tmp_path: Path, names: list[str]) -> list[Path]:
    """A link under each of *names*, each to its own canary outside the workspace. Returns the canaries."""
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    canaries = []
    for name in names:
        canary = outside / f"canary-{len(list(outside.iterdir()))}"
        canary.write_text(CANARY, encoding="utf-8")
        canary.chmod(0o600)
        os.makedirs(os.path.dirname(name), exist_ok=True)
        os.symlink(canary, name)
        canaries.append(canary)
    return canaries


def _assert_untouched(canaries: list[Path]) -> None:
    changed = [c.name for c in canaries if c.read_bytes() != CANARY.encode() or stat.S_IMODE(c.stat().st_mode) != 0o600]
    assert not changed, f"written through a planted link: {changed}"


def _assert_regular(path: str) -> None:
    assert stat.S_ISREG(os.lstat(path).st_mode), f"{path} is not a regular file"


# --- every writer of the state-file registry ---------------------------------


@pytest.mark.parametrize("site", STATE_WRITERS, ids=lambda f: f.__name__[3:])
def test_a_state_writer_leaves_a_planted_link_alone(site, tmp_path: Path) -> None:
    path, write, landed = site(_workspace(tmp_path))
    canaries = _plant(tmp_path, _temp_names(path))
    write()
    _assert_untouched(canaries)
    _assert_regular(path)
    assert landed()


# --- the writers that the registry does not drive -----------------------------


def _s_arming(ws: str, _monkeypatch):
    config = _put(os.path.join(ws, "mind-mem.json"), {"n": 1})
    paths = spec_binding.arming_record_paths(config, ws)
    return list(paths), lambda: spec_binding.record_arming(config, ws, spec_hash="h"), lambda p: json.loads(_text(p))["spec_hash"] == "h"


def _s_new_vault_note(ws: str, monkeypatch):
    from mind_mem.mcp.tools import agent

    vault = os.path.join(ws, "vault")
    os.makedirs(os.path.join(vault, "notes"))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", vault)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")

    def write() -> None:
        out = json.loads(agent.vault_sync(vault, "N-1", "notes/new.md", "body text of the caller"))
        assert "written" in out, out

    return [os.path.join(vault, "notes", "new.md")], write, lambda p: "body text of the caller" in _text(p)


def _s_apply_intel_state(ws: str, _monkeypatch):
    path = os.path.join(ws, "memory", "intel-state.json")
    return [path], lambda: apply_engine._save_intel_state(ws, {"n": 2}), lambda p: json.loads(_text(p)) == {"n": 2}


def _s_scan_intel_state(ws: str, _monkeypatch):
    path = os.path.join(ws, "memory", "intel-state.json")
    return [path], lambda: intel_scan.save_intel_state(ws, {"n": 3}), lambda p: json.loads(_text(p)) == {"n": 3}


def _s_proposal_status(ws: str, _monkeypatch):
    block = "[P-20261226-001]\nProposalId: P-20261226-001\nStatus: staged\n\n---\n"
    path = _put(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), block)
    write = lambda: proposal_sink.write_proposal_status(path, "P-20261226-001", "rejected")  # noqa: E731
    return [path], write, lambda p: "Status: rejected" in _text(p)


def _journal(ws: str) -> str:
    head = {"k": "head", "token": "t", "ws": os.path.realpath(ws), "snap_id": "s1"}
    return _put(undo_journal.journal_path(ws, "apply-t"), json.dumps(head) + "\n")


def _s_seal(ws: str, _monkeypatch):
    journal = _journal(ws)
    snap = os.path.join(ws, "s1")  # the sealed journal names its folder
    os.makedirs(snap)
    path = os.path.join(snap, undo_journal.SEALED)
    return [path], lambda: undo_journal.seal(journal, snap), lambda p: undo_journal.load_sealed(snap)[0] is not None


def _s_reopen(ws: str, _monkeypatch):
    journal = undo_journal.load(_journal(ws))
    assert journal is not None
    path = undo_journal.journal_path(ws, f"rollback-{os.getpid()}-s1")
    return [path], lambda: undo_journal.reopen(ws, journal, "rollback"), lambda p: '"undo_pending"' in _text(p)


def _s_chain_head(ws: str, _monkeypatch):
    db = os.path.join(ws, "chain.db")
    path = hash_chain_v2.head_path(db)
    return [path], lambda: hash_chain_v2.write_head(db, "abc"), lambda p: _text(p) == "abc\n"


def _s_served_head(ws: str, _monkeypatch):
    path = served_ledger._head_path(ws)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return [path], lambda: served_ledger._write_head(ws, "abc"), lambda p: _text(p) == "abc\n"


def _s_write_ids(ws: str, _monkeypatch):
    os.makedirs(os.path.join(ws, ".mind-mem-wal"), exist_ok=True)
    corpus = _put(os.path.join(ws, "decisions", "DECISIONS.md"), "x")
    path = write_ids.sidecar_path(corpus)
    assert path is not None
    return [path], lambda: write_ids.stamp(corpus, {"D-1": "w"}), lambda p: json.loads(_text(p))["ids"] == {"D-1": "w"}


def _s_ingest_compact(ws: str, _monkeypatch):
    log = WriteAheadLog(os.path.join(ws, "memory", "ingest.wal"))
    log.append({"n": 1})
    log.append({"n": 2})
    log.advance(1)
    log.compact_bytes = 0
    return [log._path], log.compact, lambda p: _text(p) == '{"n":2}\n'


def _s_rotate(ws: str, _monkeypatch):
    path = _put(os.path.join(ws, "decisions", "DECISIONS.md"), "the sealed text\n")
    manager = encryption.EncryptionManager(ws, PASSPHRASE)
    manager.encrypt_file(path)
    write = lambda: manager.rotate_key("another passphrase 42", [path])  # noqa: E731
    return [path], write, lambda p: encryption.EncryptionManager(ws, "another passphrase 42").decrypt_file(p) == b"the sealed text\n"


def _s_model_download(ws: str, monkeypatch):
    body = b"a small model"
    wanted = model_pin.ModelFile(len(body), hashlib.sha256(body).hexdigest())
    monkeypatch.setitem(model_pin.FILES, "small.gguf", wanted)
    monkeypatch.setattr(model_pin, "url_of", lambda _name: "https://invalid.example/small.gguf")
    monkeypatch.setattr(model_pin.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(body))
    path = os.path.join(ws, "small.gguf")
    return [path], lambda: model_pin.download("small.gguf", path), lambda p: Path(p).read_bytes() == body


def _s_modelfile(ws: str, monkeypatch):
    dest = _put(os.path.join(ws, "model", "m.gguf"), "g")
    monkeypatch.setattr(model_pin, "holds", lambda *_a: True)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(subprocess, "run", lambda *a, **_k: subprocess.CompletedProcess(a, 0, "", ""))

    def write() -> None:
        assert mm_cli.main(["install-model", "--dest", dest]) == 0

    path = os.path.join(os.path.realpath(os.path.dirname(dest)), "Modelfile")
    return [path], write, lambda p: _text(p).startswith("FROM ")


def _s_pod_host_key(ws: str, monkeypatch):
    sys.path.insert(0, str(ROOT))
    try:
        from train import pod_host_key
    finally:
        sys.path.remove(str(ROOT))
    path = Path(ws) / "pod" / "known_hosts"
    path.parent.mkdir()
    monkeypatch.setattr(pod_host_key, "KNOWN_HOSTS", path)
    monkeypatch.setenv("MM_POD_HOST_KEY", "ssh-ed25519 AAAA")
    return [str(path)], lambda: pod_host_key.pin_host("192.0.2.1", 22), lambda p: "192.0.2.1 ssh-ed25519" in _text(p)


SITES: list[Callable] = [value for name, value in sorted(globals().items()) if name.startswith("_s_")]


@pytest.mark.parametrize("site", SITES, ids=lambda f: f.__name__[3:])
def test_a_writer_leaves_a_planted_link_alone(site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, write, landed = site(_workspace(tmp_path), monkeypatch)
    canaries = _plant(tmp_path, [name for path in paths for name in _temp_names(path)])
    write()
    _assert_untouched(canaries)
    for path in paths:
        _assert_regular(path)
        assert landed(path), path


# --- the three ways a user meets it ------------------------------------------


def test_init_and_config_set_in_a_folder_that_holds_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    names = [str(clone / f"{name}.tmp") for name in (".spec_binding.json", ".spec_armed.json", "mind-mem.json")]
    canaries = _plant(tmp_path, names)
    assert init_workspace.main([str(clone)]) in (0, None)
    _assert_untouched(canaries)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(clone))
    assert mm_cli.main(["config", "set", "auto_recall", "false"]) == 0
    _assert_untouched(canaries)
    for name in (".spec_binding.json", ".spec_armed.json", "mind-mem.json"):
        _assert_regular(str(clone / name))
    assert json.loads(_text(clone / "mind-mem.json"))["auto_recall"] is False
    assert spec_binding.SpecBindingManager(str(clone / "mind-mem.json")).verify()[0]


def test_a_link_at_a_final_name_is_not_written_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(clone))
    assert init_workspace.main([str(clone)]) in (0, None)
    today = time.strftime("%Y-%m-%d")
    reports = ("maintenance/intel-report.txt", "maintenance/validation-report.txt", f"intelligence/state/snapshots/S-{today}.json")
    for name in reports:
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).unlink(missing_ok=True)
    canaries = _plant(tmp_path, [str(clone / name) for name in reports])
    for module in ("intel_scan", "validate_py"):
        done = subprocess.run(
            [sys.executable, "-m", f"mind_mem.{module}", str(clone)], capture_output=True, text=True, encoding="utf-8", timeout=120
        )
        assert "Traceback" not in done.stderr, done.stderr
    _assert_untouched(canaries)
    for name in reports[:2]:
        _assert_regular(str(clone / name))


@pytest.mark.parametrize("name", ["mind-mem.json", "MEMORY.md", "decisions/DECISIONS.md", "maintenance/validate.sh"])
def test_init_makes_no_file_behind_a_link_to_nothing(name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clone, outside = tmp_path / "clone", tmp_path / "outside"
    (clone / name).parent.mkdir(parents=True)
    outside.mkdir()
    (clone / name).symlink_to(outside / "made")
    with pytest.raises(SystemExit):
        init_workspace.main([str(clone)])
    assert name in capsys.readouterr().err and list(outside.iterdir()) == []


@pytest.mark.parametrize("config", [True, False], ids=["with a config", "without one"])
def test_text_is_not_added_to_a_file_outside_of_the_workspace(tmp_path: Path, config: bool) -> None:
    from mind_mem.private_files import connect_private, named_output, owner_only

    ws, outside = tmp_path / "ws", tmp_path / "outside.txt"
    (ws / "decisions").mkdir(parents=True)
    if config:
        _put(ws / "mind-mem.json", {})
    outside.write_text(CANARY, encoding="utf-8")
    for name in ("log", "text", "nothing"):
        (ws / name).symlink_to(outside if name != "nothing" else tmp_path / "absent")
    with pytest.raises(OSError, match="leads out of the workspace"):
        open(ws / "log", "a", encoding="utf-8", opener=owner_only)
    with open(ws / "text", "w", encoding="utf-8", opener=owner_only) as handle:
        handle.write("new")
    assert _text(ws / "text") == "new" and not (ws / "text").is_symlink() and _text(outside) == CANARY
    with pytest.raises(sqlite3.OperationalError):
        connect_private(ws / "nothing")
    assert not (tmp_path / "absent").exists()
    other = tmp_path / "other.db"
    with contextlib.closing(sqlite3.connect(other)) as conn, conn:
        conn.execute("CREATE TABLE theirs (x)")
    before = other.read_bytes()
    (ws / "recall.db").symlink_to(other)
    with pytest.raises(sqlite3.OperationalError, match="leads out of the workspace"):
        connect_private(ws / "recall.db")
    assert other.read_bytes() == before
    (ws / "export").symlink_to(tmp_path / "named")
    with open(ws / "export", "w", encoding="utf-8", opener=named_output) as handle:  # the user named it
        handle.write("export")
    assert _text(tmp_path / "named") == "export"


def test_a_link_of_the_owner_is_followed(tmp_path: Path) -> None:
    """Inside of the workspace, below a folder that is a link, and for an output that the user names."""
    from mind_mem.private_files import owner_only

    ws, disk = tmp_path / "ws", tmp_path / "disk"
    (ws / "memory").mkdir(parents=True)
    disk.mkdir()
    _put(ws / "mind-mem.json", {})
    (ws / "memory" / "a").symlink_to(ws / "real")
    (ws / "moved").symlink_to(disk)
    (disk / "b").symlink_to(disk / "real")
    (tmp_path / "out").symlink_to(disk / "named")
    for path, goal in ((ws / "memory" / "a", ws / "real"), (ws / "moved" / "b", disk / "real"), (tmp_path / "out", disk / "named")):
        for mode in ("w", "a"):
            with open(path, mode, encoding="utf-8", opener=owner_only) as handle:
                handle.write(mode)
        assert _text(goal) == "wa" and path.is_symlink()


# --- backup names are built from the clock ------------------------------------


def _stamped(path: str, step: str) -> list[str]:
    """Every backup name of *path* that the next minute can give."""
    now = time.time()
    stamps = {time.strftime("%Y%m%d-%H%M%S", time.localtime(now + s)) for s in range(-2, 60)}
    return [f"{path}{client_config_io.BACKUP_INFIX}{step}{stamp}" for stamp in sorted(stamps)]


def _backups(path: str) -> list[Path]:
    name = os.path.basename(path) + client_config_io.BACKUP_INFIX
    return [p for p in Path(path).parent.iterdir() if p.name.startswith(name) and not p.is_symlink()]


def test_a_client_config_backup_is_a_new_file(tmp_path: Path) -> None:
    config = _put(tmp_path / "client" / "mcp.json", '{"mine": 1}')
    os.chmod(config, 0o640)
    canaries = _plant(tmp_path, _stamped(config, ""))
    dangling = [f"{name}-1" for name in _stamped(config, "")]
    for name in dangling:
        os.symlink(tmp_path / "outside" / "absent", name)
    backup = client_config_io.backup_file(config)
    _assert_untouched(canaries)
    assert not (tmp_path / "outside" / "absent").exists()
    _assert_regular(backup)
    assert _text(backup) == '{"mine": 1}' and stat.S_IMODE(os.stat(backup).st_mode) == 0o640


def test_the_uninstall_backup_is_a_new_file(tmp_path: Path) -> None:
    program = re.search(r"<<'PYEOF'\n(.*?)\nPYEOF\n", _text(ROOT / "uninstall.sh"), re.DOTALL)
    assert program is not None
    config = _put(tmp_path / "client" / "mcp.json", '{"mcpServers": {"mind-mem": {}, "mine": {}}}')
    canaries = _plant(tmp_path, _stamped(config, "uninstall-"))
    done = subprocess.run(
        [sys.executable, "-P", "-", config, "json", "mcpServers", "mind-mem"],
        input=program.group(1),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    _assert_untouched(canaries)
    assert json.loads(_text(config)) == {"mcpServers": {"mine": {}}}
    assert [json.loads(_text(p)) for p in _backups(config)] == [{"mcpServers": {"mind-mem": {}, "mine": {}}}]

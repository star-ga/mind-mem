# Copyright 2026 STARGA, Inc.
"""A command that stays up keeps no key between the searches it serves.

``mm serve`` and ``mm ingest-serve`` run as real processes over an encrypted
workspace. Between their requests another caller rotates the salt three times
(the same passphrase). Each search derives the key once and answers with every
row, and each event is stored, after each rotation: the process runs outside
any key scope, so each search opens its own.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mind_mem import encryption
from mind_mem.encryption import EncryptionManager
from mind_mem.init_workspace import init

PASSPHRASE = "the passphrase of the server store"
WORDS = ("oneword", "twoword", "taskword")
CHILD = """
import sys
from mind_mem import encryption as e
real = e._pbkdf2
def few(p, s, iterations=7):
    print("DERIVED", file=sys.stderr, flush=True)
    return real(p, s, 7)
e._pbkdf2 = few
from mind_mem import mm_cli
sys.exit(mm_cli.main(sys.argv[1:]))
"""


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object) -> str:
    monkeypatch.setattr(encryption._pbkdf2, "__defaults__", (7,))
    root = str(tmp_path / "ws")
    with contextlib.redirect_stdout(io.StringIO()):
        init(root, backend="encrypted")
    for path, (bid, word) in {
        "decisions/DECISIONS.md": ("D-20260101-001", WORDS[0]),
        "tasks/TASKS.md": ("T-20260101-003", WORDS[2]),
    }.items():
        text = f"[{bid}]\nDate: 2026-01-01\nStatus: active\nStatement: zebra launch {word}\n\n"
        if bid.startswith("D-"):
            text += f"[D-20260101-002]\nDate: 2026-01-01\nStatus: active\nStatement: zebra launch {WORDS[1]}\n\n"
        Path(root, path).write_text(text, encoding="utf-8")
    config = Path(root, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["recall"] = {**data.get("recall", {}), "backend": "scan"}
    data.update(extra)
    config.write_text(json.dumps(data), encoding="utf-8")
    from mind_mem.governance_gate import config_path_for
    from mind_mem.spec_binding import SpecBindingManager

    SpecBindingManager(config_path_for(root)).rebind(config_path_for(root))
    return root


def _rotate(root: str) -> None:
    """A whole rotation by another caller, with the same passphrase: a new salt."""
    EncryptionManager(root, PASSPHRASE).rotate_key(PASSPHRASE, [])


@contextlib.contextmanager
def _running(root: str, argv: list[str], log: Path) -> object:
    env = {**os.environ, "MIND_MEM_WORKSPACE": root, "MIND_MEM_ENCRYPTION_PASSPHRASE": PASSPHRASE}
    env["PYTHONPATH"] = os.pathsep.join([str(Path(encryption.__file__).parents[1]), env.get("PYTHONPATH", "")])
    with log.open("w+", encoding="utf-8") as out:
        child = subprocess.Popen([sys.executable, "-u", "-c", CHILD, *argv], env=env, cwd=root, stdout=out, stderr=out)
        try:
            yield child
        finally:
            child.terminate()
            child.wait(10)


def _post(url: str, body: dict[str, object]) -> tuple[int, str]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as refused:
        return refused.code, refused.read().decode()


def _wait(url: str) -> None:
    for _ in range(120):
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except urllib.error.HTTPError:
            return
        except OSError:
            time.sleep(0.15)
    pytest.fail(f"the server did not answer at {url}")


def test_mm_serve_answers_every_search_with_one_derivation_after_three_rotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, port, log = _workspace(tmp_path, monkeypatch), _port(), tmp_path / "serve.log"
    with _running(root, ["serve", "--host", "127.0.0.1", "--port", str(port), "--allow-unauthenticated-localhost"], log):
        _wait(f"http://127.0.0.1:{port}/v1/health")
        for rotation in range(4):
            if rotation:
                _rotate(root)
            for _ in range(2):
                before = log.read_text(encoding="utf-8").count("DERIVED")
                code, body = _post(f"http://127.0.0.1:{port}/v1/recall", {"query": "zebra launch", "limit": 10})
                assert (code, [w in body for w in WORDS]) == (200, [True] * 3), (rotation, body[:300])
                assert log.read_text(encoding="utf-8").count("DERIVED") - before == 1, (rotation, log.read_text(encoding="utf-8")[-600:])


def test_mm_ingest_serve_stores_every_event_after_three_rotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, port, log = _workspace(tmp_path, monkeypatch, v4={"ingest_serve": {"enabled": True}}), _port(), tmp_path / "ingest.log"
    with _running(root, ["ingest-serve", "--host", "127.0.0.1", "--port", str(port), "--interval", "0.3"], log) as child:
        time.sleep(2.5)
        for rotation, word in enumerate(("firstevent", "secondevent", "thirdevent", "fourthevent")):
            if rotation:
                _rotate(root)
            code, _body = _post(
                f"http://127.0.0.1:{port}/ingest", {"text": f"zebra {word}", "content": f"zebra {word}", "source": "test", "type": "note"}
            )
            assert code == 202, (rotation, _body)
            for _ in range(40):
                if any(word in _plain(root, f) for f in Path(root).rglob("*.md")):
                    break
                time.sleep(0.15)
            else:
                pytest.fail(f"the event after rotation {rotation} was not stored: {log.read_text(encoding='utf-8')[-600:]}")
            assert child.poll() is None, log.read_text(encoding="utf-8")[-600:]  # type: ignore[attr-defined]


def _plain(root: str, path: Path) -> str:
    data = path.read_bytes()
    if encryption.has_magic(data[:6]):
        try:
            data = EncryptionManager(root, PASSPHRASE).decrypt(data)
        except Exception:  # a file of another key: not the event
            return ""
    return data.decode("utf-8", "replace")

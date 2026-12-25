# Copyright 2026 STARGA, Inc.
"""A backup and an export are files that only their owner reads, and a backup holds no password of the config."""

from __future__ import annotations

import json
import os
import stat
import tarfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem.backup_private import config_for_archive
from mind_mem.backup_restore import backup_workspace, export_jsonl

WORD = "word" + "1234"  # stands for a password
CONFIG = {
    "recall": {"provider": "sqlite"},
    "block_store": {
        "backend": "markdown",
        "dsn": f"postgresql://me:{WORD}@db.example/mind",
        "replicas": [f"host=two password={WORD} dbname=mind"],
    },
    "hook": {"url": f"https://me:{WORD}@hook.example/in", "api_key": WORD, "api_key_env": "MY_KEY"},
}
posix = pytest.mark.skipif(os.name == "nt", reason="file modes of POSIX")


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "ws"
    (path / "decisions").mkdir(parents=True)
    (path / "decisions" / "DECISIONS.md").write_text("[D-20260101-001]\nStatement: One\nStatus: active\n", encoding="utf-8")
    old = os.umask(0o022)
    yield path
    os.umask(old)


def _config_in(archive: str) -> bytes:
    with tarfile.open(archive, "r:gz") as tar:
        handle = tar.extractfile("mind-mem.json")
        assert handle is not None
        return handle.read()


@posix
@pytest.mark.parametrize("there", [False, True])
def test_the_files_are_owner_only(ws: Path, tmp_path: Path, there: bool) -> None:
    outputs = [tmp_path / "b.tar.gz", tmp_path / "e.jsonl"]
    for output in outputs if there else []:
        output.write_text("an earlier run", encoding="utf-8")
        output.chmod(0o644)
    backup_workspace(str(ws), str(outputs[0]))
    assert export_jsonl(str(ws), str(outputs[1])) == 1
    assert [stat.S_IMODE(output.stat().st_mode) for output in outputs] == [0o600, 0o600]


@posix
def test_the_archive_is_owner_only_while_it_is_written(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    real = tarfile.TarFile.add

    def add(self, *args, **kwargs):  # noqa: ANN001, ANN202
        seen.extend(stat.S_IMODE(p.stat().st_mode) for p in tmp_path.glob(".backup-*"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "add", add)
    backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    assert seen and set(seen) == {0o600}


def test_the_archive_holds_no_password_and_the_live_config_stays(ws: Path, tmp_path: Path) -> None:
    live = json.dumps(CONFIG)
    (ws / "mind-mem.json").write_text(live, encoding="utf-8")
    said: list[str] = []
    kept = _config_in(backup_workspace(str(ws), str(tmp_path / "b.tar.gz"), say=said.append))
    assert WORD.encode() not in kept
    config = json.loads(kept)
    assert config["block_store"]["dsn"] == "postgresql://me:***@db.example/mind"
    assert config["block_store"]["replicas"] == ["host=two password=*** dbname=mind"]
    assert config["hook"] == {"url": "https://me:***@hook.example/in", "api_key": "***", "api_key_env": "MY_KEY"}
    assert config["recall"] == CONFIG["recall"]
    assert (ws / "mind-mem.json").read_text(encoding="utf-8") == live
    assert len(said) == 1 and "block_store.dsn" in said[0] and WORD not in said[0]


def test_a_config_without_a_password_is_kept_byte_for_byte(ws: Path, tmp_path: Path) -> None:
    raw = b'{ "recall" : {"base_url": "http://127.0.0.1:11434"} }\n\n'
    (ws / "mind-mem.json").write_bytes(raw)
    said: list[str] = []
    assert _config_in(backup_workspace(str(ws), str(tmp_path / "b.tar.gz"), say=said.append)) == raw
    assert said == []


def test_a_config_that_is_no_json_is_masked_as_text(tmp_path: Path) -> None:
    path = tmp_path / "mind-mem.json"
    path.write_text(f'// mine\n{{"dsn": "postgresql://me:{WORD}@db/x"}}', encoding="utf-8")
    body, names = config_for_archive(str(path))
    assert WORD.encode() not in body and names == ["mind-mem.json"]

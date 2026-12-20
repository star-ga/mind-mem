# Copyright 2026 STARGA, Inc.
"""``mm sync import`` refuses every malformed chunk with one error line (``v4.agent_ergonomics``).

Chunks come from a shared folder that anyone with write access to the team's
repository can fill, so each one is untrusted input. A chunk that is named for
its own digest but is not valid UTF-8 JSON, not a record of the expected shape,
or larger than the chunk bound is refused before anything is staged, and ``mm``
exits with its refusal code instead of a traceback.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, run_mm

from mind_mem.ergonomics import team_sync
from mind_mem.ergonomics.cli import EXIT_REFUSED

GOOD = {"kind": "block", "id": "D-20261202-001", "generation": 0, "fields": {"Statement": "Ship on Fridays."}}
MALFORMED = {
    "not_json": b"not json at all",
    "not_utf8": b'{"kind": "block", "id": "\xff"}',
    "not_an_object": b"[1, 2, 3]",
    "deep_nesting": b"[" * 100_000 + b"]" * 100_000,
    "unknown_kind": json.dumps({"kind": "other", "id": "D-1", "generation": 0}).encode(),
    "generation_not_int": json.dumps({"kind": "block", "id": "D-1", "generation": "x", "fields": {}}).encode(),
    "generation_bool": json.dumps({"kind": "block", "id": "D-1", "generation": True, "fields": {}}).encode(),
    "generation_negative": json.dumps({"kind": "block", "id": "D-1", "generation": -1, "fields": {}}).encode(),
    "id_missing": json.dumps({"kind": "block", "generation": 0, "fields": {}}).encode(),
    "id_not_str": json.dumps({"kind": "block", "id": 7, "generation": 0, "fields": {}}).encode(),
    "fields_not_object": json.dumps({"kind": "block", "id": "D-1", "generation": 0, "fields": "x"}).encode(),
    "lifecycle_unknown_event": json.dumps({"kind": "lifecycle", "id": "D-1", "generation": 0, "event": "x"}).encode(),
    "id_empty": json.dumps({"kind": "block", "id": "", "generation": 0, "fields": {"Statement": "a b c"}}).encode(),
    "tags_not_text": json.dumps(
        {"kind": "block", "id": "D-20261299-001", "generation": 0, "fields": {"Statement": "a b c d e", "Tags": [1, 2]}}
    ).encode(),
    "statement_not_text": json.dumps(
        {"kind": "block", "id": "D-20261299-002", "generation": 0, "fields": {"Statement": {"a": 1}}}
    ).encode(),
    "over_the_bound": json.dumps({**GOOD, "fields": {"Statement": "x" * team_sync.MAX_CHUNK_BYTES}}).encode(),
}


def _plant(sync_dir: Path, data: bytes) -> None:
    chunks = sync_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    (chunks / f"{hashlib.sha256(data).hexdigest()}.json").write_bytes(data)


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_a_malformed_chunk_is_refused_with_one_line_and_nothing_staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace = make_workspace(tmp_path)
    sync_dir = tmp_path / "shared"
    _plant(sync_dir, json.dumps(GOOD, sort_keys=True).encode())
    _plant(sync_dir, MALFORMED[case])
    signals = Path(workspace, "intelligence", "SIGNALS.md")
    before = signals.read_bytes() if signals.exists() else b""
    code, out, err = run_mm(workspace, "sync", "import", "--dir", str(sync_dir))
    assert code == EXIT_REFUSED, (out, err)
    assert err.startswith("error: chunk ") and err.count("\n") == 1, err
    assert "Traceback" not in err
    assert (signals.read_bytes() if signals.exists() else b"") == before


def test_a_well_formed_chunk_still_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace = make_workspace(tmp_path)
    sync_dir = tmp_path / "shared"
    _plant(sync_dir, json.dumps(GOOD, sort_keys=True).encode())
    code, out, err = run_mm(workspace, "sync", "import", "--dir", str(sync_dir))
    assert code == 0, err
    assert json.loads(out)["staged"] == 1


def _padded_record(size: int) -> bytes:
    """A valid block record of exactly *size* bytes."""
    shell = json.dumps({**GOOD, "fields": {"Statement": ""}}, sort_keys=True).encode()
    return json.dumps({**GOOD, "fields": {"Statement": "x" * (size - len(shell))}}, sort_keys=True).encode()


def test_a_chunk_over_the_bound_is_refused_even_when_its_name_is_the_digest_of_the_bytes_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace = make_workspace(tmp_path)
    head = _padded_record(team_sync.MAX_CHUNK_BYTES + 1)
    assert len(head) == team_sync.MAX_CHUNK_BYTES + 1 and json.loads(head)
    chunks = tmp_path / "shared" / "chunks"
    chunks.mkdir(parents=True)
    (chunks / f"{hashlib.sha256(head).hexdigest()}.json").write_bytes(head + b"tail")
    code, out, err = run_mm(workspace, "sync", "import", "--dir", str(tmp_path / "shared"))
    assert code == EXIT_REFUSED and f"is larger than {team_sync.MAX_CHUNK_BYTES} bytes" in err, (out, err)


def test_a_folder_named_like_a_chunk_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace = make_workspace(tmp_path)
    (tmp_path / "shared" / "chunks" / f"{hashlib.sha256(b'').hexdigest()}.json").mkdir(parents=True)
    code, out, err = run_mm(workspace, "sync", "import", "--dir", str(tmp_path / "shared"))
    assert code == EXIT_REFUSED and "is not a regular file" in err and "Traceback" not in err, (out, err)

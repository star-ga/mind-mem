# Copyright 2026 STARGA, Inc.
"""Tests for HashChainV2 — SHA3-512 per-block hash chain with SQLite backend."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sqlite3
from dataclasses import asdict
from pathlib import Path

import pytest

from mind_mem.hash_chain_v2 import (
    GENESIS_HASH,
    HashChainV2,
    HashEntry,
    MigrationError,
    convert_from_v1,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha3(data: str) -> str:
    return hashlib.sha3_512(data.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "chain_v2.db")


@pytest.fixture
def chain(db_path: str) -> HashChainV2:
    return HashChainV2(db_path)


@pytest.fixture
def populated_chain(chain: HashChainV2) -> HashChainV2:
    """Chain with 5 entries across 3 blocks."""
    chain.append("block-a", "create", "first content")
    chain.append("block-b", "create", "second content")
    chain.append("block-a", "update", "updated content")
    chain.append("block-c", "create", "third content")
    chain.append("block-b", "delete", "")
    return chain


# ---------------------------------------------------------------------------
# 1. HashEntry dataclass
# ---------------------------------------------------------------------------


class TestHashEntry:
    def test_is_frozen(self, chain: HashChainV2) -> None:
        """HashEntry must be immutable — frozen dataclass."""
        entry = chain.append("blk", "create", "data")
        with pytest.raises((AttributeError, TypeError)):
            entry.action = "tamper"  # type: ignore[misc]

    def test_fields_present(self, chain: HashChainV2) -> None:
        """All seven required fields must be present."""
        entry = chain.append("blk", "create", "data")
        for field in ("entry_id", "timestamp", "block_id", "action", "content_hash", "previous_hash", "entry_hash"):
            assert hasattr(entry, field), f"Missing field: {field}"

    def test_content_hash_is_sha3_512(self, chain: HashChainV2) -> None:
        """content_hash must be a 128-hex-char SHA3-512 digest."""
        entry = chain.append("blk", "create", "hello")
        expected = _sha3("hello")
        assert entry.content_hash == expected
        assert len(entry.content_hash) == 128

    def test_entry_hash_length(self, chain: HashChainV2) -> None:
        """entry_hash must be 128 hex chars (SHA3-512)."""
        entry = chain.append("blk", "create", "x")
        assert len(entry.entry_hash) == 128

    def test_serialization_round_trip(self, chain: HashChainV2) -> None:
        """asdict round-trip must preserve all fields."""
        entry = chain.append("blk", "create", "payload")
        d = asdict(entry)
        reconstructed = HashEntry(**d)
        assert reconstructed == entry


# ---------------------------------------------------------------------------
# 2. append
# ---------------------------------------------------------------------------


class TestAppend:
    def test_first_entry_previous_hash_is_genesis(self, chain: HashChainV2) -> None:
        entry = chain.append("b1", "create", "data")
        assert entry.previous_hash == GENESIS_HASH

    def test_second_entry_previous_hash_links_to_first(self, chain: HashChainV2) -> None:
        first = chain.append("b1", "create", "data")
        second = chain.append("b1", "update", "new data")
        assert second.previous_hash == first.entry_hash

    def test_append_increments_length(self, chain: HashChainV2) -> None:
        assert chain.length == 0
        chain.append("b1", "create", "x")
        assert chain.length == 1
        chain.append("b1", "update", "y")
        assert chain.length == 2

    def test_entry_id_is_unique(self, chain: HashChainV2) -> None:
        ids = {chain.append(f"b{i}", "create", str(i)).entry_id for i in range(10)}
        assert len(ids) == 10

    def test_returns_hash_entry(self, chain: HashChainV2) -> None:
        result = chain.append("blk", "create", "data")
        assert isinstance(result, HashEntry)

    def test_empty_content_is_accepted(self, chain: HashChainV2) -> None:
        entry = chain.append("blk", "delete", "")
        assert entry.content_hash == _sha3("")


# ---------------------------------------------------------------------------
# 3. verify_entry
# ---------------------------------------------------------------------------


class TestVerifyEntry:
    def test_valid_entry_passes(self, chain: HashChainV2) -> None:
        entry = chain.append("b1", "create", "hello")
        assert chain.verify_entry(entry) is True

    def test_tampered_content_hash_fails(self, chain: HashChainV2) -> None:
        entry = chain.append("b1", "create", "hello")
        bad = HashEntry(
            entry_id=entry.entry_id,
            timestamp=entry.timestamp,
            block_id=entry.block_id,
            action=entry.action,
            content_hash="a" * 128,  # tampered
            previous_hash=entry.previous_hash,
            entry_hash=entry.entry_hash,
        )
        assert chain.verify_entry(bad) is False

    def test_tampered_entry_hash_fails(self, chain: HashChainV2) -> None:
        entry = chain.append("b1", "create", "hello")
        bad = HashEntry(
            entry_id=entry.entry_id,
            timestamp=entry.timestamp,
            block_id=entry.block_id,
            action=entry.action,
            content_hash=entry.content_hash,
            previous_hash=entry.previous_hash,
            entry_hash="b" * 128,  # tampered
        )
        assert chain.verify_entry(bad) is False


# ---------------------------------------------------------------------------
# 4. verify_chain
# ---------------------------------------------------------------------------


class TestVerifyChain:
    def test_empty_chain_is_valid(self, chain: HashChainV2) -> None:
        valid, broken_at = chain.verify_chain()
        assert valid is True
        assert broken_at == -1

    def test_intact_chain_is_valid(self, populated_chain: HashChainV2) -> None:
        valid, broken_at = populated_chain.verify_chain()
        assert valid is True
        assert broken_at == -1

    def test_returns_tuple_bool_int(self, chain: HashChainV2) -> None:
        result = chain.verify_chain()
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], int)

    def test_tampered_db_detected(self, db_path: str, chain: HashChainV2) -> None:
        """Direct SQLite write that breaks the chain must be detected."""
        chain.append("b1", "create", "original")
        chain.append("b1", "update", "second")

        # Corrupt the first entry's content_hash in the database directly
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE hash_chain SET content_hash = ? WHERE rowid = 1",
            ("c" * 128,),
        )
        conn.commit()
        conn.close()

        # Reload chain from the same db
        reloaded = HashChainV2(db_path)
        valid, broken_at = reloaded.verify_chain()
        assert valid is False
        assert broken_at == 0  # first entry (0-indexed)


# ---------------------------------------------------------------------------
# 5. get_block_chain
# ---------------------------------------------------------------------------


class TestGetBlockChain:
    def test_returns_only_matching_block(self, populated_chain: HashChainV2) -> None:
        entries = populated_chain.get_block_chain("block-a")
        assert all(e.block_id == "block-a" for e in entries)

    def test_block_a_has_two_entries(self, populated_chain: HashChainV2) -> None:
        entries = populated_chain.get_block_chain("block-a")
        assert len(entries) == 2

    def test_unknown_block_returns_empty(self, chain: HashChainV2) -> None:
        assert chain.get_block_chain("nonexistent") == []

    def test_entries_ordered_by_insertion(self, chain: HashChainV2) -> None:
        chain.append("blk", "create", "first")
        chain.append("blk", "update", "second")
        chain.append("blk", "update", "third")
        entries = chain.get_block_chain("blk")
        actions = [e.action for e in entries]
        assert actions == ["create", "update", "update"]


# ---------------------------------------------------------------------------
# 6. get_latest
# ---------------------------------------------------------------------------


class TestGetLatest:
    def test_returns_last_n(self, populated_chain: HashChainV2) -> None:
        latest = populated_chain.get_latest(3)
        assert len(latest) == 3

    def test_default_is_ten(self, chain: HashChainV2) -> None:
        for i in range(15):
            chain.append("b", "create", str(i))
        assert len(chain.get_latest()) == 10

    def test_empty_chain_returns_empty(self, chain: HashChainV2) -> None:
        assert chain.get_latest() == []

    def test_n_larger_than_chain_returns_all(self, chain: HashChainV2) -> None:
        chain.append("b", "create", "x")
        chain.append("b", "create", "y")
        result = chain.get_latest(100)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# 7. export_jsonl / import_jsonl
# ---------------------------------------------------------------------------


class TestExportImport:
    @pytest.mark.parametrize("value", [None, [], 42, "text"])
    def test_import_names_a_nonobject_row(self, tmp_path, chain, value):
        path = tmp_path / "bad.jsonl"
        path.write_text("\n" + json.dumps(value) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="object at line 2"):
            chain.import_jsonl(str(path))
        assert chain.length == 0

    def test_export_produces_valid_jsonl(self, populated_chain: HashChainV2, tmp_path: Path) -> None:
        out = str(tmp_path / "export.jsonl")
        populated_chain.export_jsonl(out)
        lines = Path(out).read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 5
        for line in lines:
            obj = json.loads(line)
            assert "entry_id" in obj
            assert "entry_hash" in obj

    def test_import_restores_all_entries(self, populated_chain: HashChainV2, tmp_path: Path) -> None:
        out = str(tmp_path / "export.jsonl")
        populated_chain.export_jsonl(out)

        new_db = str(tmp_path / "restored.db")
        new_chain = HashChainV2(new_db)
        new_chain.import_jsonl(out)

        assert new_chain.length == populated_chain.length

    def test_imported_chain_verifies(self, populated_chain: HashChainV2, tmp_path: Path) -> None:
        out = str(tmp_path / "export.jsonl")
        populated_chain.export_jsonl(out)

        new_db = str(tmp_path / "restored.db")
        new_chain = HashChainV2(new_db)
        new_chain.import_jsonl(out)

        valid, broken_at = new_chain.verify_chain()
        assert valid is True

    def test_import_rejects_tampered_jsonl(self, populated_chain: HashChainV2, tmp_path: Path) -> None:
        out = str(tmp_path / "export.jsonl")
        populated_chain.export_jsonl(out)

        # Corrupt one line
        lines = Path(out).read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[0])
        obj["content_hash"] = "d" * 128
        lines[0] = json.dumps(obj)
        Path(out).write_text("\n".join(lines), encoding="utf-8")

        new_db = str(tmp_path / "bad.db")
        new_chain = HashChainV2(new_db)
        with pytest.raises(ValueError, match="tampered|invalid|corrupt"):
            new_chain.import_jsonl(out)


# ---------------------------------------------------------------------------
# 8. Migration from v1 (SHA256)
# ---------------------------------------------------------------------------


class TestMigrateFromV1:
    def _make_v1_jsonl(self, path: str) -> None:
        """Write a minimal v1-style JSONL chain file (SHA256 hashes)."""
        genesis = "0" * 64
        entries = [
            {
                "seq": 1,
                "timestamp": "2026-01-01T00:00:00+00:00",
                "operation": "create_block",
                "target": "block-one",
                "agent": "test",
                "reason": "init",
                "payload_hash": hashlib.sha256(b"some data").hexdigest(),
                "prev_hash": genesis,
                "entry_hash": "a" * 64,
            },
            {
                "seq": 2,
                "timestamp": "2026-01-01T00:01:00+00:00",
                "operation": "update_field",
                "target": "block-one",
                "agent": "test",
                "reason": "edit",
                "payload_hash": hashlib.sha256(b"other data").hexdigest(),
                "prev_hash": "a" * 64,
                "entry_hash": "b" * 64,
            },
        ]
        with open(path, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    def test_convert_produces_v2_chain(self, tmp_path: Path) -> None:
        v1_path = str(tmp_path / "v1_chain.jsonl")
        self._make_v1_jsonl(v1_path)
        new_db = str(tmp_path / "migrated.db")

        new_chain = convert_from_v1(v1_path, new_db)
        assert new_chain.length == 2

    @pytest.mark.parametrize("name", ["migrated.db", "migrated"])
    def test_migration_publishes_the_destination_head(self, tmp_path, name):
        from mind_mem.hash_chain_v2 import head_path, verify_head

        source = str(tmp_path / "history.jsonl")
        self._make_v1_jsonl(source)
        destination = str(tmp_path / name)
        Path(head_path(destination)).write_text("old\n", encoding="utf-8")
        convert_from_v1(source, destination)
        verdict = verify_head(destination)
        assert verdict.ok and verdict.sealed and verdict.length == 2
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".head")) == ["migrated.head"]

    def test_failed_migration_keeps_the_old_pair_and_clears_staging(self, tmp_path, monkeypatch):
        source = str(tmp_path / "history.jsonl")
        self._make_v1_jsonl(source)
        destination = tmp_path / "history.db"
        head = tmp_path / "history.head"
        destination.write_bytes(b"previous database")
        head.write_bytes(b"previous head")
        original = HashChainV2.append

        def fail_after_append(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raise OSError("interrupted migration")

        monkeypatch.setattr(HashChainV2, "append", fail_after_append)
        with pytest.raises(OSError, match="interrupted migration"):
            convert_from_v1(source, str(destination))
        assert destination.read_bytes() == b"previous database"
        assert head.read_bytes() == b"previous head"
        assert set(tmp_path.iterdir()) == {Path(source), destination, head}

    @pytest.mark.parametrize("at", [1, 2, 3])
    def test_a_stop_between_the_renames_of_a_migration_is_no_false_alarm(self, tmp_path, monkeypatch, at):
        from mind_mem import hash_chain_v2

        source, destination = str(tmp_path / "history.jsonl"), str(tmp_path / "history.db")
        self._make_v1_jsonl(source)
        convert_from_v1(source, destination)
        real, calls = os.replace, []

        def replace(src, dst):
            if os.path.dirname(str(src)) == str(tmp_path) or os.path.dirname(str(dst)) == str(tmp_path):
                calls.append(dst)
                if len(calls) >= at:
                    raise KeyboardInterrupt
            real(src, dst)

        with monkeypatch.context() as patch:
            patch.setattr(hash_chain_v2.os, "replace", replace)
            with pytest.raises(KeyboardInterrupt):
                convert_from_v1(source, destination)
        verdict = hash_chain_v2.verify_head(destination)
        assert verdict.ok and verdict.length == 2, verdict.reason
        assert convert_from_v1(source, destination).length == 2 and hash_chain_v2.verify_head(destination).sealed

    def test_convert_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises((FileNotFoundError, MigrationError)):
            convert_from_v1(str(tmp_path / "nope.jsonl"), str(tmp_path / "out.db"))

    def test_converted_chain_has_sha3_hashes(self, tmp_path: Path) -> None:
        v1_path = str(tmp_path / "v1_chain.jsonl")
        self._make_v1_jsonl(v1_path)
        new_db = str(tmp_path / "migrated.db")

        new_chain = convert_from_v1(v1_path, new_db)
        for entry in new_chain.get_latest(100):
            # SHA3-512 produces 128 hex chars; SHA256 produces 64
            assert len(entry.entry_hash) == 128


class TestTheChainClosesTheConnectionsItOpens:
    """The chain must not hold a database open after a call returns.

    ``with sqlite3.connect(...) as conn`` commits or rolls back and
    leaves the handle OPEN, and a ``sqlite3.Connection`` is kept alive by
    its own prepared-statement cache — a reference cycle — so on CPython
    3.11+ refcounting never reclaims it and only the cyclic collector
    does. Measured here: 3.10 -> 0 leaked descriptors, 3.11/3.12/3.14 ->
    1 per call, all cleared by ``gc.collect()``. A directory holding a
    chain therefore could not be deleted on Windows, where an open
    handle makes ``os.unlink`` fail; that is exactly the CI signature
    the review sandbox hit on the 3.12/3.13/3.14 Windows rows while
    3.10 stayed green.

    The collector is disabled across each call on purpose: with it
    enabled these assertions pass either way, and a test that passes
    against the defect is worth nothing.
    """

    @staticmethod
    def _sidecars(db_path: str) -> list[str]:
        return [suffix for suffix in ("-wal", "-shm") if os.path.exists(db_path + suffix)]

    @staticmethod
    def _open_fds(db_path: str) -> list[str] | None:
        """Descriptors held on the database, or None where that is unknowable.

        Returns None -- NOT [] -- when /proc/self/fd is absent. An empty list
        means "checked, nothing open"; None means "could not check". Collapsing
        the two made ``assert _open_fds(...) == []`` pass for free on macOS and
        Windows, which is an assertion about an absence that holds trivially.
        The caller must branch on None rather than assert through it.
        """
        fd_dir = "/proc/self/fd"
        if not os.path.isdir(fd_dir):  # pragma: no cover - non-Linux
            return None
        held = []
        for name in os.listdir(fd_dir):
            try:
                target = os.readlink(os.path.join(fd_dir, name))
            except OSError:
                continue
            if target.startswith(db_path):
                held.append(os.path.basename(target))
        return sorted(held)

    @classmethod
    def _assert_no_open_fds(cls, db_path: str) -> None:
        """Assert no descriptor is held, where that is checkable.

        Both callers go through here so the None contract of :meth:`_open_fds`
        lives in exactly one place. Patching each call site separately is how
        `assert None == []` reached CI: the helper's return type changed and one
        of its two callers did not.

        Off Linux this is a no-op by design. The platform-independent proof is
        the sidecar check and, in the removability test, the rmtree itself.
        """
        held = cls._open_fds(db_path)
        if held is None:  # pragma: no cover - non-Linux
            return
        assert held == [], "chain left an open descriptor on its database"

    def _assert_released(self, db_path: str) -> None:
        # The sidecars are the platform-neutral proof: SQLite checkpoints
        # and deletes -wal/-shm when the LAST connection closes, so their
        # presence after a call means a connection is still open.
        assert self._sidecars(db_path) == [], "chain left WAL sidecars behind: a connection is still open"
        self._assert_no_open_fds(db_path)

    def test_append_closes_its_connection(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "chain.db")
        gc.disable()
        try:
            chain = HashChainV2(db_path)
            chain.append("B-1", "WRITE", "payload")
            self._assert_released(db_path)
        finally:
            gc.enable()

    def test_reads_close_their_connections(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "chain.db")
        chain = HashChainV2(db_path)
        chain.append("B-1", "WRITE", "payload")
        entry = chain.append("B-2", "WRITE", "payload")
        gc.disable()
        try:
            assert chain.length == 2
            assert chain.verify_chain() == (True, -1)
            assert chain.get_by_entry_id(entry.entry_id) is not None
            assert len(chain.get_block_chain("B-1")) == 1
            assert len(chain.get_latest(10)) == 2
            self._assert_released(db_path)
        finally:
            gc.enable()

    def test_a_directory_holding_a_live_chain_is_removable(self, tmp_path: Path) -> None:
        """The property the review sandbox actually needs.

        On Linux this passes either way — unlink of an open file is legal
        — so the assertion that carries the weight is the descriptor
        count taken while the chain object is still alive. On Windows the
        removal itself is what would fail.
        """
        holder = tmp_path / "workspace" / "memory"
        holder.mkdir(parents=True)
        db_path = str(holder / "hash_chain_v2.db")
        gc.disable()
        try:
            chain = HashChainV2(db_path)
            chain.append("B-1", "WRITE", "payload")
            self._assert_no_open_fds(db_path)
            shutil.rmtree(str(tmp_path / "workspace"))
            assert not os.path.exists(db_path)
            assert chain is not None  # still referenced; nothing was collected
        finally:
            gc.enable()


class TestMigrationRejectsMalformedV1:
    """``convert_from_v1`` documents ``MigrationError`` on a malformed file.

    Two ways it used not to hold: a line that parses to a non-object
    escaped as a raw AttributeError, and an entry with no ``payload_hash``
    migrated silently to ``content=""`` — a chain that then verifies as
    fully intact while having dropped the commitment it exists to carry.
    """

    def _write(self, path: Path, lines: list[object]) -> str:
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        return str(path)

    def _entry(self, **overrides: object) -> dict:
        entry = {
            "seq": 1,
            "timestamp": "2026-01-01T00:00:00+00:00",
            "operation": "create_block",
            "target": "block-one",
            "payload_hash": hashlib.sha256(b"some data").hexdigest(),
        }
        entry.update(overrides)
        return entry

    def test_non_object_line_raises_migration_error(self, tmp_path: Path) -> None:
        v1 = self._write(tmp_path / "v1.jsonl", [self._entry(), []])
        with pytest.raises(MigrationError, match="expected a JSON object"):
            convert_from_v1(v1, str(tmp_path / "migrated.db"))

    def test_entry_without_payload_hash_raises_migration_error(self, tmp_path: Path) -> None:
        entry = self._entry()
        del entry["payload_hash"]
        v1 = self._write(tmp_path / "v1.jsonl", [entry])
        with pytest.raises(MigrationError, match="payload_hash"):
            convert_from_v1(v1, str(tmp_path / "migrated.db"))

    def test_entry_with_empty_payload_hash_raises_migration_error(self, tmp_path: Path) -> None:
        v1 = self._write(tmp_path / "v1.jsonl", [self._entry(payload_hash="")])
        with pytest.raises(MigrationError, match="payload_hash"):
            convert_from_v1(v1, str(tmp_path / "migrated.db"))

    def test_rejected_migration_leaves_no_partial_chain(self, tmp_path: Path) -> None:
        """The destination must not exist after a refused migration.

        The old code opened the destination chain first and appended until
        it hit the bad entry, leaving a truncated ledger on disk.
        """
        v1 = self._write(tmp_path / "v1.jsonl", [self._entry(), self._entry(seq=2, payload_hash="")])
        dest = tmp_path / "migrated.db"
        with pytest.raises(MigrationError):
            convert_from_v1(v1, str(dest))
        assert not dest.exists()

    def test_valid_v1_file_still_migrates(self, tmp_path: Path) -> None:
        v1 = self._write(tmp_path / "v1.jsonl", [self._entry(), self._entry(seq=2, target="block-two")])
        chain = convert_from_v1(v1, str(tmp_path / "migrated.db"))
        assert chain.length == 2
        ok, bad = chain.verify_chain()
        assert ok is True and bad == -1
        assert all(e.content_hash == _sha3(hashlib.sha256(b"some data").hexdigest()) for e in chain.get_latest(10))

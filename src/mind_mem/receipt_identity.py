# Copyright 2026 STARGA, Inc.
"""Portable occurrence identity for the local served ledger (receipt contract §4.1).

A ledger identity record, ``.mind-mem-ledger/identity.json``, names one ledger
lineage: a random ``ledger_id`` that an operator mints once, by :func:`provision`
or by :func:`fork`. An occurrence is ``(issuer_id, ledger_id, seq)`` bound to that
row's ``row_hash``; :func:`occurrence_digest` is its portable handle.

Continuity is checked, never assumed. The record keeps, per epoch, the file
binding (device, inode) of ``served.jsonl`` and the row hash just before the
epoch starts. A restart keeps the binding, so the lineage stays continuous. A
copy or a move changes the binding, and the identity is refused until the
operator says what happened: an exclusive :func:`record_move` (same lineage, new
epoch), a read-only :func:`mark_replica` (may export, may not mint past its copy
point) or a :func:`fork` (new ``ledger_id``, predecessor named). A shortened or
rewritten history is refused as ``sequence_reset``. Rows before
``provisioned_at_seq`` are earlier history: provisioning later does not prove
them, so they get no occurrence claim.

There is no issuer key here: ``issuer.id`` is null and the trust is
``unauthenticated-local``. A verifier reports exactly that, never a trusted
issuer. The record is read only by receipt export and adds no ranking input.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from pathlib import Path
from typing import Any, NoReturn

from .served_ledger import GENESIS_ROW_HASH, _append_lock, _length_prefixed, ledger_path, read_served_runs, row_hash

__all__ = [
    "IDENTITY_RELPATH",
    "IDENTITY_SCHEMA",
    "ISSUER_TRUST",
    "OCCURRENCE_TAG",
    "IdentityError",
    "check_continuity",
    "fork",
    "identity_status",
    "load_identity",
    "mark_replica",
    "occurrence_digest",
    "provision",
    "record_move",
    "validate_identity",
]

IDENTITY_SCHEMA = "mind-mem/ledger-identity/1"
IDENTITY_RELPATH = ".mind-mem-ledger/identity.json"
OCCURRENCE_TAG = "MM_OCCURRENCE_v1"
ISSUER_TRUST = "unauthenticated-local"
_MAX_IDENTITY_BYTES = 64 * 1024
_MAX_EPOCHS = 256
_MAX_TENANT = 128
_KEYS = frozenset({"schema", "ledger_id", "role", "tenant", "issuer", "provisioned_at_seq", "predecessor", "epochs", "replica_of_seq"})
_EPOCH_KEYS = frozenset({"kind", "from_seq", "anchor_row_hash", "binding"})
_PRED_KEYS = frozenset({"ledger_id", "at_seq", "anchor_row_hash", "reason"})
_FIRST_KINDS = ("provisioned", "forked")
_LATER_KINDS = ("moved", "replica")
FORK_REASONS = ("fork", "recovery")


class IdentityError(ValueError):
    """The identity record is absent where required, malformed, or the step is refused."""


def occurrence_digest(issuer_id: str | None, ledger_id: str, seq: int, row_hash_hex: str) -> str:
    """``sha256("MM_OCCURRENCE_v1" NUL len:issuer len:ledger_id len:seq len:row_hash)``; a null issuer is ``""``."""
    preimage = OCCURRENCE_TAG.encode("ascii") + b"\0" + _length_prefixed(issuer_id or "", ledger_id, seq, row_hash_hex)
    return hashlib.sha256(preimage).hexdigest()


def _hex(value: Any, width: int) -> bool:
    return isinstance(value, str) and len(value) == width and all(c in "0123456789abcdef" for c in value)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _binding_ok(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"device", "inode"} and all(_count(v) for v in value.values())


def _fail(reason: str) -> NoReturn:
    raise IdentityError(f"identity record is invalid: {reason}")


def validate_identity(value: Any) -> dict[str, Any]:
    """Return *value* if it is a well-formed identity record; raise :class:`IdentityError` otherwise."""
    if not isinstance(value, dict) or set(value) != _KEYS:
        _fail("unexpected or missing keys")
    if value["schema"] != IDENTITY_SCHEMA:
        _fail("unsupported schema")
    if not _hex(value["ledger_id"], 32):
        _fail("ledger_id must be 32 lowercase hex characters")
    if value["role"] not in ("writer", "replica"):
        _fail("role must be writer or replica")
    tenant = value["tenant"]
    if tenant is not None and (not isinstance(tenant, str) or not tenant or len(tenant) > _MAX_TENANT):
        _fail("tenant must be null or a short non-empty string")
    if value["issuer"] != {"id": None, "trust": ISSUER_TRUST}:
        _fail(f"issuer must be unauthenticated ({ISSUER_TRUST}); no issuer key exists")
    if not _count(value["provisioned_at_seq"]):
        _fail("provisioned_at_seq must be a non-negative integer")
    pred = value["predecessor"]
    if pred is not None and not (
        isinstance(pred, dict)
        and set(pred) == _PRED_KEYS
        and _hex(pred["ledger_id"], 32)
        and _count(pred["at_seq"])
        and _hex(pred["anchor_row_hash"], 64)
        and pred["reason"] in FORK_REASONS
    ):
        _fail("predecessor is malformed")
    epochs = value["epochs"]
    if not isinstance(epochs, list) or not 1 <= len(epochs) <= _MAX_EPOCHS:
        _fail("epochs must hold 1 to 256 entries")
    last_seq = -1
    for index, epoch in enumerate(epochs):
        kinds = _FIRST_KINDS if index == 0 else _LATER_KINDS
        if not (
            isinstance(epoch, dict)
            and set(epoch) == _EPOCH_KEYS
            and epoch["kind"] in kinds
            and _count(epoch["from_seq"])
            and epoch["from_seq"] >= last_seq
            and _hex(epoch["anchor_row_hash"], 64)
            and _binding_ok(epoch["binding"])
        ):
            _fail(f"epoch {index} is malformed")
        last_seq = epoch["from_seq"]
    if epochs[0]["from_seq"] != value["provisioned_at_seq"]:
        _fail("the first epoch must start at provisioned_at_seq")
    if (epochs[0]["kind"] == "forked") != (pred is not None):
        _fail("a forked lineage, and only a forked lineage, names a predecessor")
    replica_of = value["replica_of_seq"]
    if value["role"] == "writer":
        if replica_of is not None or any(e["kind"] == "replica" for e in epochs):
            _fail("a writer has no replica point")
    elif not (_count(replica_of) and epochs[-1]["kind"] == "replica" and epochs[-1]["from_seq"] == replica_of):
        _fail("a replica's last epoch must be its replica point")
    return value


def _unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in items:
        if key in out:
            raise IdentityError(f"identity record has a duplicate key: {key}")
        out[key] = item
    return out


def _path(workspace: str | Path) -> Path:
    return Path(workspace) / IDENTITY_RELPATH


def load_identity(workspace: str | Path) -> dict[str, Any] | None:
    """The validated record, or ``None`` when none was provisioned. A symlink or an odd file is refused."""
    path = _path(workspace)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise IdentityError("identity record must be a regular file, not a symlink")
    if info.st_size > _MAX_IDENTITY_BYTES:
        raise IdentityError("identity record exceeds its size limit")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IdentityError(f"identity record is not JSON: {exc}") from exc
    return validate_identity(value)


def _canonical(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _write(workspace: str | Path, record: dict[str, Any], *, create: bool) -> None:
    """Create-only for a first record; otherwise a fresh temp file published with ``os.replace``."""
    validate_identity(record)
    final = _path(workspace)
    target = final if create else final.with_name(f".{final.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_canonical(record))
            handle.flush()
            os.fsync(handle.fileno())
        if not create:
            os.replace(target, final)
    except BaseException:
        if not create and target.exists():
            target.unlink()
        raise


def _ledger_state(workspace: str | Path) -> tuple[dict[str, int] | None, tuple[str, ...]]:
    try:
        info = os.lstat(ledger_path(workspace))
    except FileNotFoundError:
        return None, ()
    if not stat.S_ISREG(info.st_mode):
        raise IdentityError("the served ledger must be a regular file to bind an identity")
    binding = {"device": int(info.st_dev), "inode": int(info.st_ino)}
    return binding, tuple(row_hash(row) for row in read_served_runs(workspace))


def _anchor(hashes: tuple[str, ...], seq: int) -> str:
    return GENESIS_ROW_HASH if seq == 0 else hashes[seq - 1]


def _epoch(kind: str, hashes: tuple[str, ...], binding: dict[str, int]) -> dict[str, Any]:
    return {"kind": kind, "from_seq": len(hashes), "anchor_row_hash": _anchor(hashes, len(hashes)), "binding": binding}


def check_continuity(identity: dict[str, Any], binding: dict[str, int] | None, hashes: tuple[str, ...]) -> dict[str, Any]:
    """Judge the captured ledger (*binding*, row *hashes*) against *identity*.

    ``continuous`` or ``replica`` carry ``claim_from``/``claim_to``: the seq range
    (end exclusive) that occurrences may be claimed for. ``refused`` carries the
    reason: ``sequence_reset`` (recorded history gone or rewritten),
    ``binding_changed`` (another file: record a move, a replica or a fork) or
    ``replica_minted`` (rows past a replica's copy point).
    """
    for epoch in identity["epochs"]:
        start = epoch["from_seq"]
        if start > len(hashes) or _anchor(hashes, start) != epoch["anchor_row_hash"]:
            return {"verdict": "refused", "reason": "sequence_reset"}
    if binding != identity["epochs"][-1]["binding"]:
        return {"verdict": "refused", "reason": "binding_changed"}
    claim_from = identity["provisioned_at_seq"]
    if identity["role"] == "replica":
        if len(hashes) != identity["replica_of_seq"]:
            return {"verdict": "refused", "reason": "replica_minted"}
        return {"verdict": "replica", "reason": "", "claim_from": claim_from, "claim_to": identity["replica_of_seq"]}
    return {"verdict": "continuous", "reason": "", "claim_from": claim_from, "claim_to": len(hashes)}


def identity_status(workspace: str | Path) -> dict[str, Any]:
    """The record and its continuity verdict, read under the ledger's append lock."""
    with _append_lock(workspace):
        identity = load_identity(workspace)
        if identity is None:
            return {"identity": None, "continuity": {"verdict": "no_identity", "reason": "no_identity"}}
        binding, hashes = _ledger_state(workspace)
        return {"identity": identity, "continuity": check_continuity(identity, binding, hashes)}


def _bound_state(workspace: str | Path) -> tuple[dict[str, int], tuple[str, ...]]:
    binding, hashes = _ledger_state(workspace)
    if binding is None:
        raise IdentityError("no served ledger file to bind; record one served run first")
    return binding, hashes


def _validate_tenant(tenant: str | None) -> None:
    if tenant is not None and (not isinstance(tenant, str) or not tenant or len(tenant) > _MAX_TENANT):
        raise IdentityError("tenant must be a short non-empty string")


def _new_record(binding: dict[str, int], hashes: tuple[str, ...], *, tenant: str | None, predecessor: Any) -> dict[str, Any]:
    return {
        "schema": IDENTITY_SCHEMA,
        "ledger_id": secrets.token_hex(16),
        "role": "writer",
        "tenant": tenant,
        "issuer": {"id": None, "trust": ISSUER_TRUST},
        "provisioned_at_seq": len(hashes),
        "predecessor": predecessor,
        "epochs": [_epoch("forked" if predecessor else "provisioned", hashes, binding)],
        "replica_of_seq": None,
    }


def provision(workspace: str | Path, *, tenant: str | None = None) -> dict[str, Any]:
    """Mint the first ``ledger_id`` for this ledger file. Refused when a record exists (use :func:`fork`)."""
    _validate_tenant(tenant)
    with _append_lock(workspace):
        if os.path.lexists(_path(workspace)):
            raise IdentityError("identity already provisioned; a new lineage is a fork")
        binding, hashes = _bound_state(workspace)
        record = _new_record(binding, hashes, tenant=tenant, predecessor=None)
        _write(workspace, record, create=True)
        return record


def _required(workspace: str | Path) -> dict[str, Any]:
    identity = load_identity(workspace)
    if identity is None:
        raise IdentityError("no identity record; provision one first")
    return identity


def record_move(workspace: str | Path) -> dict[str, Any]:
    """The operator asserts an exclusive move of a writer: same ``ledger_id``, a new epoch bound to this file.

    Refused unless the history is intact and the file binding really changed. The
    assertion is the operator's: a writable copy left behind must not keep writing.
    """
    with _append_lock(workspace):
        identity = _required(workspace)
        binding, hashes = _bound_state(workspace)
        verdict = check_continuity(identity, binding, hashes)
        if identity["role"] != "writer":
            raise IdentityError("move refused: a replica cannot become the writer; fork it instead")
        if verdict["reason"] != "binding_changed":
            raise IdentityError(f"move refused: {verdict['reason'] or 'the ledger file has not changed'}")
        record = {**identity, "epochs": [*identity["epochs"], _epoch("moved", hashes, binding)]}
        _write(workspace, record, create=False)
        return record


def mark_replica(workspace: str | Path) -> dict[str, Any]:
    """Mark this copy as a read-only replica at its current row count: it exports, it does not mint."""
    with _append_lock(workspace):
        identity = _required(workspace)
        binding, hashes = _bound_state(workspace)
        verdict = check_continuity(identity, binding, hashes)
        if verdict["reason"] != "binding_changed":
            raise IdentityError(f"replica refused: {verdict['reason'] or 'this is the bound ledger itself'}")
        record = {
            **identity,
            "role": "replica",
            "replica_of_seq": len(hashes),
            "epochs": [*identity["epochs"], _epoch("replica", hashes, binding)],
        }
        _write(workspace, record, create=False)
        return record


def fork(workspace: str | Path, *, reason: str = "fork", tenant: str | None = None) -> dict[str, Any]:
    """Mint a new ``ledger_id`` at the current row count, naming the old id as predecessor.

    The new lineage claims no row before the fork point; those rows stay the
    predecessor's history. Allowed whatever the old verdict, since recovery is the case.
    """
    if reason not in FORK_REASONS:
        raise IdentityError(f"fork reason must be one of {FORK_REASONS}")
    _validate_tenant(tenant)
    with _append_lock(workspace):
        identity = _required(workspace)
        binding, hashes = _bound_state(workspace)
        predecessor = {
            "ledger_id": identity["ledger_id"],
            "at_seq": len(hashes),
            "anchor_row_hash": _anchor(hashes, len(hashes)),
            "reason": reason,
        }
        record = _new_record(binding, hashes, tenant=tenant or identity["tenant"], predecessor=predecessor)
        _write(workspace, record, create=False)
        return record

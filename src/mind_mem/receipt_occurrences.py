# Copyright 2026 STARGA, Inc.
"""Occurrence receipts over the local served ledger (RE.2; contract §4.1 to §4.3, RE-A2, RE-A3, RE-A6).

An occurrence package names, for one ledger identity (:mod:`mind_mem.receipt_identity`),
each occurrence ``(issuer_id, ledger_id, seq)`` recorded since provisioning, by
its digest. Two disclosure profiles exist and nothing else is accepted:

* ``local-audit-v1``: audience ``local`` only. It embeds the full local receipt
  (:func:`mind_mem.retrieval_receipts.export_receipt`) and each row hash, so a
  verifier rebuilds every digest from the captured rows and the chain.
* ``occurrence-digest-v1``: audience ``local`` or ``external``. It carries only
  each ``seq`` and digest, never a row, an id or a query hash. Its verification
  is a reduced claim: the chain and the row binding are unavailable in this
  profile, and the report says so instead of reporting consistency.

Export refuses, and never quietly reduces: an unknown profile or purpose, full
rows for an external audience, a tenant that does not match the identity's,
an identity whose continuity is refused (a copied, rewritten or replica-minted
ledger) or a ledger with no occurrence since provisioning. :func:`compare_occurrences`
tells an idempotent redelivery from a conflict (one key, two row hashes) and from
an unrelated lineage. Nothing here is read for ranking.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from .receipt_identity import ISSUER_TRUST, check_continuity, load_identity, occurrence_digest
from .retrieval_receipts import (
    DEFAULT_MAX_LEDGER_BYTES,
    DEFAULT_MAX_ROWS,
    ReceiptError,
    ReceiptUnavailable,
    _decode_rows,
    _json_loads_unique,
    _read_package_path,
    export_receipt,
    verify_receipt,
)
from .served_ledger import decode_row, row_hash

__all__ = [
    "AUDIENCES",
    "DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES",
    "OCCURRENCES_SCHEMA",
    "PROFILES",
    "PURPOSES",
    "DisclosureRefused",
    "compare_occurrences",
    "export_occurrences",
    "verify_occurrences",
]

OCCURRENCES_SCHEMA = "mind-mem/retrieval-receipt-occurrences/1"
LOCAL_AUDIT = "local-audit-v1"
DIGEST_ONLY = "occurrence-digest-v1"
PROFILES = (LOCAL_AUDIT, DIGEST_ONLY)
AUDIENCES = {LOCAL_AUDIT: ("local",), DIGEST_ONLY: ("local", "external")}
PURPOSES = ("audit", "debugging")
DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES = 32 * 1024 * 1024
_TOP_KEYS = {
    LOCAL_AUDIT: frozenset({"schema", "profile", "disclosure", "identity", "occurrences", "receipt", "package_sha256"}),
    DIGEST_ONLY: frozenset({"schema", "profile", "disclosure", "identity", "occurrences", "package_sha256"}),
}
_ENTRY_KEYS = {LOCAL_AUDIT: frozenset({"seq", "row_hash", "occurrence"}), DIGEST_ONLY: frozenset({"seq", "occurrence"})}
_IDENTITY_KEYS = frozenset({"ledger_id", "issuer", "role", "predecessor", "provisioned_at_seq", "continuity"})
_DISCLOSURE_KEYS = frozenset({"profile", "audience", "purpose", "tenant"})


class DisclosureRefused(ReceiptError):
    """The requested disclosure is not allowed for this identity or profile."""


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _digest_of(package: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in package.items() if k != "package_sha256"})).hexdigest()


def _hex(value: Any, width: int) -> bool:
    return isinstance(value, str) and len(value) == width and all(c in "0123456789abcdef" for c in value)


def _check_disclosure(profile: str, audience: str, purpose: str) -> None:
    if profile not in PROFILES:
        raise DisclosureRefused(f"unknown disclosure profile: {profile!r}")
    if audience not in AUDIENCES[profile]:
        raise DisclosureRefused(f"profile {profile} is not disclosed to audience {audience!r}")
    if purpose not in PURPOSES:
        raise DisclosureRefused(f"unknown purpose: {purpose!r}")


def _captured(receipt: dict[str, Any]) -> tuple[dict[str, int], tuple[str, ...]]:
    raw = base64.b64decode(receipt["ledger_b64"].encode("ascii"), validate=True)
    hashes = tuple(row_hash(decode_row(row)) for row in _decode_rows(raw, max_rows=DEFAULT_MAX_ROWS))
    ident = receipt["manifest"]["ledger_identity"]
    return {"device": int(ident["device"]), "inode": int(ident["inode"])}, hashes


def export_occurrences(
    workspace: str | Path,
    *,
    profile: str = LOCAL_AUDIT,
    audience: str = "local",
    purpose: str = "audit",
    tenant: str | None = None,
    max_bytes: int = DEFAULT_MAX_LEDGER_BYTES,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> bytes:
    """Capture an occurrence package for *workspace*; refuse rather than reduce (see the module text)."""
    _check_disclosure(profile, audience, purpose)
    identity = load_identity(workspace)
    if identity is None:
        raise ReceiptUnavailable("no ledger identity; run `mm receipt identity provision` first")
    if tenant != identity["tenant"]:
        raise DisclosureRefused("the requested tenant does not match the identity's tenant")
    receipt_bytes = export_receipt(workspace, max_bytes=max_bytes, max_rows=max_rows)
    # The capture takes the append lock itself and that lock is not reentrant, so the identity is read
    # again after it: records only ever grow (a new epoch or a new id), so equal reads mean unchanged.
    if load_identity(workspace) != identity:
        raise ReceiptUnavailable("the ledger identity changed during the capture; export again")
    receipt = _json_loads_unique(receipt_bytes)
    binding, hashes = _captured(receipt)
    verdict = check_continuity(identity, binding, hashes)
    if verdict["verdict"] not in ("continuous", "replica"):
        raise ReceiptUnavailable(f"identity continuity is refused: {verdict['reason']}")
    lid = identity["ledger_id"]
    occurrences: list[dict[str, Any]] = []
    for seq in range(verdict["claim_from"], verdict["claim_to"]):
        entry: dict[str, Any] = {"seq": seq, "occurrence": occurrence_digest(None, lid, seq, hashes[seq])}
        if profile == LOCAL_AUDIT:
            entry["row_hash"] = hashes[seq]
        occurrences.append(entry)
    if not occurrences:
        raise ReceiptUnavailable("no occurrence has been recorded since the identity was provisioned")
    package: dict[str, Any] = {
        "schema": OCCURRENCES_SCHEMA,
        "profile": profile,
        "disclosure": {"profile": profile, "audience": audience, "purpose": purpose, "tenant": tenant},
        "identity": {
            "ledger_id": lid,
            "issuer": identity["issuer"],
            "role": identity["role"],
            "predecessor": identity["predecessor"],
            "provisioned_at_seq": identity["provisioned_at_seq"],
            "continuity": verdict["verdict"],
        },
        "occurrences": occurrences,
    }
    if profile == LOCAL_AUDIT:
        package["receipt"] = receipt
    package["package_sha256"] = _digest_of(package)
    output = _canonical(package)
    if len(output) > DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES:
        raise ReceiptUnavailable("occurrence package exceeds its size limit")
    return output


def _load(source: bytes | str | Path, limit: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    try:
        raw = _read_package_path(source, limit=limit) if isinstance(source, Path) else source
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if len(raw) > limit:
            return None, _report("unavailable", "occurrence package exceeds its size limit")
        value = _json_loads_unique(bytes(raw))
    except ReceiptUnavailable as exc:
        return None, _report("unavailable", str(exc))
    except (ReceiptError, ValueError, TypeError) as exc:
        return None, _report("malformed", str(exc))
    if not isinstance(value, dict):
        return None, _report("malformed", "occurrence package must be a JSON object")
    return value, {}


def _report(status: str, reason: str = "", checks: dict[str, bool] | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"status": status, "scope": "local", "checks": dict(checks or {}), **extra}
    if reason:
        out["reason"] = reason
    return out


def _seq(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _identity_fields_hold(ident: dict[str, Any]) -> bool:
    """The published schema's enums and types for the identity block (issuer is checked on its own)."""
    pred = ident["predecessor"]
    pred_ok = pred is None or (
        isinstance(pred, dict)
        and set(pred) == {"ledger_id", "at_seq", "anchor_row_hash", "reason"}
        and _hex(pred["ledger_id"], 32)
        and _seq(pred["at_seq"])
        and _hex(pred["anchor_row_hash"], 64)
        and pred["reason"] in ("fork", "recovery")
    )
    return (
        _hex(ident["ledger_id"], 32)
        and ident["role"] in ("writer", "replica")
        and ident["continuity"] in ("continuous", "replica")
        and pred_ok
    )


def _tenant_holds(tenant: Any) -> bool:
    return tenant is None or (isinstance(tenant, str) and 1 <= len(tenant) <= 128)


def _shape(value: dict[str, Any], tenant: Any) -> tuple[str, str] | None:
    """``(status, reason)`` for the first structural or disclosure fault, ``None`` when the shape holds."""
    if value.get("schema") != OCCURRENCES_SCHEMA:
        return "unsupported", "unsupported occurrence package schema"
    profile = value.get("profile")
    if profile not in PROFILES:
        return "unsupported", "unsupported disclosure profile"
    if set(value) != _TOP_KEYS[profile]:
        return "malformed", "fields not allowed in this disclosure profile, or fields missing"
    disclosure = value["disclosure"]
    if (
        not isinstance(disclosure, dict)
        or set(disclosure) != _DISCLOSURE_KEYS
        or disclosure["profile"] != profile
        or not _tenant_holds(disclosure["tenant"])
    ):
        return "malformed", "disclosure block is malformed"
    try:
        _check_disclosure(profile, disclosure["audience"], disclosure["purpose"])
    except DisclosureRefused as exc:
        return "malformed", str(exc)
    if tenant is not None and disclosure["tenant"] != tenant:
        return "malformed", "the package is scoped to another tenant"
    ident = value["identity"]
    if not isinstance(ident, dict) or set(ident) != _IDENTITY_KEYS or not _identity_fields_hold(ident):
        return "malformed", "identity block is malformed"
    if ident["issuer"] != {"id": None, "trust": ISSUER_TRUST}:
        return "untrusted_issuer", "an issuer is claimed but the local profile has no issuer key to verify it"
    start = ident["provisioned_at_seq"]
    entries = value["occurrences"]
    if not isinstance(start, int) or isinstance(start, bool) or start < 0 or not isinstance(entries, list) or not entries:
        return "malformed", "occurrence list is malformed"
    for offset, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS[profile]:
            return "malformed", f"occurrence {offset} has fields not allowed in this profile"
        if not _seq(entry["seq"]) or entry["seq"] != start + offset or not _hex(entry["occurrence"], 64):
            return "malformed", f"occurrence {offset} is out of sequence or malformed"
    return None


def verify_occurrences(
    source: bytes | str | Path,
    *,
    expected_package_sha256: str | None = None,
    tenant: str | None = None,
    max_package_bytes: int = DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES,
) -> dict[str, Any]:
    """Verify an occurrence package offline. ``locally_consistent`` only for a full local-audit package."""
    value, failed = _load(source, max_package_bytes)
    if value is None:
        return failed
    fault = _shape(value, tenant)
    if fault is not None:
        return _report(fault[0], fault[1], {"shape": False})
    checks = {"shape": True, "package_digest": _digest_of(value) == value["package_sha256"]}
    if expected_package_sha256 is not None:
        checks["expected_package_sha256"] = value["package_sha256"] == expected_package_sha256
    if not all(checks.values()):
        return _report("integrity_failed", "package digest does not match its contents", checks)
    # The identity epochs are not in the package, so continuity and provisioned_at_seq are the exporter's claim.
    claims = {"issuer_trust": ISSUER_TRUST, "external_anchor": "unknown", "continuity": "exporter_asserted"}
    if value["profile"] == DIGEST_ONLY:
        reduced = {**claims, "chain": "unavailable_in_profile", "occurrence_binding": "unavailable_in_profile"}
        reason = "the digest-only profile carries no rows; compare it against a local-audit package to bind it"
        return _report("unavailable", reason, checks, claims=reduced, reduced_claim=True)
    inner = verify_receipt(value["receipt"])
    checks["receipt"] = inner["status"] == "locally_consistent"
    if not checks["receipt"]:
        return _report("integrity_failed", f"embedded receipt: {inner.get('reason', inner['status'])}", checks)
    _binding, hashes = _captured(value["receipt"])
    lid = value["identity"]["ledger_id"]
    entries = value["occurrences"]
    checks["coverage"] = entries[-1]["seq"] == len(hashes) - 1
    checks["occurrence_binding"] = checks["coverage"] and all(
        e["row_hash"] == hashes[e["seq"]] and e["occurrence"] == occurrence_digest(None, lid, e["seq"], e["row_hash"]) for e in entries
    )
    if not checks["occurrence_binding"]:
        return _report("integrity_failed", "an occurrence does not bind to the captured row it names", checks)
    full = {**claims, "chain": "verified", "occurrence_binding": "verified"}
    return _report("locally_consistent", "", checks, claims=full, occurrences=len(entries), ledger_id=lid)


def compare_occurrences(first: bytes | str | Path, second: bytes | str | Path) -> dict[str, Any]:
    """``idempotent``, ``consistent`` (overlap agrees), ``conflict`` (RE-A2) or ``distinct`` lineages; ``invalid`` otherwise."""
    maps: list[tuple[str, dict[int, str]]] = []
    for name, source in (("first", first), ("second", second)):
        value, failed = _load(source, DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES)
        fault = None if value is None else _shape(value, None)
        if value is None or fault is not None or _digest_of(value) != value["package_sha256"]:
            reason = failed.get("reason") if value is None else (fault[1] if fault else "package digest does not match")
            return {"verdict": "invalid", "package": name, "reason": reason}
        maps.append((value["identity"]["ledger_id"], {e["seq"]: e["occurrence"] for e in value["occurrences"]}))
    (lid_a, occ_a), (lid_b, occ_b) = maps
    if lid_a != lid_b:
        return {"verdict": "distinct", "reason": "different ledger ids: separate lineages, no shared occurrence"}
    conflicts = sorted(seq for seq in occ_a.keys() & occ_b.keys() if occ_a[seq] != occ_b[seq])
    if conflicts:
        return {"verdict": "conflict", "conflicting_seqs": conflicts[:100], "conflict_count": len(conflicts)}
    if occ_a == occ_b:
        return {"verdict": "idempotent", "occurrences": len(occ_a)}
    return {
        "verdict": "consistent",
        "shared": len(occ_a.keys() & occ_b.keys()),
        "first_only": len(occ_a.keys() - occ_b.keys()),
        "second_only": len(occ_b.keys() - occ_a.keys()),
    }

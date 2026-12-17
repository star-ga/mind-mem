"""Load-gate registry for ``mm audit-model`` checkpoints.

Companion to :mod:`mind_mem.model_audit`, :mod:`mind_mem.model_signing`,
and :mod:`mind_mem.model_provenance`. A "load gate" is the policy
boundary every local model must clear before mind-mem's extractor /
embedding backends will consume it.

Threat model: the operator points mind-mem at a local checkpoint
directory (HF layout). Without a gate, the extractor backend
(``backends.transformers``) calls ``AutoModel.from_pretrained`` on a
path that may have been swapped under the operator since the last
audit. The gate refuses to load a path that:

  1. has never been audited, OR
  2. has drifted from its last-known manifest (file edits since the
     audit), OR
  3. last audited and the audit failed.

An explicit ``trust_without_audit=True`` flag is provided so an
operator can force-load a checkpoint they know is safe (e.g. for
recovery / development) — this still records the override in the
gate ledger so the WARNING is auditable.

The override is deliberately *one-shot*: an entry written by the
override path never carries ``audit_passed: true``, and an entry
carrying ``trust_without_audit: true`` never satisfies the
``trusted_fresh`` fast path. Otherwise one unblock would record
"this manifest passed an audit" for bytes no audit ever saw, and
every later default check would sail through on it — closing
threat 2 above forever. Re-running the audit is the only way back
to a trusted entry.

Registry format (``~/.mind-mem/model_gate.json``)::

    {
      "/abs/path/to/checkpoint": {
        "audited_at": "2026-05-02T18:00:00Z",
        "manifest_sha256": "<64-hex>",
        "audit_passed": true,
        "audit_report_summary": {"checks_failed": [], "file_count": 12},
        "trust_without_audit": false
      },
      ...
    }

Atomic writes (write-temp + rename) so a crash mid-update never
leaves a half-written ledger. The registry path is overridable via
``MIND_MEM_GATE_REGISTRY`` for tests.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mind_mem.model_gate_store import (
    DEFAULT_REGISTRY_FILENAME,
    _atomic_write_json,
    _load_registry,
    _now_iso,
    _registry_path,
    _save_registry,
)

# Reasons returned in ``GateDecision.reason``. Strings (not enums) so
# they round-trip through JSON cleanly.
REASON_TRUSTED_FRESH = "trusted_fresh"
REASON_AUDITED_NOW = "audited_now"
REASON_DRIFT_RE_AUDITED = "drift_re_audited"
REASON_AUDIT_FAILED = "audit_failed"
REASON_AUDIT_FAILED_OVERRIDE = "audit_failed_override"
REASON_DRIFT_OVERRIDE = "drift_override"
REASON_NEVER_AUDITED_OVERRIDE = "never_audited_override"
REASON_PATH_NOT_FOUND = "path_not_found"
REASON_SHAPE_FINGERPRINT_MISMATCH = "shape_fingerprint_mismatch"


@dataclass
class GateDecision:
    """Outcome of a ``gate_check`` call.

    ``passed`` is True when the load is allowed; the ``reason`` field
    distinguishes between "audited and clean" (best case),
    "audited-now-and-clean", "drift forced re-audit", and the explicit
    override paths (``trust_without_audit=True``).
    """

    passed: bool
    reason: str
    path: str
    manifest_sha256: str
    audit_passed: bool | None = None
    audit_summary: dict[str, Any] = field(default_factory=dict)
    #: Human-readable elaboration on ``reason``. Additive and optional -- the
    #: reason CODE stays the branchable value; this only sharpens the message
    #: (e.g. "path_not_found" for a path that exists but is a file).
    detail: str = ""


def _compute_manifest_sha256(root: Path) -> str:
    """SHA-256 of the deterministic manifest_text — uniquely identifies a
    checkpoint's file set so any drift shows up as a different digest.
    Uses :func:`mind_mem.model_signing.compute_manifest_text` so the
    digest is consistent with the signing path.
    """
    from mind_mem.model_signing import compute_manifest_text

    text, _ = compute_manifest_text(root)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _summarise_audit(report: Any) -> dict[str, Any]:
    """Compact audit report summary stored in the registry.

    We don't keep the full report (it can include large evidence
    lists). The summary is enough to render an explanation in
    ``mm gate list`` without re-running the audit.
    """
    failed = [c.name for c in report.checks if not c.passed and c.checked]
    return {
        "checks_failed": failed,
        "file_count": report.file_count,
        "total_bytes": report.total_bytes,
    }


def gate_check(
    path: str | Path,
    *,
    trust_without_audit: bool = False,
    allow_extra_publishers: tuple[str, ...] | None = None,
    base_id: str | None = None,
) -> GateDecision:
    """Decide whether mind-mem should consume a checkpoint at ``path``.

    Behaviour:
      * If the path doesn't exist → ``passed=False``,
        ``reason=path_not_found``.
      * If the path is in the registry, the entry was written by an
        audit (not by an override), the recorded ``manifest_sha256``
        matches the current one, and ``audit_passed`` is True →
        ``passed=True``, ``reason=trusted_fresh``.
      * If the path is in the registry but the recorded sha256
        differs → re-run the audit, persist the new entry, return
        ``reason=drift_re_audited``.
      * If the path isn't in the registry → run the audit, persist
        the result, return ``reason=audited_now``.
      * If the audit fails and ``trust_without_audit=False`` →
        ``passed=False``, ``reason=audit_failed``.
      * If the audit fails and ``trust_without_audit=True`` →
        ``passed=True``, ``reason=audit_failed_override`` and the
        registry records ``trust_without_audit=True`` (auditable).
      * If the checkpoint drifted and ``trust_without_audit=True`` is
        passed → ``passed=True``, ``reason=drift_override``; the new
        manifest is recorded with ``audit_passed=None``, because no
        audit has ever seen these bytes.
      * If the path is never-audited and ``trust_without_audit=True``
        is passed → registry records the override, returns
        ``reason=never_audited_override``.

    Invariant: no ``trust_without_audit=True`` call ever writes
    ``audit_passed=True``, and no entry carrying
    ``trust_without_audit=True`` is ever served from the
    ``trusted_fresh`` fast path. An override buys exactly one load;
    the next default check re-audits.
    """
    from mind_mem.model_audit import audit_model

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        # A checkpoint is a DIRECTORY. Reporting "path_not_found" for a path
        # that plainly exists sent a reader hunting for a missing file; say
        # which of the two it actually is. The reason CODE is unchanged so
        # nothing branching on it breaks -- only the detail is sharper.
        return GateDecision(
            passed=False,
            reason=REASON_PATH_NOT_FOUND,
            path=str(root),
            manifest_sha256="",
            detail=("exists but is not a directory" if root.exists() else "no such path"),
        )

    current_sha = _compute_manifest_sha256(root)
    reg = _load_registry()
    entry = reg.get(str(root))

    # ``trust_without_audit`` is in this condition on purpose: an entry
    # written by the override path has no audit behind it, so serving
    # it here would turn a one-shot operator unblock into a permanent
    # pass. The write path below never records ``audit_passed=True``
    # beside an override any more, but a ledger written by an older
    # build (or hand-edited) can still hold that pair — this refuses
    # it and re-audits.
    entry_is_audit_clean = bool(
        entry and not entry.get("trust_without_audit") and entry.get("manifest_sha256") == current_sha and entry.get("audit_passed")
    ) and (base_id is None or (entry or {}).get("base_id") == base_id)

    from mind_mem.model_shapes import backfill_shape_fingerprint, base_shape_gate, entry_shape_fields

    # A fine-tune keeps the shapes of its registered base. Fail closed; an
    # override passes but records the finding in the entry.
    refusal, shape_finding, fingerprint = base_shape_gate(root, reg, current_sha, trust_without_audit)
    if refusal:
        return refusal

    if entry_is_audit_clean and entry is not None:  # second clause narrows for the type checker
        # Fast path — checkpoint is unchanged since the last clean
        # audit. No need to re-hash the world. An entry written before P7519
        # gains its shape fingerprint here, once; the decision is unchanged.
        if (gained := backfill_shape_fingerprint(entry, fingerprint)) is not None:
            reg[str(root)] = gained
            _save_registry(reg)
        return GateDecision(
            passed=True,
            reason=REASON_TRUSTED_FRESH,
            path=str(root),
            manifest_sha256=current_sha,
            audit_passed=True,
            audit_summary=entry.get("audit_report_summary", {}),
        )

    # Either no entry OR the manifest drifted OR the prior audit
    # failed — re-audit and update the registry.
    drift = entry is not None and entry.get("manifest_sha256") != current_sha

    if not trust_without_audit:
        report = audit_model(root, allow_extra_publishers=allow_extra_publishers)
        summary = _summarise_audit(report)
        passed = report.passed
        new_entry: dict[str, Any] = {
            "audited_at": _now_iso(),
            "manifest_sha256": current_sha,
            "audit_passed": passed,
            "audit_report_summary": summary,
            "trust_without_audit": False,
            **entry_shape_fields(fingerprint, base_id=base_id if passed else None),
        }
        reg[str(root)] = new_entry
        _save_registry(reg)
        if passed:
            reason = REASON_DRIFT_RE_AUDITED if drift else REASON_AUDITED_NOW
        else:
            reason = REASON_AUDIT_FAILED
        return GateDecision(
            passed=passed,
            reason=reason,
            path=str(root),
            manifest_sha256=current_sha,
            audit_passed=passed,
            audit_summary=summary,
        )

    # Override path — the operator forced load without an audit; the verdict
    # (never ``audit_passed=True``) comes from ``override_verdict``.
    from mind_mem.model_gate_override import override_verdict

    reason, audit_passed, summary = override_verdict(entry, drift)

    reg[str(root)] = {
        "audited_at": _now_iso(),
        "manifest_sha256": current_sha,
        "audit_passed": audit_passed,
        "audit_report_summary": summary,
        "trust_without_audit": True,
        **entry_shape_fields(fingerprint, finding=shape_finding),
    }
    _save_registry(reg)
    return GateDecision(
        passed=True,
        reason=reason,
        path=str(root),
        manifest_sha256=current_sha,
        audit_passed=audit_passed,
        audit_summary=summary,
    )


def gate_list() -> list[dict[str, Any]]:
    """Return the registry as a JSON-serialisable list (path included)."""
    reg = _load_registry()
    return [{"path": k, **v} for k, v in sorted(reg.items())]


def gate_remove(path: str | Path) -> bool:
    """Remove ``path`` from the registry. Return True iff something was removed."""
    root = str(Path(path).expanduser().resolve())
    reg = _load_registry()
    if root not in reg:
        return False
    del reg[root]
    _save_registry(reg)
    return True


# The weight-promotion ledger lives in ``model_promotion`` and
# ``model_promotion_ledger``; every name stays importable from here.
from mind_mem.model_promotion import (  # noqa: E402
    EVENT_PROMOTE_REFUSED,
    EVENT_PROMOTED,
    EVENT_REVERT_REFUSED,
    EVENT_REVERTED,
    MIN_IMPROVEMENT_DEFAULT,
    REASON_INSUFFICIENT_IMPROVEMENT,
    REASON_LOAD_GATE_REFUSED,
    REASON_NO_CANDIDATE,
    REASON_NO_ROLLBACK,
    REASON_PROMOTED,
    REASON_REVERTED,
    PromotionDecision,
    evaluate_promotion,
    promote_weights,
    revert_weights,
)
from mind_mem.model_promotion_ledger import (  # noqa: E402
    DEFAULT_PROMOTION_FILENAME,
    PROMOTION_EVENT_CAP,
    WeightRef,
    _append_event,
    _empty_ledger,
    _promotion_ledger_path,
    _save_promotion_ledger,
    _slot,
    active_weights,
    candidate_weights,
    load_promotion_ledger,
    promotion_events,
    promotion_stats,
    register_candidate,
    rollback_weights,
    set_active_weights,
)

__all__ = [
    "DEFAULT_PROMOTION_FILENAME",
    "DEFAULT_REGISTRY_FILENAME",
    "EVENT_PROMOTED",
    "EVENT_PROMOTE_REFUSED",
    "EVENT_REVERTED",
    "EVENT_REVERT_REFUSED",
    "GateDecision",
    "MIN_IMPROVEMENT_DEFAULT",
    "PROMOTION_EVENT_CAP",
    "PromotionDecision",
    "REASON_AUDITED_NOW",
    "REASON_AUDIT_FAILED",
    "REASON_AUDIT_FAILED_OVERRIDE",
    "REASON_DRIFT_OVERRIDE",
    "REASON_DRIFT_RE_AUDITED",
    "REASON_INSUFFICIENT_IMPROVEMENT",
    "REASON_LOAD_GATE_REFUSED",
    "REASON_NEVER_AUDITED_OVERRIDE",
    "REASON_NO_CANDIDATE",
    "REASON_NO_ROLLBACK",
    "REASON_PATH_NOT_FOUND",
    "REASON_PROMOTED",
    "REASON_REVERTED",
    "REASON_SHAPE_FINGERPRINT_MISMATCH",
    "REASON_TRUSTED_FRESH",
    "WeightRef",
    "_append_event",
    "_atomic_write_json",
    "_compute_manifest_sha256",
    "_empty_ledger",
    "_load_registry",
    "_now_iso",
    "_promotion_ledger_path",
    "_registry_path",
    "_save_promotion_ledger",
    "_save_registry",
    "_slot",
    "_summarise_audit",
    "active_weights",
    "candidate_weights",
    "evaluate_promotion",
    "gate_check",
    "gate_list",
    "gate_remove",
    "load_promotion_ledger",
    "promote_weights",
    "promotion_events",
    "promotion_stats",
    "register_candidate",
    "revert_weights",
    "rollback_weights",
    "set_active_weights",
]

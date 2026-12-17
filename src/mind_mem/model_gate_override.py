"""Verdict of the operator-override path of ``model_gate.gate_check``."""

from __future__ import annotations

from typing import Any


def override_verdict(entry: dict[str, Any] | None, drift: bool) -> tuple[str, bool | None, dict[str, Any]]:
    """(reason, audit_passed, summary) recorded when the operator forces a load without an audit.

    Nothing here may record ``audit_passed=True``: these exact bytes have not been
    audited, and a True beside this manifest is what the fast path trusts. Only a
    recorded *failure* that belongs to these bytes is carried forward -- that is real
    evidence, and keeping it makes repeated overrides idempotent.
    """
    from mind_mem.model_gate import REASON_AUDIT_FAILED_OVERRIDE, REASON_DRIFT_OVERRIDE, REASON_NEVER_AUDITED_OVERRIDE

    if drift:
        # The stored verdict describes different bytes; it says
        # nothing about the checkpoint being loaded now.
        return REASON_DRIFT_OVERRIDE, None, {}
    if entry is not None and entry.get("audit_passed") is False:
        prior_summary = entry.get("audit_report_summary")
        return REASON_AUDIT_FAILED_OVERRIDE, False, prior_summary if isinstance(prior_summary, dict) else {}
    # No entry, an entry with no verdict, or an entry claiming a
    # pass that no audit of these bytes can back (a ledger written
    # by an older build) -- all three mean "never audited".
    return REASON_NEVER_AUDITED_OVERRIDE, None, {}

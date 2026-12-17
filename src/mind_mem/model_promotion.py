"""Weight-promotion rule of the model load gate: evaluate, promote, revert.

The ledger these functions write is :mod:`mind_mem.model_promotion_ledger`.
:mod:`mind_mem.model_gate` re-exports every name of both modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mind_mem.model_gate_store import _now_iso
from mind_mem.model_promotion_ledger import (
    WeightRef,
    _append_event,
    _save_promotion_ledger,
    _slot,
    load_promotion_ledger,
)

#: The MRR a candidate must beat the incumbent by before it may be promoted.
#: Preserved from ``online_trainer.WeightRegistry.promote``'s default.
MIN_IMPROVEMENT_DEFAULT = 0.01

# Reasons returned in ``PromotionDecision.reason``.
REASON_PROMOTED = "promoted"
REASON_NO_CANDIDATE = "no_candidate"
REASON_INSUFFICIENT_IMPROVEMENT = "insufficient_improvement"
REASON_LOAD_GATE_REFUSED = "load_gate_refused"
REASON_REVERTED = "reverted"
REASON_NO_ROLLBACK = "no_rollback"

# Event kinds appended to the persisted log. A REFUSAL is logged as loudly as
# a success: "the candidate was refused" is the interesting half of the
# record, and the in-memory version logged only reverts.
EVENT_PROMOTED = "promote"
EVENT_PROMOTE_REFUSED = "promote_refused"
EVENT_REVERTED = "revert"
EVENT_REVERT_REFUSED = "revert_refused"


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of a :func:`promote_weights` / :func:`revert_weights` call."""

    ok: bool
    reason: str
    model_id: str
    min_improvement: float = MIN_IMPROVEMENT_DEFAULT
    candidate_mrr: float | None = None
    baseline_mrr: float | None = None
    improvement: float | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "model_id": self.model_id,
            "min_improvement": self.min_improvement,
            "candidate_mrr": self.candidate_mrr,
            "baseline_mrr": self.baseline_mrr,
            "improvement": self.improvement,
            "detail": self.detail,
        }


def evaluate_promotion(
    *,
    candidate_mrr: float,
    baseline_mrr: float | None,
    min_improvement: float = MIN_IMPROVEMENT_DEFAULT,
) -> tuple[bool, str]:
    """The promotion rule, and the only copy of it.

    Pure — no clock, no IO, no ledger. A candidate must beat the incumbent
    baseline by at least *min_improvement*; a regression and a
    too-small-to-be-signal improvement are refused identically, because a
    swap that cannot be told apart from noise is not an improvement.

    ``baseline_mrr is None`` means there is no incumbent (first promotion
    for this model), which nothing can regress against.
    """
    if baseline_mrr is None:
        return True, REASON_PROMOTED
    if candidate_mrr < baseline_mrr + min_improvement:
        return False, REASON_INSUFFICIENT_IMPROVEMENT
    return True, REASON_PROMOTED


def promote_weights(
    model_id: str,
    *,
    candidate_mrr: float,
    min_improvement: float = MIN_IMPROVEMENT_DEFAULT,
    verify_load_gate: bool = True,
    now: str | None = None,
    ledger_path: str | Path | None = None,
) -> PromotionDecision:
    """Promote the registered candidate to active, or refuse and say why.

    Order of checks is deliberate: the MRR rule is pure and free, the load
    gate hashes a checkpoint directory. A candidate that cannot clear the
    cheap bar never pays for the expensive one.

    Every outcome — promotion, MRR refusal, gate refusal — is appended to
    the persisted event log before returning. A refusal that is not written
    down is a refusal nobody can review.

    ``now`` is injected. The ledger is an operator surface, not the scored
    recall path, but a caller that wants a reproducible ledger (a test, a
    replay) must be able to get one without patching the clock.
    """
    stamp = now or _now_iso()
    ledger = load_promotion_ledger(ledger_path)
    slot = _slot(ledger, model_id)

    cand = WeightRef.from_dict(slot.get("candidate"))
    prev = WeightRef.from_dict(slot.get("active"))
    baseline = prev.base_mrr if prev is not None else None
    improvement = None if baseline is None else candidate_mrr - baseline

    def _refuse(reason: str, detail: str = "") -> PromotionDecision:
        decision = PromotionDecision(
            ok=False,
            reason=reason,
            model_id=model_id,
            min_improvement=min_improvement,
            candidate_mrr=candidate_mrr,
            baseline_mrr=baseline,
            improvement=improvement,
            detail=detail,
        )
        _append_event(ledger, {"event": EVENT_PROMOTE_REFUSED, "at": stamp, **decision.as_dict()})
        _save_promotion_ledger(ledger, ledger_path)
        return decision

    if cand is None:
        return _refuse(REASON_NO_CANDIDATE, "no candidate weights registered")

    ok, reason = evaluate_promotion(
        candidate_mrr=candidate_mrr,
        baseline_mrr=baseline,
        min_improvement=min_improvement,
    )
    if not ok:
        return _refuse(
            reason,
            f"candidate={candidate_mrr:.4f} baseline={baseline:.4f} needs >= {(baseline or 0.0) + min_improvement:.4f}",
        )

    if verify_load_gate:
        from mind_mem.model_gate import gate_check  # lazy: model_gate re-exports this module

        gate = gate_check(cand.path)
        if not gate.passed:
            return _refuse(REASON_LOAD_GATE_REFUSED, f"load gate refused {cand.path}: {gate.reason}")

    promoted = WeightRef(
        model_id=cand.model_id,
        version=cand.version,
        path=cand.path,
        base_mrr=candidate_mrr,
        promoted_at=stamp,
        metadata=dict(cand.metadata),
    )
    if prev is not None:
        slot["rollback"] = prev.as_dict()
    slot["active"] = promoted.as_dict()
    slot["candidate"] = None

    decision = PromotionDecision(
        ok=True,
        reason=REASON_PROMOTED,
        model_id=model_id,
        min_improvement=min_improvement,
        candidate_mrr=candidate_mrr,
        baseline_mrr=baseline,
        improvement=improvement,
        detail=f"{cand.version} -> active",
    )
    _append_event(ledger, {"event": EVENT_PROMOTED, "at": stamp, **decision.as_dict()})
    _save_promotion_ledger(ledger, ledger_path)
    return decision


def revert_weights(
    model_id: str,
    *,
    reason: str,
    now: str | None = None,
    ledger_path: str | Path | None = None,
) -> PromotionDecision:
    """Restore the rollback slot to active. The revert log is PERSISTED.

    The in-memory predecessor kept reverts in a ``deque`` that died with the
    process; an auto-revert fired by an MRR regression at 03:00 left no
    trace by morning. Here both the state change and the event survive.
    """
    stamp = now or _now_iso()
    ledger = load_promotion_ledger(ledger_path)
    slot = _slot(ledger, model_id)
    rb = WeightRef.from_dict(slot.get("rollback"))

    if rb is None:
        decision = PromotionDecision(ok=False, reason=REASON_NO_ROLLBACK, model_id=model_id, detail=reason)
        _append_event(ledger, {"event": EVENT_REVERT_REFUSED, "at": stamp, **decision.as_dict()})
        _save_promotion_ledger(ledger, ledger_path)
        return decision

    slot["active"] = rb.as_dict()
    slot["rollback"] = None
    decision = PromotionDecision(
        ok=True,
        reason=REASON_REVERTED,
        model_id=model_id,
        baseline_mrr=rb.base_mrr,
        detail=reason,
    )
    _append_event(ledger, {"event": EVENT_REVERTED, "at": stamp, **decision.as_dict()})
    _save_promotion_ledger(ledger, ledger_path)
    return decision

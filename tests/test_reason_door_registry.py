# Copyright 2026 STARGA, Inc.
"""Every call in ``src/mind_mem`` that can write a reason into a proposal file or a receipt is classified.

The callees are the proposal-status sink (``_mark_proposal_status``), the
rollback close (``rollback_finish.finish``, imported as ``finish_rollback``)
and its two writes (``_receipt_written``, ``_proposal_marked``), the anchor of
``mm chain recover --reason`` (``evidence_recovery._anchor_metadata``) and the
``detail`` of a promotion-ledger event (``model_gate.PromotionDecision``). Each
call is keyed ``(relpath, enclosing qualname, callee)``, never a line number,
and has a class:

* ``operator-screened``: operator text; the enclosing door calls ``screen_reason`` first;
* ``program``: text the program writes (fixed words, snapshot ids, record ids);
* ``delegate``: the close passes on the reason its caller gave (the callers are classified here);
* ``none``: no reason is passed.

A new site, a gone site and an unknown class fail, so a door that writes
operator text without the screen cannot come in unseen.
"""

from __future__ import annotations

import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: callee -> (the positional index of its reason text or ``None`` for keyword only, the keyword of that text).
CALLEES = {
    "_mark_proposal_status": (None, "reason"),
    "finish": (2, "reason"),
    "finish_rollback": (2, "reason"),
    "_receipt_written": (1, "reason"),
    "_proposal_marked": (2, "reason"),
    "_anchor_metadata": (3, "reason"),
    "PromotionDecision": (None, "detail"),
}
CLASSES = ("operator-screened", "program", "delegate", "none")
SCREEN = "screen_reason"

REGISTRY = {
    "src/mind_mem/apply_engine.py::_rollback_outcome::finish_rollback": ("operator-screened", "R1: the operator's rollback reason"),
    "src/mind_mem/apply_engine.py::_apply_proposal_locked::_mark_proposal_status": ("none", "the apply's status lines"),
    "src/mind_mem/mcp/tools/governance.py::reject_proposal::_mark_proposal_status": ("operator-screened", "J1: the rejection reason"),
    "src/mind_mem/apply_undo.py::_finish::finish": ("program", "P3: fixed words and the ids of kept records"),
    "src/mind_mem/apply_undo.py::_finish::_mark_proposal_status": ("program", "P1: fixed words of the retry"),
    "src/mind_mem/apply_undo.py::undo_failed_apply::_mark_proposal_status": ("program", "P2: fixed words and the snapshot id"),
    "src/mind_mem/rollback_finish.py::finish::_receipt_written": ("delegate", "the reason finish was given"),
    "src/mind_mem/rollback_finish.py::finish::_proposal_marked": ("delegate", "the reason finish was given"),
    "src/mind_mem/rollback_finish.py::_proposal_marked::_mark_proposal_status": ("delegate", "the reason finish was given"),
    "src/mind_mem/evidence_recovery.py::recover_chain::_anchor_metadata": ("operator-screened", "mm chain recover --reason"),
    "src/mind_mem/model_gate.py::revert_weights::PromotionDecision": ("operator-screened", "the reason of a model revert"),
    "src/mind_mem/model_gate.py::promote_weights._refuse::PromotionDecision": ("program", "fixed words, MRR numbers, a gate refusal"),
    "src/mind_mem/model_gate.py::promote_weights::PromotionDecision": ("program", "the promoted version and fixed words"),
}


def _callee(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and (func.attr != "finish" or getattr(func.value, "id", "") == "rollback_finish"):
        return func.attr
    return ""


def _passes_reason(call: ast.Call, callee: str) -> bool:
    index, keyword = CALLEES[callee]
    return any(k.arg == keyword for k in call.keywords) or (index is not None and len(call.args) > index)


class _Scan(ast.NodeVisitor):
    def __init__(self, rel: str) -> None:
        self.rel, self.stack, self.found, self.screened = rel, [], {}, set()

    def _scope(self, node: ast.AST) -> None:
        self.stack.append(node.name)  # type: ignore[attr-defined]
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def visit_Call(self, node: ast.Call) -> None:
        name, qual = _callee(node), ".".join(self.stack) or "<module>"
        if name == SCREEN:
            self.screened.add(qual)
        if name in CALLEES:
            key = f"{self.rel}::{qual}::{name}"
            reason = "reason" if _passes_reason(node, name) else "no-reason"
            self.found.setdefault(key, set()).add(reason)
        self.generic_visit(node)


def scan(root: str) -> tuple[dict[str, set[str]], set[str]]:
    """``(key -> {"reason" | "no-reason"}, the qualified functions that call screen_reason)``."""
    found: dict[str, set[str]] = {}
    screened: set[str] = set()
    base = os.path.join(root, "src", "mind_mem")
    for dirpath, _dirs, files in os.walk(base):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            with open(path, encoding="utf-8") as handle:
                visitor = _Scan(rel)
                visitor.visit(ast.parse(handle.read(), filename=path))
            found.update(visitor.found)
            screened.update(f"{rel}::{q}" for q in visitor.screened)
    return found, screened


def test_every_reason_site_is_classified_and_none_is_gone() -> None:
    found, _screened = scan(ROOT)
    unlisted = sorted(set(found) - set(REGISTRY))
    gone = sorted(set(REGISTRY) - set(found))
    assert not unlisted, f"unclassified reason sites (classify them in REGISTRY): {unlisted}"
    assert not gone, f"listed reason sites that are gone: {gone}"
    for key, (klass, _why) in REGISTRY.items():
        assert (klass == "none") == (found[key] == {"no-reason"}), (key, klass, found[key])


def test_every_class_is_known_and_every_operator_door_calls_the_screen() -> None:
    _found, screened = scan(ROOT)
    assert all(klass in CLASSES and why for klass, why in REGISTRY.values())
    for key, (klass, _why) in REGISTRY.items():
        if klass == "operator-screened":
            assert key.rsplit("::", 1)[0] in screened, f"{key} writes operator text but its door does not call {SCREEN}"


PLANTED = (
    "def door(path, pid, why):\n    _mark_proposal_status(path, pid, 'rejected', reason=why)\n"
    "def anchor(survey, path, sha, why, companion):\n    return _anchor_metadata(survey, path, sha, why, companion)\n"
    "def revert(model_id, why):\n    return PromotionDecision(ok=True, reason='reverted', model_id=model_id, detail=why)\n"
    "def screened(ws, model_id, why):\n    text = screen_reason(ws, why, target='t').text\n"
    "    return PromotionDecision(ok=True, reason='reverted', model_id=model_id, detail=text)\n"
)


def test_positive_control_a_planted_unscreened_caller_is_seen(tmp_path) -> None:
    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    (pkg / "planted.py").write_text(PLANTED, encoding="utf-8")
    found, screened = scan(str(tmp_path))
    assert found == {
        "src/mind_mem/planted.py::door::_mark_proposal_status": {"reason"},
        "src/mind_mem/planted.py::anchor::_anchor_metadata": {"reason"},
        "src/mind_mem/planted.py::revert::PromotionDecision": {"reason"},
        "src/mind_mem/planted.py::screened::PromotionDecision": {"reason"},
    }
    assert screened == {"src/mind_mem/planted.py::screened"}, "only the door that calls the screen counts as screened"

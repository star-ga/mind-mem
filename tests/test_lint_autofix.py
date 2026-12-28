#!/usr/bin/env python3
"""Tests for the lint -> repair-proposal path (mind_mem.lint / lint_autofix).

Gate covered here:
  * three finding classes produce correct proposals (stale date, missing
    metadata, duplicate/contradiction);
  * golden-diff assertions on the staged proposal text;
  * the store is never direct-written — only the proposal file changes;
  * approve_apply round-trips end to end;
  * an unknown finding id raises a typed error, not a traceback.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init
from mind_mem.lint import (
    RULE_DUPLICATE_BLOCK,
    RULE_MISSING_METADATA,
    RULE_STALE_DATE,
    LintError,
    find_finding,
    lint,
)
from mind_mem.lint_autofix import (
    PROPOSAL_FILE,
    LintAutofixError,
    NotAutofixableError,
    UnknownFindingError,
    lint_autofix,
)
from mind_mem.mm_cli import config_set
from mind_mem.v4.feature_flags import FeatureDisabledError

FIXED_NOW = datetime(2026, 8, 27, 12, 0, 0)

# One block per defect class, plus a clean control block.
DECISIONS = """
[D-20260101-001]
Date: 2026-01-01
Status: active
Scope: global
Statement: Default block store backend is SQLite.
Rationale: Zero configuration for a new workspace.
Supersedes: none
Tags: storage
Sources:
- decisions/DECISIONS.md

[D-20260102-002]
Date: 2025-12-30
Status: revoked
Scope: global
Statement: Recall cache is invalidated on every governance event.
Rationale: A stale envelope misleads the next query.
Supersedes: none
Tags: recall
Sources:
- decisions/DECISIONS.md

[D-20260103-003]
Date: 2026-01-03
Status: revoked
Scope:
Statement: Proposals are staged before they are applied.
Rationale: Human review is the gate.
Supersedes: none
Tags: governance
Sources:
- decisions/DECISIONS.md

[D-20260104-004]
Date: 2026-01-04
Status: active
Scope: global
Statement: Default block store backend is SQLite.
Rationale: Restated during onboarding.
Supersedes: none
Tags: storage
Sources:
- decisions/DECISIONS.md
"""

# A required field that is absent entirely and has no content-free
# default — reported, but deliberately not auto-fixable.
DECISIONS_UNFIXABLE = """
[D-20260105-001]
Date: 2026-01-05
Status: active
Scope: global
Statement: Evidence objects are tamper evident.
Supersedes: none
Tags: integrity
Sources:
- decisions/DECISIONS.md
"""


def _make_ws(decisions: str = DECISIONS, *, enable_lint: bool = True, mode: str = "detect_only") -> str:
    ws = tempfile.mkdtemp(prefix="mm_lint_")
    init(ws)
    # ``init`` arms the gate: the bound config goes through
    # ``mm config set``, which writes and re-attests in one step, so a
    # setting change is not read back as tampering.
    config_path = os.path.join(ws, "mind-mem.json")
    if enable_lint:
        config_set(config_path, "v4", {"lint": {"enabled": True}})
    config_set(config_path, "governance_mode", mode)
    state_path = os.path.join(ws, "memory", "intel-state.json")
    with open(state_path, encoding="utf-8") as handle:
        state = json.load(handle)
    state["governance_mode"] = mode
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(decisions)
    return ws


def _digests(ws: str) -> dict[str, str]:
    """sha256 of every corpus file that is NOT the proposal file."""
    out: dict[str, str] = {}
    for root, _dirs, files in os.walk(ws):
        for name in files:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, ws).replace(os.sep, "/")
            if rel == PROPOSAL_FILE:
                continue
            with open(path, "rb") as handle:
                out[rel] = hashlib.sha256(handle.read()).hexdigest()
    return out


def _by_rule(ws: str) -> dict[str, object]:
    return {f.rule: f for f in lint(ws)}


def _staged_text(ws: str) -> str:
    with open(os.path.join(ws, PROPOSAL_FILE), encoding="utf-8") as handle:
        return handle.read()


class TestLintFindings(unittest.TestCase):
    def test_reports_exactly_three_classes(self):
        ws = _make_ws()
        findings = lint(ws)
        self.assertEqual([f.rule for f in findings], [RULE_DUPLICATE_BLOCK, RULE_MISSING_METADATA, RULE_STALE_DATE])
        self.assertEqual(
            [f.block_id for f in findings],
            ["D-20260104-004", "D-20260103-003", "D-20260102-002"],
        )
        self.assertTrue(all(f.autofixable for f in findings))
        self.assertTrue(all(f.finding_id.startswith("LF-") and len(f.finding_id) == 11 for f in findings))

    def test_finding_ids_are_stable_across_runs(self):
        ws = _make_ws()
        self.assertEqual([f.finding_id for f in lint(ws)], [f.finding_id for f in lint(ws)])

    def test_flag_off_disables_the_surface(self):
        ws = _make_ws(enable_lint=False)
        with self.assertRaises(FeatureDisabledError):
            lint(ws)
        with self.assertRaises(FeatureDisabledError):
            lint_autofix(ws, "LF-00000000")

    def test_unknown_rule_is_typed(self):
        ws = _make_ws()
        with self.assertRaises(LintError):
            lint(ws, rules=["no_such_rule"])


class TestProposalGoldenDiff(unittest.TestCase):
    """The staged block is byte-checked, fingerprint included."""

    def _stage(self, rule: str) -> str:
        ws = _make_ws()
        before = _staged_text(ws)
        finding = _by_rule(ws)[rule]
        proposal_id = lint_autofix(ws, finding.finding_id, now=FIXED_NOW)  # type: ignore[attr-defined]
        self.assertEqual(proposal_id, "P-20260827-001")
        after = _staged_text(ws)
        self.assertTrue(after.startswith(before), "the proposal file is append-only")
        return after[len(before) :]

    def test_stale_date_golden(self):
        self.assertEqual(
            self._stage(RULE_STALE_DATE),
            "\n[P-20260827-001]\n"
            "ProposalId: P-20260827-001\nProposedBy: anonymous\n"  # the sink stamp: an unbound caller
            "Type: edit\n"
            "TargetBlock: D-20260102-002\n"
            "Risk: low\n"
            "Evidence:\n"
            "- lint stale_date: Date '2025-12-30' drifted from id anchor '2026-01-02'\n"
            "Rollback: restore_snapshot\n"
            "Ops:\n"
            "- op: update_field\n"
            "  file: decisions/DECISIONS.md\n"
            "  target: D-20260102-002\n"
            "  field: Date\n"
            "  value: 2026-01-02\n"
            "  source_digest: b1-1063665769848ef2e391afa3bb58fac6\n"
            "Fingerprint: v2-218c2684f112b927a300552f22248580\n"
            "Status: staged\n"
            "FilesTouched:\n"
            "- decisions/DECISIONS.md\n"
            "Sources:\n"
            "- lint:stale_date\n"
            "- finding:LF-b07a317a\n",
        )

    def test_missing_metadata_golden(self):
        self.assertEqual(
            self._stage(RULE_MISSING_METADATA),
            "\n[P-20260827-001]\n"
            "ProposalId: P-20260827-001\nProposedBy: anonymous\n"  # the sink stamp: an unbound caller
            "Type: edit\n"
            "TargetBlock: D-20260103-003\n"
            "Risk: low\n"
            "Evidence:\n"
            "- lint missing_metadata: required field 'Scope' is empty\n"
            "Rollback: restore_snapshot\n"
            "Ops:\n"
            "- op: update_field\n"
            "  file: decisions/DECISIONS.md\n"
            "  target: D-20260103-003\n"
            "  field: Scope\n"
            "  value: global\n"
            "  source_digest: b1-36d6ddbdf8406f38d1016b321ff642fd\n"
            "Fingerprint: v2-7798d42a383a884672fca5e982fff04d\n"
            "Status: staged\n"
            "FilesTouched:\n"
            "- decisions/DECISIONS.md\n"
            "Sources:\n"
            "- lint:missing_metadata\n"
            "- finding:LF-87a4c263\n",
        )

    def test_duplicate_golden(self):
        self.assertEqual(
            self._stage(RULE_DUPLICATE_BLOCK),
            "\n[P-20260827-001]\n"
            "ProposalId: P-20260827-001\nProposedBy: anonymous\n"  # the sink stamp: an unbound caller
            "Type: edit\n"
            "TargetBlock: D-20260104-004\n"
            "Risk: high\n"
            "Evidence:\n"
            "- lint duplicate_block: duplicate statement of D-20260101-001\n"
            "Rollback: restore_snapshot\n"
            "Ops:\n"
            "- op: set_status\n"
            "  file: decisions/DECISIONS.md\n"
            "  target: D-20260104-004\n"
            "  status: superseded\n"
            "  source_digest: b1-fbec458ad075964ec1a8cbedcbd03bf1\n"
            "Fingerprint: v2-a7a892b0b9a8e009cce74922c2965657\n"
            "Status: staged\n"
            "FilesTouched:\n"
            "- decisions/DECISIONS.md\n"
            "Sources:\n"
            "- lint:duplicate_block\n"
            "- finding:LF-d6ba55bd\n",
        )


class TestNeverDirectWrites(unittest.TestCase):
    def test_store_untouched_until_approval(self):
        ws = _make_ws()
        before = _digests(ws)
        for finding in lint(ws):
            lint_autofix(ws, finding.finding_id, now=FIXED_NOW)
        self.assertEqual(_digests(ws), before, "lint_autofix must not touch anything but the proposal file")
        staged = parse_file(os.path.join(ws, PROPOSAL_FILE))
        self.assertEqual(len(staged), 3)
        self.assertTrue(all(b.get("Status") == "staged" for b in staged))
        self.assertEqual(
            [b["ProposalId"] for b in staged],
            ["P-20260827-001", "P-20260827-002", "P-20260827-003"],
        )


class TestTypedErrors(unittest.TestCase):
    def test_identical_repair_is_refused_once_staged(self):
        ws = _make_ws()
        finding = _by_rule(ws)[RULE_STALE_DATE]
        lint_autofix(ws, finding.finding_id, now=FIXED_NOW)  # type: ignore[attr-defined]
        with self.assertRaises(LintAutofixError) as ctx:
            lint_autofix(ws, finding.finding_id, now=FIXED_NOW)  # type: ignore[attr-defined]
        self.assertIn("already staged", str(ctx.exception))
        self.assertEqual(len(parse_file(os.path.join(ws, PROPOSAL_FILE))), 1)

    def test_find_finding_round_trips(self):
        ws = _make_ws()
        wanted = lint(ws)[0]
        self.assertEqual(find_finding(ws, wanted.finding_id), wanted)
        self.assertIsNone(find_finding(ws, "LF-deadbeef"))

    def test_malformed_finding_id(self):
        ws = _make_ws()
        with self.assertRaises(UnknownFindingError) as ctx:
            lint_autofix(ws, "not-a-finding")
        self.assertIn("malformed finding id", str(ctx.exception))

    def test_well_formed_but_absent_finding_id(self):
        ws = _make_ws()
        with self.assertRaises(UnknownFindingError) as ctx:
            lint_autofix(ws, "LF-deadbeef")
        self.assertIn("no such finding", str(ctx.exception))
        self.assertIsInstance(ctx.exception, LintAutofixError)

    def test_missing_workspace(self):
        with self.assertRaises(LintAutofixError):
            lint_autofix(os.path.join(tempfile.gettempdir(), "mm_lint_absent_ws"), "LF-deadbeef")

    def test_not_autofixable_is_typed(self):
        ws = _make_ws(DECISIONS_UNFIXABLE)
        findings = lint(ws)
        self.assertEqual(len(findings), 1)
        self.assertFalse(findings[0].autofixable)
        self.assertIn("Rationale", findings[0].detail)
        with self.assertRaises(NotAutofixableError):
            lint_autofix(ws, findings[0].finding_id, now=FIXED_NOW)


class TestApproveApplyRoundTrip(unittest.TestCase):
    def test_end_to_end(self):
        from unittest.mock import patch

        from mind_mem.mcp.tools import governance

        ws = _make_ws(mode="enforce")
        finding = _by_rule(ws)[RULE_STALE_DATE]
        proposal_id = lint_autofix(ws, finding.finding_id, now=FIXED_NOW)  # type: ignore[attr-defined]

        env = dict(os.environ)
        env["MIND_MEM_WORKSPACE"] = ws
        with patch.dict(os.environ, env, clear=True):
            dry = json.loads(governance.approve_apply.__wrapped__(proposal_id, dry_run=True))
            self.assertEqual(dry["status"], "dry_run_passed", dry)
            with patch("mind_mem.apply_engine.check_preconditions", return_value=(True, ["stubbed"])):
                applied = json.loads(governance.approve_apply.__wrapped__(proposal_id, dry_run=False))
        self.assertEqual(applied["status"], "applied", applied)

        blocks = {b["_id"]: b for b in parse_file(os.path.join(ws, "decisions", "DECISIONS.md"))}
        self.assertEqual(blocks["D-20260102-002"]["Date"], "2026-01-02")
        staged = {b["ProposalId"]: b for b in parse_file(os.path.join(ws, PROPOSAL_FILE))}
        self.assertEqual(staged[proposal_id]["Status"], "applied")
        self.assertEqual(lint(ws, rules=[RULE_STALE_DATE]), ())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


# One defect, everything else schema-complete: isolates a repair from the
# precondition gate so the apply path itself can be measured.
DECISIONS_STALE_ONLY = """
[D-20260201-001]
Date: 2026-07-15
Status: active
Scope: global
Statement: Recall ranks with BM25F before any vector leg.
Rationale: Deterministic core.
Supersedes: none
Tags: recall
Sources:
- decisions/DECISIONS.md
"""

DECISIONS_DUPLICATE_ONLY = """
[D-20260301-001]
Date: 2026-03-01
Status: active
Scope: global
Statement: Proposals are staged before they are applied.
Rationale: Human review is the gate.
Supersedes: none
Tags: governance
Sources:
- decisions/DECISIONS.md

[D-20260301-002]
Date: 2026-03-01
Status: active
Scope: global
Statement: Proposals are staged before they are applied.
Rationale: Restated during onboarding.
Supersedes: none
Tags: governance
Sources:
- decisions/DECISIONS.md
"""


def mind_mem_file() -> str:
    """Path to the installed/checked-out ``mind_mem`` package file."""
    import mind_mem

    return mind_mem.__file__


class TestLintRepairsReachTheCorpus(unittest.TestCase):
    """Staging a repair is half the path; it has to be appliable too.

    Every test above stops at the staged proposal, which is why the
    deadlock documented here survived: the surface was never exercised
    past ``lint_autofix``.
    """

    def _stage_and_apply(self, decisions: str, rule: str) -> tuple[bool, str]:
        from mind_mem.apply_engine import apply_proposal

        ws = _make_ws(decisions, mode="governed")
        finding = _by_rule(ws)[rule]
        proposal_id = lint_autofix(ws, finding.finding_id, now=FIXED_NOW)
        # ``check_preconditions`` runs the validator in a subprocess and
        # points PYTHONPATH at the package's grandparent, which is the repo
        # root in a source checkout -- where ``mind_mem`` is not importable
        # because it lives under ``src/``. Without this the gate fails on
        # ModuleNotFoundError and every assertion here would be measuring
        # the harness instead of the gate.
        src_dir = os.path.dirname(os.path.dirname(os.path.abspath(mind_mem_file())))
        prior = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = src_dir if not prior else src_dir + os.pathsep + prior
        os.environ["MIND_MEM_SCOPE"] = "admin"
        try:
            return apply_proposal(ws, proposal_id)
        finally:
            os.environ.pop("MIND_MEM_SCOPE", None)
            if prior:
                os.environ["PYTHONPATH"] = prior
            else:
                os.environ.pop("PYTHONPATH", None)

    def test_a_stale_date_repair_applies_to_an_otherwise_valid_corpus(self):
        ok, message = self._stage_and_apply(DECISIONS_STALE_ONLY, RULE_STALE_DATE)
        self.assertTrue(ok, message)

    def test_a_duplicate_block_repair_applies_to_an_otherwise_valid_corpus(self):
        ok, message = self._stage_and_apply(DECISIONS_DUPLICATE_ONLY, RULE_DUPLICATE_BLOCK)
        self.assertTrue(ok, message)

    def test_a_missing_metadata_repair_is_REFUSED_by_the_precondition_gate(self):
        """The rule whose repair the apply gate can never accept — asserted, not xfailed.

        INVERTED FROM `@unittest.expectedFailure` DELIBERATELY. The knowledge below is
        real and measured, but an unconditional xfail runs on no matrix row: the
        assertion never executes, the summary counts it beside the passes, and
        `test_no_vacuous_skips.py::test_no_unconditional_skip_or_xfail` fails the build
        for exactly that reason. So this asserts the CURRENT behaviour — the apply is
        REFUSED — which makes the test execute and turns it into a tripwire: the day the
        deadlock below is fixed this test goes red and someone updates it on purpose,
        rather than a silent xfail flipping to a silent pass.

        ``missing_metadata`` fires on an empty schema-required field, and
        ``_FIELD_DEFAULTS`` offers a repair for exactly two of them --
        ``Scope`` and ``Supersedes`` -- both in
        ``DECISION_REQUIRED_FIELDS``. So the defect the repair targets is
        precisely what ``validate_py`` fails the corpus for, while
        ``apply_proposal`` runs ``check_preconditions`` (validate +
        intel_scan) BEFORE applying and refuses on any issue. Measured on
        a real workspace:

            FAIL approve: Precondition check failed: validate: FAIL
            (37 checks | 36 passed | 1 issues) -- "Decisions: Scope:
            missing in 1/2 blocks"
        """
        ok, message = self._stage_and_apply(DECISIONS, RULE_MISSING_METADATA)
        self.assertFalse(
            ok,
            "the missing_metadata repair was ACCEPTED. That is the deadlock described "
            "above being fixed, which is good news and makes this test obsolete -- "
            "delete it and tick the roadmap item, do not weaken it. Message was: "
            f"{message}",
        )
        # AND for the RIGHT REASON. `assertFalse(ok)` alone passes on any refusal at all --
        # an authorization failure, a missing workspace, a harness error -- so it would keep
        # passing while the deadlock was fixed and something unrelated broke instead.
        # Verified by mutation: substituting `(False, "Unrelated authorization failure")`
        # satisfied the bare assertion.
        self.assertIn(
            "Precondition check failed",
            message,
            "the repair was refused, but not by the precondition gate this test is about -- "
            f"so the refusal says nothing about the deadlock. Message was: {message}",
        )

    def test_an_unfixable_defect_DOES_block_an_unrelated_repair(self):
        """A validator-failing defect anywhere blocks every other repair.

        The gate is corpus-wide, not proposal-scoped, so the empty
        ``Scope`` on ``D-20260103-003`` in the shared fixture also blocks
        the unrelated ``stale_date`` repair on ``D-20260101-001`` -- which
        applies cleanly when it is the only defect present (see above).
        A corpus that has lint findings at all is the normal case for a
        repair, so this is the broader half of the deadlock.
        """
        ok, message = self._stage_and_apply(DECISIONS, RULE_STALE_DATE)
        self.assertFalse(
            ok,
            "an unrelated repair applied despite a validator-failing defect elsewhere in "
            "the corpus, so the gate became proposal-scoped rather than corpus-wide -- "
            "the fix this test waits for. Delete this test and tick the roadmap item "
            f"rather than weakening it. Message was: {message}",
        )
        # Same reasoning as above: pin the CAUSE, not merely the refusal.
        self.assertIn(
            "Precondition check failed",
            message,
            "refused, but not by the corpus-wide precondition gate this test is about -- "
            f"the refusal is therefore not evidence about it. Message was: {message}",
        )

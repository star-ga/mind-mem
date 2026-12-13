"""Every staged proposal passes one writer, and that writer stamps ``ProposedBy``.

:mod:`mind_mem.proposal_sink` is the only code that appends a proposal to a
``*_PROPOSED.md`` file. It stamps the principal the transport bound (or the
unattributed identity) and drops any ``ProposedBy`` line the rendered text
carried. A static guard fails CI when any other function appends to a
proposal file, so a new door cannot stage around the stamp.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest

import mind_mem
from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.lint import RULE_DUPLICATE_BLOCK
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mm_cli import config_set
from mind_mem.proposal_sink import stamped_block

BLOCK = "\n[P-20261212-009]\nProposalId: P-20261212-009\nType: edit\nStatus: staged\n"
SRC = Path(mind_mem.__file__).resolve().parent
SINK = ("proposal_sink.py", "stage_proposal_block")
#: Advisory notes only: RESOLUTIONS_PROPOSED.md is not an approvable file (asserted below), so nothing there is staged.
ADVISORY = ("conflict_resolver.py", "generate_resolution_proposals")


class TestStampedBlock:
    def test_an_unbound_caller_is_stamped_as_the_unattributed_identity(self) -> None:
        assert stamped_block(BLOCK) == BLOCK.replace("009\nType", "009\nProposedBy: anonymous\nType")

    def test_a_bound_caller_is_stamped_as_its_principal(self) -> None:
        with bind_current_agent("alice"):
            assert "\nProposalId: P-20261212-009\nProposedBy: alice\n" in stamped_block(BLOCK)

    def test_a_rendered_proposer_line_is_never_kept(self) -> None:
        forged = BLOCK.replace("Status: staged\n", "Status: staged\nProposedBy: carol\n")
        with bind_current_agent("alice"):
            text = stamped_block(forged)
        assert "carol" not in text and text.count("ProposedBy:") == 1 and "ProposedBy: alice" in text

    @pytest.mark.parametrize("text", ["\n[X]\nType: edit\n", BLOCK + BLOCK])
    def test_one_call_stages_exactly_one_proposal(self, text: str) -> None:
        with pytest.raises(ValueError, match="exactly one ProposalId"):
            stamped_block(text)


def test_the_graph_stamp_drops_a_caller_supplied_proposer() -> None:
    from mind_mem.approval_identity import stamp_graph_proposer

    assert stamp_graph_proposer({"proposer": "carol", "derives_from": ["D-1"]}) == {"derives_from": ["D-1"]}
    with bind_current_agent("alice"):
        assert stamp_graph_proposer({"proposer": "carol"}) == {"proposer": "alice"}
    assert stamp_graph_proposer(None) == {}


def _appends_to_a_proposal_file(func: ast.AST) -> bool:
    """True when *func* opens a file for append and names a proposal file or path."""
    names = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(func) if isinstance(n, ast.Attribute)}
    names.add(getattr(func, "name", ""))
    texts = {n.value for n in ast.walk(func) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    names_a_proposal = any("propos" in name.lower() for name in names) or any("_PROPOSED.md" in text for text in texts)
    for call in (n for n in ast.walk(func) if isinstance(n, ast.Call)):
        callee = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
        modes = [a.value for a in call.args[1:2] if isinstance(a, ast.Constant)] + [
            k.value.value for k in call.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)
        ]
        if callee == "open" and any(isinstance(m, str) and "a" in m for m in modes) and names_a_proposal:
            return True
    return False


def _proposal_appenders(source: str) -> set[str]:
    tree = ast.parse(source)
    return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _appends_to_a_proposal_file(n)}


class TestOneWriter:
    def test_no_function_but_the_sink_appends_to_a_proposal_file(self) -> None:
        found = {(str(p.relative_to(SRC)), name) for p in SRC.rglob("*.py") for name in _proposal_appenders(p.read_text(encoding="utf-8"))}
        assert found == {SINK, ADVISORY}, f"stage proposals through proposal_sink.stage_proposal_block: {sorted(found - {SINK, ADVISORY})}"

    def test_the_advisory_file_is_not_approvable(self) -> None:
        from mind_mem.apply_engine import PROPOSED_FILES

        assert not any("RESOLUTIONS" in name for name in PROPOSED_FILES)

    def test_positive_control_the_guard_sees_a_direct_append(self) -> None:
        door = (
            "def stage(ws):\n    proposal_path = os.path.join(ws, PROPOSAL_FILE)\n"
            "    with open(proposal_path, 'a', encoding='utf-8') as handle:\n        handle.write(render(p))\n"
        )
        assert _proposal_appenders(door) == {"stage"}
        assert _proposal_appenders(door.replace("'a'", "'r'")) == set()


DECISIONS = "".join(
    f"\n[{bid}]\nDate: {date}\nStatus: active\nScope: global\nStatement: Default block store backend is SQLite.\n"
    f"Rationale: {why}\nSupersedes: none\nTags: storage\nSources:\n- decisions/DECISIONS.md\n"
    for bid, date, why in (("D-20260101-001", "2026-01-01", "Zero configuration."), ("D-20260104-004", "2026-01-04", "Restated."))
)


@pytest.fixture
def lint_ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from mind_mem.mcp.infra import rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    ws = str(tmp_path / "ws")
    init(ws)
    config_set(os.path.join(ws, "mind-mem.json"), "v4.lint", {"enabled": True})
    config_set(os.path.join(ws, "mind-mem.json"), "governance_mode", "enforce")
    state_path = os.path.join(ws, "memory", "intel-state.json")
    with open(state_path, encoding="utf-8") as handle:
        state = json.load(handle)
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump({**state, "governance_mode": "enforce"}, handle)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(DECISIONS)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with use_workspace(ws):
        yield ws


def _lint_stage(principal: str) -> str:
    from mind_mem.mcp.tools import lint as lint_tools

    report = json.loads(lint_tools.lint(rule=RULE_DUPLICATE_BLOCK))  # unbound: the LF- id is content-addressed
    finding = next(f["finding_id"] for f in report["findings"] if f["rule"] == RULE_DUPLICATE_BLOCK)
    with bind_current_agent(principal):
        return str(json.loads(lint_tools.lint_autofix(finding))["proposal_id"])


def _approve(pid: str) -> dict[str, Any]:
    from mind_mem.mcp.tools import governance

    with patch("mind_mem.apply_engine.check_preconditions", return_value=(True, ["patched"])):
        return dict(json.loads(governance.approve_apply(pid, dry_run=False)))


class TestLintAutofixDoor:
    def test_a_bound_lint_repairer_cannot_approve_its_own_repair(self, lint_ws: str) -> None:
        """Review reproduction: alice stages a lint repair, then approves it as alice."""
        from mind_mem.apply_engine import find_proposal

        pid = _lint_stage("alice")
        proposal, _source = find_proposal(lint_ws, pid)
        assert proposal is not None and proposal["ProposedBy"] == "alice"
        with bind_current_agent("alice"):
            result = _approve(pid)
        assert result["status"] == "failed" and "Self-approval refused: alice proposed" in result["message"]
        with bind_current_agent("carol"):  # positive control: a second identity applies it
            assert _approve(pid)["status"] == "applied"

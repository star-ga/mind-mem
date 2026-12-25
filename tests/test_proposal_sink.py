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
from mind_mem.proposal_sink import stage_proposal_block, stamped_block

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


class TestReadBack:
    """The sink reads its own output back the way the file reader reads it, before a byte lands."""

    def test_a_carriage_return_is_refused(self) -> None:
        forged = BLOCK.replace("Status: staged\n", "Status: staged\rProposedBy: carol\n")
        with pytest.raises(ValueError, match="carriage return"):
            stamped_block(forged)

    def test_a_second_block_in_the_text_is_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly one block"):
            stamped_block(BLOCK + "\n[D-20261212-001]\nStatus: active\n")

    def test_a_replaced_stamp_is_refused(self) -> None:
        from mind_mem.proposal_sink import _check_read_back

        twice = BLOCK.replace("Type", "ProposedBy: carol\nProposedBy: anonymous\nType")
        with pytest.raises(ValueError, match="equal to the stamp"):
            _check_read_back(twice, "anonymous")
        _check_read_back(BLOCK.replace("Type", "ProposedBy: anonymous\nType"), "anonymous")  # positive control

    @pytest.mark.parametrize("who", ["alice", ""])
    def test_a_continuation_line_that_turns_the_stamp_into_a_list_is_refused(self, who: str, tmp_path: Any) -> None:
        """Regression: a line after ProposalId made ProposedBy read back as ['<stamp>', 'extra']."""
        listed = "[P-20261213-001]\nProposalId: P-20261213-001\n- extra\nType: edit\n"
        path = tmp_path / "EDITS_PROPOSED.md"
        path.write_text("# Proposals\n", encoding="utf-8")
        with bind_current_agent(who):
            with pytest.raises(ValueError, match="equal to the stamp"):
                stamped_block(listed)
            with pytest.raises(ValueError, match="equal to the stamp"):
                stage_proposal_block(str(path), listed)
        assert path.read_text(encoding="utf-8") == "# Proposals\n"

    @pytest.mark.parametrize("value", ["carol", "anonymous extra", ""])
    def test_a_stamp_that_reads_back_as_another_value_is_refused(self, value: str) -> None:
        from mind_mem.proposal_sink import _check_read_back

        with pytest.raises(ValueError, match="equal to the stamp"):
            _check_read_back(BLOCK.replace("Type", f"ProposedBy: {value}\nType"), "anonymous")

    def test_a_blank_proposal_id_is_refused(self) -> None:
        with pytest.raises(ValueError, match="one ProposalId"):
            stamped_block(BLOCK.replace("ProposalId: P-20261212-009", "ProposalId: "))

    def test_a_multi_line_principal_is_refused(self) -> None:
        with bind_current_agent("alice\nProposedBy: carol"), pytest.raises(ValueError, match="line separator or a control character"):
            stamped_block(BLOCK)

    def test_a_refused_block_writes_nothing(self, tmp_path: Any) -> None:
        path = tmp_path / "EDITS_PROPOSED.md"
        path.write_text("# Proposals\n", encoding="utf-8")
        with pytest.raises(ValueError):
            stage_proposal_block(str(path), BLOCK.replace("\n", "\r\n"))
        assert path.read_text(encoding="utf-8") == "# Proposals\n"

    def test_a_file_that_ends_mid_line_gets_a_line_break_first(self, tmp_path: Any) -> None:
        from mind_mem.block_parser import parse_file

        path = tmp_path / "EDITS_PROPOSED.md"
        path.write_text("[P-20261212-001]\nProposalId: P-20261212-001\nProposedBy: alice\nStatus: staged", encoding="utf-8")
        stage_proposal_block(str(path), BLOCK.lstrip("\n"))
        blocks = parse_file(str(path))
        assert [(b["_id"], b["ProposedBy"], b["Status"]) for b in blocks] == [
            ("P-20261212-001", "alice", "staged"),
            ("P-20261212-009", "anonymous", "staged"),
        ]


def test_the_graph_stamp_drops_a_caller_supplied_proposer() -> None:
    from mind_mem.approval_identity import stamp_graph_proposer

    assert stamp_graph_proposer({"proposer": "carol", "derives_from": ["D-1"]}) == {"derives_from": ["D-1"], "proposer": "anonymous"}
    with bind_current_agent("alice"):
        assert stamp_graph_proposer({"proposer": "carol"}) == {"proposer": "alice"}
    assert stamp_graph_proposer(None) == {"proposer": "anonymous"}  # the key is always written: no key means legacy


def test_the_relation_signal_stamp_replaces_a_carried_proposer() -> None:
    from mind_mem.proposal_sink import stamped_signal_block

    assert stamped_signal_block({"_id": "SIG-1", "ProposedBy": "carol"}) == {"_id": "SIG-1", "ProposedBy": "anonymous"}
    with bind_current_agent("alice"):
        assert stamped_signal_block({"_id": "SIG-1"}) == {"_id": "SIG-1", "ProposedBy": "alice"}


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
        if callee == "append_text" and names_a_proposal:  # the sealed-file-aware append (sealed_text.append_text)
            return True
    return False


def _proposal_appenders(source: str) -> set[str]:
    tree = ast.parse(source)
    return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _appends_to_a_proposal_file(n)}


#: The only modules that may write a stamp field.
STAMP_WRITERS = frozenset({"proposal_sink.py", "approval_identity.py"})
_STAMP_KEYS = frozenset({"ProposedBy", "proposer", "ProposerParty", "proposer_party"})
_STAMP_NAMES = frozenset({"PROPOSER_FIELD", "GRAPH_PROPOSER_KEY", "PARTY_FIELD", "GRAPH_PARTY_KEY"})


def _docstrings(tree: ast.AST) -> set[int]:
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    return {id(n.body[0].value) for n in nodes if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}


def _is_stamp_key(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        return node.value in _STAMP_KEYS
    return isinstance(node, ast.Name) and node.id in _STAMP_NAMES


def _stamp_writes(source: str) -> list[int]:
    """Lines that write a stamp field: a dict key, a subscript store, a ``dict(...)`` keyword or a rendered ``ProposedBy:`` line."""
    tree = ast.parse(source)
    docs = _docstrings(tree)
    hits: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and any(_is_stamp_key(key) for key in node.keys):
            hits.append(node.lineno)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and _is_stamp_key(node.slice):
            hits.append(node.lineno)
        elif isinstance(node, ast.Call) and any(k.arg in _STAMP_KEYS for k in node.keywords):
            hits.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs and "ProposedBy:" in node.value:
            hits.append(node.lineno)
    return hits


class TestStampFieldWriters:
    def test_no_module_but_the_sink_and_the_identity_module_writes_a_stamp_field(self) -> None:
        found = {
            str(path.relative_to(SRC)): lines
            for path in SRC.rglob("*.py")
            if path.name not in STAMP_WRITERS and (lines := _stamp_writes(path.read_text(encoding="utf-8")))
        }
        assert found == {}, f"write the proposer stamp only through proposal_sink / approval_identity: {found}"

    @pytest.mark.parametrize(
        "snippet",
        [
            "meta = {'proposer': who}",
            "block[PROPOSER_FIELD] = who",
            "dict(ProposedBy=who)",
            "line = f'ProposedBy: {who}'",
            "m['proposer'] = 1",
            "m['ProposerParty'] = party",
        ],
    )
    def test_positive_control_the_guard_sees_each_write_form(self, snippet: str) -> None:
        assert _stamp_writes(snippet) == [1]
        assert _stamp_writes('"""A docstring may name ProposedBy: freely."""\nx = meta.get("proposer")') == []


def test_no_public_function_takes_a_verified_argument() -> None:
    """Only a bound principal verifies an outcome actor; no public function takes a verified flag."""
    found = [
        (str(path.relative_to(SRC)), node.name)
        for path in SRC.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
        and any("verified" in a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs))
    ]
    assert found == []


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
        through = "def stage(ws):\n    proposal_path = os.path.join(ws, PROPOSAL_FILE)\n    append_text(proposal_path, render(p))\n"
        assert _proposal_appenders(through) == {"stage"}  # an append through the sealed-file-aware helper counts too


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
        """Regression: alice stages a lint repair, then approves it as alice."""
        from mind_mem.apply_engine import find_proposal

        pid = _lint_stage("alice")
        proposal, _source = find_proposal(lint_ws, pid)
        assert proposal is not None and proposal["ProposedBy"] == "alice"
        with bind_current_agent("alice"):
            result = _approve(pid)
        assert result["status"] == "failed" and "Self-approval refused: alice proposed" in result["message"]
        with bind_current_agent("carol"):  # positive control: a second identity applies it
            assert _approve(pid)["status"] == "applied"

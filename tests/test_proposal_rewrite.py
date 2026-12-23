"""Every change of a staged proposal file passes the one rewrite, and the stamp never moves.

Regression: ``reject_proposal`` wrote its reason into the proposal
block. A reason with a carriage return gave the file reader new
``Status: staged`` and ``ProposedBy: <other>`` lines that won (the last
repeated key wins), so the proposer re-staged its own proposal under a new
stamp and approved it. :func:`mind_mem.proposal_sink.write_proposal_status`
is now the only rewrite: it refuses a CR or LF in every value and reads its
result back, and the approval rule refuses a proposal whose stamp was
replaced after staging.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Iterator

import pytest

import mind_mem
from mind_mem import apply_engine
from mind_mem.apply_engine import find_proposal
from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mm_cli import config_set
from mind_mem.proposal_sink import write_proposal_status
from mind_mem.proposal_status import _mark_proposal_status

TARGET = "D-20261212-201"
SRC = Path(mind_mem.__file__).resolve().parent
BLOCK = "[P-20261212-009]\nProposalId: P-20261212-009\nProposedBy: alice\nType: edit\nStatus: staged\n"
OTHER = "\n[P-20261212-010]\nProposalId: P-20261212-010\nProposedBy: bob\nStatus: staged\n"


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from mind_mem.mcp.infra import rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["patched"]))
    path = str(tmp_path / "ws")
    init(path)
    config_set(os.path.join(path, "mind-mem.json"), "governance_mode", "propose")
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n")
        fh.write("Rationale: chosen in review\nTags: build\n")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with use_workspace(path):
        yield path


def _stage(who: str) -> str:
    from mind_mem.mcp.tools import governance

    with bind_current_agent(who):
        out = json.loads(
            governance.propose_update(
                block_type="decision", statement="the build uses tool B", rationale="tool B replaced tool A", supersedes=TARGET
            )
        )
    return str(out["proposal_id"])


@pytest.mark.parametrize("injected", ["anonymous", "bob"])
def test_regression_a_reject_reason_cannot_restage_under_a_new_proposer(ws: str, injected: str) -> None:
    from mind_mem.mcp.tools import governance

    pid = _stage("alice")
    before = open(find_proposal(ws, pid)[1] or "", encoding="utf-8").read()
    with bind_current_agent("alice"):
        rejected = json.loads(governance.reject_proposal(pid, f"no longer needed\rStatus: staged\rProposedBy: {injected}"))
        found, source = find_proposal(ws, pid)
        approved = json.loads(governance.approve_apply(pid, dry_run=False))
    assert rejected.get("status") == "unchanged" and "carriage return" in rejected["error"]
    assert open(source or "", encoding="utf-8").read() == before  # the refused rewrite wrote nothing
    assert found is not None and (found["Status"], found["ProposedBy"]) == ("staged", "alice")
    assert approved["status"] != "applied" and "Self-approval refused: alice proposed" in str(approved)


def test_a_plain_reject_reason_still_lands_with_its_continuation_lines(ws: str) -> None:
    from mind_mem.mcp.tools import governance

    pid = _stage("alice")
    with bind_current_agent("carol"):
        out = json.loads(governance.reject_proposal(pid, "superseded by the review\r\nsee the notes\nProposedBy: bob"))
    found, _source = find_proposal(ws, pid)
    assert out["status"] == "rejected" and found is not None
    assert (found["Status"], found["ProposedBy"]) == ("rejected", "alice")
    assert found["Reason"].splitlines() == ["superseded by the review", "see the notes", "ProposedBy: bob"]


def _file(tmp_path: Any, text: str = BLOCK + OTHER) -> str:
    path = tmp_path / "EDITS_PROPOSED.md"
    path.write_text(text, encoding="utf-8")
    return str(path)


class TestTheOneRewrite:
    @pytest.mark.parametrize(
        ("annotations", "continuation"),
        [((("Reason", "x\rmore"),), ()), ((("Reason", "x\nmore"),), ()), ((("Reason", "x"),), ("y\rz",)), ((("Reason", "x"),), ("y\nz",))],
    )
    def test_a_harmless_line_break_is_refused_too(self, tmp_path: Any, annotations: Any, continuation: Any) -> None:
        path = _file(tmp_path)
        with pytest.raises(ValueError, match="carriage return or a line feed"):
            write_proposal_status(path, "P-20261212-009", "rejected", annotations, continuation)

    @pytest.mark.parametrize(
        ("status", "annotations", "continuation", "match"),
        [
            ("rejected\rStatus: staged", (), (), "line feed"),
            ("rejected\n", (), (), "line feed"),
            ("rejected", (("Reason", "x\rProposedBy: bob"),), (), "line feed"),
            ("rejected", (("Reason", "x\nProposedBy: bob"),), (), "line feed"),
            ("rejected", (("Rejected\r", "now"),), (), "may not use the key"),
            ("rejected", (("reason", "lower-case key"),), (), "may not use the key"),
            ("rejected", (("Reason", "x"),), ("y\rProposedBy: bob",), "line feed"),
            ("rejected", (("Reason", "x"),), ("y\nProposedBy: bob",), "line feed"),
            ("rejected", (("ProposedBy", "bob"),), (), "may not use the key"),
            ("rejected", (("ProposalId", "P-1"),), (), "may not use the key"),
            ("rejected", (("Status", "staged"),), (), "may not use the key"),
            ("Rejected", (), (), "lower-case letters"),
        ],
    )
    def test_each_unsafe_value_is_refused(self, tmp_path: Any, status: str, annotations: Any, continuation: Any, match: str) -> None:
        path = _file(tmp_path)
        with pytest.raises(ValueError, match=match):
            write_proposal_status(path, "P-20261212-009", status, annotations, continuation)
        assert Path(path).read_text(encoding="utf-8") == BLOCK + OTHER

    @pytest.mark.parametrize(
        ("edit", "match"),
        [
            (lambda t: t.replace("ProposedBy: alice", "ProposedBy: bob"), "may not change"),
            (lambda t: t.replace("Type: edit", "Type: edit\nProposedBy: bob"), "may not change"),
            (lambda t: t.replace("ProposedBy: bob", "ProposedBy: carol"), "may not change"),
            (lambda t: t.replace(OTHER, ""), "keep every block"),
            (lambda t: t.replace("Status: rejected", "Status: staged", 1), "with Status: rejected"),
            (lambda t: t + BLOCK.replace("[P-20261212-009]", "\n[P-20261212-011]").replace("staged", "rejected"), "keep every block"),
        ],
    )
    def test_the_rewrite_check_refuses_every_other_change(self, edit: Any, match: str) -> None:
        """The check the rewrite runs before and after it writes, given a result that changed something else."""
        from mind_mem.proposal_sink import _check_rewrite

        before = BLOCK + OTHER
        after = before.replace("Status: staged", "Status: rejected", 1)
        _check_rewrite(before, after, "P-20261212-009", "rejected", frozenset({"Status"}))  # positive control
        with pytest.raises(ValueError, match=match):
            _check_rewrite(before, edit(after), "P-20261212-009", "rejected", frozenset({"Status"}))

    def test_the_rewrite_check_needs_exactly_one_target(self) -> None:
        from mind_mem.proposal_sink import _check_rewrite

        twice = BLOCK + "\n" + BLOCK.replace("[P-20261212-009]", "[P-20261212-012]")
        with pytest.raises(ValueError, match="exactly one block"):
            _check_rewrite(twice, twice.replace("staged", "rejected"), "P-20261212-009", "rejected", frozenset({"Status"}))

    def test_a_safe_rewrite_changes_only_the_status_and_its_annotations(self, tmp_path: Any) -> None:
        from mind_mem.block_parser import parse_file

        path = _file(tmp_path)
        write_proposal_status(path, "P-20261212-009", "rolled_back", (("RolledBack", "now"), ("Reason", "undo")), ("more",))
        mine, other = parse_file(path)
        assert (mine["Status"], mine["ProposedBy"], mine["Reason"]) == ("rolled_back", "alice", "undo\nmore")
        assert (other["Status"], other["ProposedBy"]) == ("staged", "bob")

    def test_a_block_restamped_by_a_hand_edit_stays_refused_after_a_rewrite(self, tmp_path: Any) -> None:
        """A CR hand edit gave the reader a second stamp; the rewrite keeps what the reader sees and approval refuses it."""
        from mind_mem.approval_identity import approval_refusal
        from mind_mem.block_parser import parse_file

        path = _file(tmp_path, BLOCK.replace("Type: edit", "Type: edit\rProposedBy: bob") + OTHER)
        write_proposal_status(path, "P-20261212-009", "staged", (("Reason", "plain"),))
        mine = parse_file(path)[0]
        assert mine["ProposedBy"] == "bob" and "Restamped proposal refused" in str(approval_refusal(mine, "bob"))

    def test_a_duplicate_proposal_id_is_refused(self, tmp_path: Any) -> None:
        path = _file(tmp_path, BLOCK + "\n" + BLOCK.replace("[P-20261212-009]", "[P-20261212-099]"))
        with pytest.raises(ValueError):
            write_proposal_status(path, "P-20261212-009", "rejected")

    def test_a_missing_proposal_is_a_lookup_error(self, tmp_path: Any) -> None:
        with pytest.raises(LookupError):
            write_proposal_status(_file(tmp_path), "P-20261212-404", "rejected")

    def test_a_write_that_does_not_land_is_refused(self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        import mind_mem.proposal_sink as sink

        path = _file(tmp_path)
        real = sink.os.replace
        monkeypatch.setattr(sink.os, "replace", lambda src, dst: (real(src, dst), Path(dst).write_text("lost", encoding="utf-8")))
        with pytest.raises(ValueError, match="did not land"):
            write_proposal_status(path, "P-20261212-009", "rejected")


@pytest.mark.parametrize("status", ["applied", "rejected", "rolled_back", "deferred"])
def test_every_status_writer_refuses_a_carriage_return_in_its_reason(tmp_path: Any, status: str) -> None:
    path = _file(tmp_path)
    assert _mark_proposal_status(path, "P-20261212-009", status, reason="why\rProposedBy: bob") is False
    assert Path(path).read_text(encoding="utf-8") == BLOCK + OTHER
    assert _mark_proposal_status(path, "P-20261212-009", status, reason="a plain reason") is True  # positive control


class TestTheStampIsFixedAtStaging:
    def test_a_second_stamp_line_is_refused_at_every_door(self, ws: str) -> None:
        from mind_mem.apply_engine import apply_proposal
        from mind_mem.approval_identity import approving_as

        pid = _stage("alice")
        source = find_proposal(ws, pid)[1] or ""
        text = Path(source).read_text(encoding="utf-8")
        Path(source).write_text(text.replace("ProposedBy: alice\n", "ProposedBy: alice\nProposedBy: bob\n"), encoding="utf-8")
        with bind_current_agent("alice"):
            assert "Restamped proposal refused" in apply_proposal(ws, pid, dry_run=True)[1]
        with approving_as("carol"):  # the operator door does not pass it either
            assert "Restamped proposal refused" in apply_proposal(ws, pid, dry_run=True)[1]

    def test_the_relation_signal_store_takes_the_same_rule(self) -> None:
        from mind_mem.approval_identity import approval_refusal

        record = {"ProposedBy": "bob", "_unparsed": ["ProposedBy: alice"]}
        assert "Restamped" in str(approval_refusal(record, "carol", "SIG-1"))
        assert approval_refusal({"ProposedBy": "bob"}, "carol", "SIG-1") is None  # positive control


def _rewrites_a_proposal_file(func: ast.AST) -> bool:
    """True when *func* opens a write-mode file or replaces one, and names a proposal file or path."""
    names = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(func) if isinstance(n, ast.Attribute)}
    names.add(getattr(func, "name", ""))
    texts = {n.value for n in ast.walk(func) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    if not (any("propos" in name.lower() for name in names) or any("_PROPOSED.md" in text for text in texts)):
        return False
    for call in (n for n in ast.walk(func) if isinstance(n, ast.Call)):
        callee = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
        modes = [a.value for a in call.args[1:2] if isinstance(a, ast.Constant)] + [
            k.value.value for k in call.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)
        ]
        on_os = isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "os"
        writes = callee == "open" and any(isinstance(m, str) and set(m) & set("wax+") for m in modes)
        sealed = callee in ("append_text", "rewrite_text")  # the sealed-file-aware writes (sealed_text)
        if writes or sealed or callee == "replace_file" or (on_os and callee in ("replace", "rename")):
            return True
    return False


#: Writers that name a proposal but rewrite no proposal file (each reviewed).
NOT_A_PROPOSAL_FILE = {
    ("conflict_resolver.py", "generate_resolution_proposals"): "RESOLUTIONS_PROPOSED.md is advisory, not approvable",
    ("apply_engine.py", "write_receipt"): "APPLY_RECEIPT.md in the snapshot folder",
    ("schema_version.py", "_migrate_v1_to_v2"): "mind-mem.json (it only creates the proposed/ folder)",
    ("validate_py.py", "run"): "the validation report file",
}


def test_no_function_but_the_sink_writes_a_proposal_file() -> None:
    found = {
        (str(path.relative_to(SRC)), node.name)
        for path in SRC.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _rewrites_a_proposal_file(node)
    }
    sink = {("proposal_sink.py", "stage_proposal_block"), ("proposal_sink.py", "write_proposal_status")}
    assert found - set(NOT_A_PROPOSAL_FILE) <= sink, f"change a proposal file only through proposal_sink: {sorted(found - sink)}"
    assert sink <= found, "positive control: the guard sees the sink's own writers"
    planted = ast.parse("def door(tmp, proposal_path):\n    replace_file(tmp, proposal_path)\n").body[0]
    assert _rewrites_a_proposal_file(planted), "positive control: the shared replace counts as a write"
    planted = ast.parse("def door(proposal_path, text):\n    append_text(proposal_path, text)\n").body[0]
    assert _rewrites_a_proposal_file(planted), "positive control: the sealed-file-aware append counts as a write"
    assert set(NOT_A_PROPOSAL_FILE) <= found, "a NOT_A_PROPOSAL_FILE entry the guard no longer finds is stale"


def test_a_reason_that_names_a_block_and_a_date_still_lands(tmp_path: Any) -> None:
    """The parser derives entities and dates from the whole block; a reason that adds some is not a changed field."""
    path = _file(tmp_path)
    write_proposal_status(path, "P-20261212-009", "rolled_back", (("RolledBack", "now"), ("Reason", "kept T-20261205-001 on 2026-12-05")))
    assert "Reason: kept T-20261205-001 on 2026-12-05" in Path(path).read_text(encoding="utf-8")


def test_a_staged_value_with_a_line_break_that_repeats_a_field_is_refused() -> None:
    """A rendered value whose LF starts a second ``Status:`` line would replace the first; the sink refuses it."""
    from mind_mem.proposal_sink import stamped_block

    block = "\n[P-20261212-009]\nProposalId: P-20261212-009\nType: edit\nStatus: staged\nEvidence: x\nStatus: applied\n"
    with pytest.raises(ValueError, match="equal to the stamp"):
        stamped_block(block)
    stamped_block(block.replace("Status: applied\n", ""))  # positive control

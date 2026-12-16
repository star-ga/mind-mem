"""The proposal sink: each comparison field and each scan boundary is pinned.

:func:`mind_mem.proposal_sink.write_proposal_status` finds the ``Status``
line of one block, rewrites it, inserts the annotation lines and reads the
result back. Each test here fixes one rule of that function: the lines it
compares, where its block scan starts and stops, and which arguments it
refuses. A refused rewrite leaves the file byte-equal. The stamp writer
(:func:`~mind_mem.proposal_sink.stage_proposal_block`) is pinned the same way.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem import proposal_sink
from mind_mem.audit_context import bind_current_agent
from mind_mem.proposal_sink import stage_proposal_block, stamped_block, write_proposal_status

PID = "P-20261213-001"
NEXT = "P-20261213-002"


def _file(tmp_path: Path, text: str) -> str:
    path = str(tmp_path / "EDITS_PROPOSED.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _refused(path: str, error: type[Exception], match: str, *args: object, **kwargs: object) -> None:
    before = _read(path)
    with pytest.raises(error, match=match):
        write_proposal_status(path, *args, **kwargs)  # type: ignore[arg-type]
    assert _read(path) == before
    assert not os.path.exists(path + ".tmp")


def _block(pid: str, *lines: str) -> str:
    return "\n".join([f"[{pid}]", f"ProposalId: {pid}", "ProposedBy: alice", *lines]) + "\n"


# --- comparison fields -------------------------------------------------------


def test_w06_a_rewrite_that_moves_an_unparsed_line_into_an_annotation_is_refused(tmp_path: Path) -> None:
    path = _file(tmp_path, f"[{PID}]\nProposalId: {PID}\nProposedBy: anonymous\nStatus: staged\n  - stray\nType: edit\n")
    _refused(path, ValueError, "may not change", PID, "rejected", [("Reason", "")])


def test_an_earlier_value_of_an_annotation_key_may_stay(tmp_path: Path) -> None:
    """A block deferred once keeps its first ``Reason`` line; the rewrite may add a second one."""
    path = _file(tmp_path, _block(PID, "Reason: first look", "Status: deferred", "Type: edit"))
    write_proposal_status(path, PID, "rejected", [("Reason", "second look")])
    assert "Status: rejected\nReason: second look\n" in _read(path)


def test_a_status_line_that_does_not_win_is_refused(tmp_path: Path) -> None:
    """Two ``Status`` lines: the reader keeps the last, so a rewrite of the first changes nothing it reads."""
    path = _file(tmp_path, _block(PID, "Status: staged", "Type: edit", "Status: deferred"))
    _refused(path, ValueError, f"must leave {PID} with Status: rejected", PID, "rejected")


def test_the_other_blocks_are_compared_too(tmp_path: Path) -> None:
    """A rewrite of one block that reaches into its neighbour is refused, and the neighbour stays."""
    text = _block(PID, "Status: staged") + "\n" + _block(NEXT, "Status: staged")
    path = _file(tmp_path, text)
    write_proposal_status(path, NEXT, "rejected", [("Reason", "no")])
    landed = _read(path)
    assert landed.split(f"[{NEXT}]")[0] == text.split(f"[{NEXT}]")[0]
    assert landed.endswith("Status: rejected\nReason: no\n")


# --- scan boundaries ---------------------------------------------------------


def test_w07_a_block_without_a_status_line_is_a_lookup_error_and_the_next_block_is_untouched(tmp_path: Path) -> None:
    path = _file(tmp_path, _block(PID, "Type: edit") + "\n" + _block(NEXT, "Status: staged"))
    _refused(path, LookupError, f"no Status line for proposal {PID}", PID, "rejected")


def test_a_missing_status_line_in_the_only_block_is_a_lookup_error(tmp_path: Path) -> None:
    path = _file(tmp_path, _block(PID, "Type: edit"))
    _refused(path, LookupError, "no Status line", PID, "rejected")


def test_the_scan_back_stops_at_the_block_header(tmp_path: Path) -> None:
    """The target's ``Status`` follows its ``ProposalId``; the previous block's ``Status`` is not a candidate."""
    path = _file(tmp_path, _block(NEXT, "Status: staged") + "\n" + _block(PID, "Type: edit", "Status: staged"))
    write_proposal_status(path, PID, "rejected")
    landed = _read(path)
    assert landed.count("Status: staged") == 1 and landed.endswith("Status: rejected\n")


def test_the_scan_back_reaches_line_zero(tmp_path: Path) -> None:
    """A ``ProposalId`` with no header above it is found and then refused by the read-back, not reported missing."""
    path = _file(tmp_path, f"Status: staged\nProposalId: {PID}\n")
    _refused(path, ValueError, "exactly one block", PID, "rejected")


def test_a_status_line_above_the_proposal_id_is_found(tmp_path: Path) -> None:
    path = _file(tmp_path, f"[{PID}]\nStatus: staged\nProposalId: {PID}\nProposedBy: alice\n")
    write_proposal_status(path, PID, "rejected")
    assert _read(path) == f"[{PID}]\nStatus: rejected\nProposalId: {PID}\nProposedBy: alice\n"


def test_the_last_line_of_the_file_is_scanned(tmp_path: Path) -> None:
    path = _file(tmp_path, f"[{PID}]\nProposalId: {PID}\nProposedBy: alice\nStatus: staged")
    write_proposal_status(path, PID, "applied")
    assert _read(path).endswith("Status: applied")


def test_the_proposal_id_line_is_matched_whole(tmp_path: Path) -> None:
    """``P-...-0010`` is not ``P-...-001``: a prefix match would rewrite the wrong block."""
    longer = f"{PID}0"
    path = _file(tmp_path, _block(longer, "Status: staged") + "\n" + _block(PID, "Status: staged"))
    write_proposal_status(path, PID, "rejected")
    landed = _read(path)
    assert landed.split(f"[{PID}]")[0] == _block(longer, "Status: staged") + "\n"
    assert landed.endswith("Status: rejected\n")


def test_the_proposal_id_line_is_matched_after_strip(tmp_path: Path) -> None:
    path = _file(tmp_path, f"[{PID}]\nProposalId: {PID}  \nProposedBy: alice\nStatus: staged\n")
    write_proposal_status(path, PID, "rejected")
    assert "Status: rejected" in _read(path)


def test_a_key_that_starts_with_status_is_not_the_status_line(tmp_path: Path) -> None:
    path = _file(tmp_path, _block(PID, "StatusNote: kept", "Status: staged"))
    write_proposal_status(path, PID, "rejected")
    assert "StatusNote: kept\nStatus: rejected" in _read(path)


# --- refused arguments -------------------------------------------------------


@pytest.mark.parametrize("status", ["rejected x", "rejected:", "Rejected"])
def test_a_status_is_matched_whole(tmp_path: Path, status: str) -> None:
    _refused(_file(tmp_path, _block(PID, "Status: staged")), ValueError, "lower-case letters", PID, status)


@pytest.mark.parametrize("key", ["Reason x", "Reason:", "reason", "Status", "ProposalId", "ProposedBy"])
def test_an_annotation_key_is_matched_whole_and_the_fixed_keys_are_refused(tmp_path: Path, key: str) -> None:
    _refused(_file(tmp_path, _block(PID, "Status: staged")), ValueError, "may not use the key", PID, "rejected", [(key, "v")])


@pytest.mark.parametrize("line", ["one\ntwo", "one\rtwo"])
def test_a_continuation_line_is_one_line(tmp_path: Path, line: str) -> None:
    path = _file(tmp_path, _block(PID, "Status: staged"))
    _refused(path, ValueError, "continuation line must not hold", PID, "rejected", [("Reason", "r")], [line])


def test_a_write_that_did_not_land_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _file(tmp_path, _block(PID, "Status: staged"))
    monkeypatch.setattr(proposal_sink.os, "replace", lambda src, dst: None)
    with pytest.raises(ValueError, match="did not land"):
        write_proposal_status(path, PID, "rejected")


# --- the stamp writer --------------------------------------------------------


@pytest.mark.parametrize("principal", ["   ", "a\nb"])
def test_a_blank_or_multi_line_stamp_is_refused(principal: str) -> None:
    with bind_current_agent(principal), pytest.raises(ValueError, match="must not be blank|line separator or a control character"):
        stamped_block(f"[{PID}]\nProposalId: {PID}\nStatus: staged\n")


@pytest.mark.parametrize(("tail", "lead"), [("Status: staged\r", ""), ("Status: staged\n", ""), ("Status: staged", "\n")])
def test_a_carriage_return_at_the_end_of_the_file_is_a_line_break(tmp_path: Path, tail: str, lead: str) -> None:
    path = str(tmp_path / "EDITS_PROPOSED.md")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(f"[{NEXT}]\nProposalId: {NEXT}\nProposedBy: alice\n{tail}")
    with bind_current_agent("carol"):
        written = stage_proposal_block(path, f"[{PID}]\nProposalId: {PID}\nStatus: staged\n")
    assert written.startswith(f"{lead}[{PID}]")

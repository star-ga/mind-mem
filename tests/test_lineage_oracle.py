# Copyright 2026 STARGA, Inc.
"""Self-test of the write-class history checker: a planted lost write and a silent leftover are red, a correct history is green."""

from __future__ import annotations

from write_class.lineage_oracle import check, check_files, check_untouched

R = "D-20261205-401"


def _history(apply_outcome: str = "undone", kept: tuple[str, ...] = ()) -> list[dict]:
    return [
        {"kind": "door_write", "id": R, "nonce": "d1", "ack": True},
        {"kind": "apply", "snap": "s1", "nonces": {R: ["a1"]}, "outcome": apply_outcome, "kept": list(kept), "reply": " ".join(kept)},
        {"kind": "door_write", "id": R, "nonce": "d2", "ack": True},
    ]


def test_a_correct_history_is_green() -> None:
    assert check(_history(), {R: ["seed", "d1", "d2"]}) == []
    assert check(_history("committed"), {R: ["seed", "d1", "a1", "d2"]}) == []


def test_a_planted_lost_write_is_red() -> None:
    assert check(_history(), {R: ["seed", "d1"]}) == [f"lost write: door nonce d2 of {R} is in no final or deleted lineage"]
    assert check(_history("committed"), {R: ["seed", "d1", "d2"]}) == [f"lost write: committed apply s1 nonce a1 of {R} is gone"]


def test_a_nonce_in_a_deleted_lineage_is_not_lost() -> None:
    history = _history() + [{"kind": "door_delete", "id": R, "lineage": ["seed", "d1", "d2"], "ack": True}]
    assert check(history, {R: None}) == []


def test_an_undo_that_leaves_an_unnamed_apply_nonce_is_red() -> None:
    assert check(_history(), {R: ["seed", "d1", "a1", "d2"]}) == [f"silent leftover: undone apply s1 left nonce a1 in {R}, not named kept"]
    assert check(_history(kept=(R,)), {R: ["seed", "d1", "a1", "d2"]}) == []


def test_a_rollback_that_leaves_its_nonce_and_an_unnamed_kept_record_are_red() -> None:
    history = _history("committed") + [{"kind": "rollback", "snap": "s1", "ok": True, "kept": []}]
    assert check(history, {R: ["seed", "d1", "a1", "d2"]}) == [f"rollback of s1 left its nonce a1 in {R}"]
    unnamed = [{"kind": "retry", "snap": "s1", "ok": True, "kept": [R], "reply": "undo done"}]
    assert check(unnamed, {}) == [f"reply of s1 does not name kept record {R}"]


def test_untouched_and_file_checks() -> None:
    assert check_untouched({"X": "a"}, {"X": "a"}) == [] and check_untouched({"X": "a"}, {"X": "b"}) == ["untouched record X changed"]
    assert check_files({"a.md", "b.md"}, {"a.md"}) == ["file removed: b.md"] and check_files({"a.md"}, set(), {"a.md"}) == []


def test_a_rollback_after_a_same_content_rewrite_is_a_violation() -> None:
    """N9: a same-content door write after a committed apply must block its rollback (B31)."""
    from write_class.lineage_oracle import check

    apply = {"kind": "apply", "snap": "s1", "nonces": {"D-1": ["a1"]}, "outcome": "committed", "kept": []}
    same = {"kind": "same", "id": "D-1", "ack": True}
    rollback = {"kind": "rollback", "snap": "s1", "ok": True, "kept": []}
    assert any("same-content" in v for v in check([apply, same, rollback], {"D-1": []}))
    assert not check([apply, same, {**rollback, "ok": False}], {"D-1": ["a1"]})


def test_a_lost_door_create_and_a_gap_leftover_are_violations() -> None:
    from write_class.lineage_oracle import check, check_gaps

    assert check([{"kind": "door_create", "id": "IMP-1", "ack": True}], {"IMP-1": None})
    undone = {"kind": "apply", "snap": "s2", "nonces": {}, "gaps": ["g7"], "outcome": "undone", "kept": []}
    assert check_gaps([undone], "text with g7 left") and not check_gaps([undone], "clean text")
    named = {**undone, "kept": ["decisions/DECISIONS.md (text after D-1)"]}
    assert not check_gaps([named], "text with g7 left")


def test_a_refused_forced_rollback_is_a_violation() -> None:
    """F9: a forced rollback follows an apply no door wrote, so its refusal (or an apply that did not commit) is named."""
    from write_class.lineage_oracle import check

    apply = {"kind": "apply", "snap": "s8", "nonces": {"D-1": ["a8"]}, "outcome": "committed", "kept": []}
    forced = {"kind": "rollback", "snap": "s8", "ok": False, "kept": [], "forced": True, "reply": "refused"}
    assert any("forced rollback of s8 was refused" in v for v in check([apply, forced], {"D-1": ["a8"]}))
    assert not check([apply, {**forced, "ok": True}], {"D-1": []}) and not check([apply, {**forced, "forced": False}], {"D-1": ["a8"]})

# Copyright 2026 STARGA, Inc.
"""``taken_new_ids`` names an op whose new blocks do not parse; it never skips one in silence.

The probe runs before the apply's snapshot. An op it cannot parse is left to
the apply, which reports the parse failure when the op runs; the probe logs
the skip (op name and error type, never the block text). An error of another
type is not a parse failure and is not caught here.
"""

from __future__ import annotations

from typing import Any

import pytest

from mind_mem import apply_create
from mind_mem.block_parser import BlockTextError, parse_blocks


class _Recorder:
    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, Any]]] = []

    def warning(self, event: str, **data: Any) -> None:
        self.warnings.append((event, data))


def test_an_op_that_does_not_parse_is_logged_and_left_to_the_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(apply_create, "_log", recorder, raising=False)
    proposal = {"Ops": [{"op": "append_block", "new_block": ["not", "text"]}, {"op": "set_field", "patch": "x"}]}
    assert apply_create.taken_new_ids(None, proposal) == []
    assert recorder.warnings == [("taken_new_ids_unparsed", {"op": "append_block", "index": 0, "error": "BlockTextError"})]


@pytest.mark.parametrize("error", [KeyError, AttributeError, TypeError, ValueError, RuntimeError])
def test_an_error_that_is_not_a_parse_failure_is_not_swallowed(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def boom(_text: str) -> list[dict[str, Any]]:
        raise error("a fault of the parser")

    monkeypatch.setattr("mind_mem.block_parser.parse_blocks", boom)
    with pytest.raises(error, match="a fault of the parser"):
        apply_create.taken_new_ids(None, {"Ops": [{"op": "append_block", "patch": "[D-1]\nStatement: x"}]})


@pytest.mark.parametrize("text", [None, ["not", "text"], b"[D-1]", "[D-1]\nConstraintSignatures:\n-\nConstraintSignatures: x\n- id: a"])
def test_a_text_that_is_no_block_text_has_one_error_type(text: Any) -> None:
    with pytest.raises(BlockTextError):
        parse_blocks(text)


def test_the_skip_names_the_real_index_and_later_ops_are_still_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A parse-failing op at index 1 is logged with index 1, and the valid op after it still names its taken id."""
    recorder = _Recorder()
    monkeypatch.setattr(apply_create, "_log", recorder, raising=False)
    taken = "D-20261220-002"
    monkeypatch.setattr(apply_create, "get_by_id_current", lambda _store, block_id: {"_id": block_id} if block_id == taken else None)
    proposal = {
        "Ops": [
            {"op": "append_block", "new_block": "[D-20261220-001]\nStatement: free"},
            {"op": "append_block", "new_block": ["not", "text"]},
            {"op": "append_block", "new_block": "[D-20261220-002]\nStatement: taken"},
        ]
    }
    assert apply_create.taken_new_ids(None, proposal) == [taken]
    assert recorder.warnings == [("taken_new_ids_unparsed", {"op": "append_block", "index": 1, "error": "BlockTextError"})]

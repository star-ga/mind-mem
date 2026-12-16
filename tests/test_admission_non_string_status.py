# Copyright 2026 STARGA, Inc.
"""A block whose status is not a string is withheld, never read as text, and never crashes the filter.

A parsed corpus or a row store can carry a status of another type (a number, a list from a
repeated key). The allow-list of one call compares status text, so only a string reaches it.
"""

from __future__ import annotations

import pytest

from mind_mem.admissibility import admissible, admit_corpus


@pytest.mark.parametrize("status", [5, ["pending"], {"state": "pending"}])
def test_a_status_that_is_not_text_is_withheld_with_an_allow_list(status: object) -> None:
    blocks = [{"_id": "D-20260101-001", "Status": status}, {"_id": "D-20260101-002", "Status": "active"}]
    allow = frozenset({"pending"})
    assert admissible(blocks, allow=allow) == {"D-20260101-002"}
    assert [b["_id"] for b in admit_corpus(blocks, allow=allow)] == ["D-20260101-002"]


def test_a_released_block_with_a_status_that_is_not_text_is_served() -> None:
    blocks = [{"_id": "D-20260101-001", "Status": 5}]
    assert admissible(blocks, releases=frozenset({"D-20260101-001"}), allow=frozenset({"pending"})) == {"D-20260101-001"}

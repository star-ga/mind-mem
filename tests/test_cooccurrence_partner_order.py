# Copyright 2026 STARGA, Inc.
"""Which co-occurrence partners a block keeps when the list is full.

The list is stored as JSON and capped. It is ordered by the last time a partner
was seen, so the cap drops the one not seen for the longest. It was cut in the
iteration order of a set, which a process picks by its hash seed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mind_mem.block_metadata import BlockMetadataManager

SEED = "D-20260101-000"


def _partner(n: int) -> str:
    return f"D-20260102-{n:03d}"


@pytest.fixture
def manager(tmp_path: Path) -> BlockMetadataManager:
    return BlockMetadataManager(str(tmp_path / "block_meta.db"))


def test_the_cap_keeps_the_partners_seen_most_recently(manager: BlockMetadataManager) -> None:
    for n in range(100):
        manager.record_access([SEED, _partner(n)])
    assert manager.get_co_occurring_blocks(SEED, limit=200) == [_partner(n) for n in range(99, 49, -1)]


def test_a_partner_seen_again_is_kept(manager: BlockMetadataManager) -> None:
    for n in range(100):
        manager.record_access([SEED, _partner(n)])
    for _ in range(3):
        manager.record_access([SEED, _partner(0)])
    partners = manager.get_co_occurring_blocks(SEED, limit=200)
    assert partners[0] == _partner(0)
    assert len(partners) == 50
    assert len(set(partners)) == 50, "a partner seen again is listed once"


def test_partners_of_one_recall_keep_their_result_order(manager: BlockMetadataManager) -> None:
    manager.record_access([SEED, _partner(3), _partner(1), _partner(2)])
    manager.record_access([SEED, _partner(9), _partner(1)])
    assert manager.get_co_occurring_blocks(SEED) == [_partner(9), _partner(1), _partner(3), _partner(2)]

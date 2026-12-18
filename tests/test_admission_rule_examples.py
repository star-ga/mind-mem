# Copyright 2026 STARGA, Inc.
"""The admission rule of one candidate, checked on generated candidate lists against the rule written out here.

A candidate is served when its status is not a tombstone, and its status is admissible, or is named in the
allow set, or its id is released. The status is read under the key the caller names, which may be any text.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from mind_mem.admissibility import admit_leg, is_admissible_status

STATUSES: tuple[Any, ...] = (
    None,
    "",
    [],
    "active",
    " Active ",
    "tombstoned",
    " TOMBSTONED ",
    "pending",
    "Pending ",
    "quarantined",
    5,
    ["x"],
)
IDS = ("D-20260101-001", "D-20260101-002", "D-20260101-003", "")
KEYS = ("Status", "status", "")
ALLOW = ("pending", "tombstoned", "quarantined")


def _served(hit: dict[str, Any], key: str, releases: frozenset[str], allow: frozenset[str]) -> bool:
    status = hit.get(key)
    text = status.strip().lower() if isinstance(status, str) else None
    if text == "tombstoned":
        return False
    if is_admissible_status(status) or text in allow:
        return True
    return str(hit.get("_id") or "") in releases


def _case(rng: random.Random) -> tuple[list[dict[str, Any]], str, frozenset[str], frozenset[str]]:
    key = rng.choice(KEYS)
    hits: list[dict[str, Any]] = []
    for _ in range(rng.randint(0, 6)):
        hit: dict[str, Any] = {} if rng.random() < 0.15 else {"_id": rng.choice(IDS)}
        if rng.random() < 0.85:
            hit[key] = rng.choice(STATUSES)
        hits.append(hit)
    releases = frozenset(rng.sample(IDS, rng.randint(0, len(IDS))))
    allow = frozenset(rng.sample(ALLOW, rng.randint(0, len(ALLOW))))
    return hits, key, releases, allow


@pytest.mark.parametrize("seed", range(40))
def test_each_candidate_is_served_by_the_rule_under_the_key_the_caller_names(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(25):
        hits, key, releases, allow = _case(rng)
        expected = [hit for hit in hits if _served(hit, key, releases, allow)]
        assert admit_leg(hits, status_key=key, releases=releases, allow=allow) == expected, (seed, hits, key, releases, allow)


def test_an_allowed_tombstone_status_stays_withheld_with_no_release() -> None:
    hit = {"_id": "D-20260101-001", "Status": "tombstoned"}
    assert admit_leg([hit], status_key="Status", releases=frozenset(), allow=frozenset({"tombstoned"})) == []


def test_the_empty_key_is_read_like_any_other_key() -> None:
    allowed = {"_id": "D-20260101-001", "": "pending"}
    erased = {"_id": "D-20260101-002", "": "tombstoned"}
    unstated = {"_id": "D-20260101-003"}
    kept = admit_leg(
        [allowed, erased, unstated], status_key="", releases=frozenset({"D-20260101-002"}), allow=frozenset({"pending", "tombstoned"})
    )
    assert kept == [allowed, unstated]


def test_an_empty_candidate_has_no_status_and_is_served() -> None:
    assert admit_leg([{}], status_key="Status", releases=frozenset({"D-20260101-001"}), allow=frozenset()) == [{}]


def test_an_allowed_status_is_served_while_other_ids_are_released() -> None:
    hit = {"_id": "D-20260101-001", "Status": "Pending "}
    assert admit_leg([hit], status_key="Status", releases=frozenset({"D-20260101-002"}), allow=frozenset({"pending"})) == [hit]

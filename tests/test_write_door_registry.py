# Copyright 2026 STARGA, Inc.
"""Registry A: every call in ``src/mind_mem`` that writes or deletes a record is classified (5.0.4 write rule).

Each site is keyed ``(relpath, enclosing qualname, callee)`` with its count,
never a line number, and has a class: create-only, compare-and-set, a
delegate, the undo, an explicit operator rewind, a primitive, an apply file
op, or a non-corpus file. A new unclassified site, a gone site and an unknown
class all fail, so a raw ``store.write_block(...)`` cannot come back unseen.
"""

from __future__ import annotations

import json
import os

from write_class.door_scan import CLASSES, scan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "write_door_registry.json")


def _registry() -> dict:
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def test_every_door_call_site_is_classified_and_none_is_gone() -> None:
    found, listed = scan(ROOT), _registry()
    unlisted = {k: n for k, n in found.items() if listed.get(k, {}).get("count") != n}
    gone = sorted(k for k in listed if k not in found)
    assert not unlisted, f"unclassified or changed door call sites (classify them in {FIXTURE}): {unlisted}"
    assert not gone, f"listed door call sites that are gone (remove them from the registry): {gone}"


def test_every_class_is_a_known_class_with_a_reason() -> None:
    bad = {k: v for k, v in _registry().items() if v.get("class") not in CLASSES or not v.get("reason")}
    assert not bad, bad


def test_positive_control_a_planted_raw_write_is_seen(tmp_path) -> None:
    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    (pkg / "planted.py").write_text("def door(store, block):\n    store.write_block(block)\n", encoding="utf-8")
    assert scan(str(tmp_path)) == {"src/mind_mem/planted.py::door::write_block": 1}

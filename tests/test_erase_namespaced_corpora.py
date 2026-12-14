# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""An erase reaches a derived block in every corpus a user surface serves, not only the root corpus.

Fixture: the canary corpus of ``test_erase_reaches_derived_blocks`` plus derived
blocks in ``shared/``, ``agents/bob/`` and a declared custom namespace
``projects/``, reached by the ``DerivedFrom`` field and by ``derived_from``
edges, and a chain that walks root -> agents/bob -> projects -> root.

* Positive control: before the delete, the unbound caller (root and declared
  custom) and the bound ``ops`` caller (every namespace) are served every marker.
* After an erase of the source through the MCP door: each derived block is
  tombstoned in the file of the namespace that holds it, and no USER tool or
  resource serves a marker, unbound or bound, with ``include_pending=True``,
  and after a release decision that names a namespaced block.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_erase_reaches_derived_blocks import CALLERS, D1, RESOURCES, S, _engine_recall, _seed, erase, release
from test_read_surface_acl_enumeration import _call, _read_resource, _tools, sweep
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

NS_FIELD, NS_EDGE = "D-20260101-611", "D-20260101-612"
BOB_FIELD, BOB_EDGE = "D-20260101-621", "D-20260101-622"
CUSTOM_FIELD, ROOT_BACK = "D-20260101-631", "IMP-D6-BACK"
#: marker -> (namespace file, id, DerivedFrom value or ``None`` when an edge reaches it)
NAMESPACED = {
    "zqNSFIELD": ("shared/decisions/DECISIONS.md", NS_FIELD, S),
    "zqNSEDGE": ("shared/decisions/DECISIONS.md", NS_EDGE, None),
    "zqBOBFIELD": ("agents/bob/decisions/DECISIONS.md", BOB_FIELD, D1),
    "zqBOBEDGE": ("agents/bob/decisions/DECISIONS.md", BOB_EDGE, None),
    "zqCUSTFIELD": ("projects/decisions/DECISIONS.md", CUSTOM_FIELD, BOB_FIELD),
    "zqROOTBACK": ("memory/IMPORTED.md", ROOT_BACK, CUSTOM_FIELD),
}
EDGES = ((NS_EDGE, S), (BOB_EDGE, NS_FIELD))


def declare_custom_namespace(root: Path, name: str = "projects") -> None:
    """Declare *name* as a searchable custom namespace and let ``ops`` read it."""
    cfg_path = root / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.setdefault("recall", {}).setdefault("namespace_properties", {})[name] = {"reachability": "searchable"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    acl_path = root / "mind-mem-acl.json"
    acl = json.loads(acl_path.read_text(encoding="utf-8"))
    ops = acl["agents"]["ops"]
    ops["namespaces"], ops["read"] = [*ops["namespaces"], name], [*ops["read"], name]
    acl_path.write_text(json.dumps(acl), encoding="utf-8")


def seed_namespaces(root: Path) -> None:
    from mind_mem import sqlite_index
    from mind_mem.block_lineage import add_block_edge

    declare_custom_namespace(root)
    for marker, (rel, block_id, source) in NAMESPACED.items():
        _w(root, rel, _blk(block_id, f"{marker}canary", extra=f"\nDerivedFrom: {source}" if source else ""))
    for derived, source in EDGES:
        add_block_edge(str(root), derived, source, "derived_from")
    sqlite_index.build_index(str(root))


@pytest.fixture
def corpus(ws: Path) -> Path:
    _seed(ws)
    seed_namespaces(ws)
    return ws


def status_in(root: Path, rel: str, block_id: str) -> Any:
    """The ``Status`` of *block_id* as the namespace file *rel* holds it (``None`` when absent)."""
    from mind_mem.block_parser import parse_file

    found = [block for block in parse_file(str(root / rel)) if block.get("_id") == block_id]
    return found[0].get("Status") if found else None


def served(root: Path, who: str | None, markers: dict[str, Any] = NAMESPACED) -> set[str]:
    """Every marker of *markers* any USER tool, resource, id lookup or include_pending recall serves to *who*."""
    tool = _tools()["get_block"]
    bodies = [_engine_recall(root, who), *(_call(tool, root, who, block_id=spec[1]) for spec in markers.values())]
    bodies += [body for responses in sweep(root, who).values() for body in responses]
    bodies += [_read_resource(root, who, uri) for uri in RESOURCES]
    return {marker for marker in markers if any(marker in body for body in bodies)}


def test_every_namespaced_derived_block_is_served_before_the_delete(corpus: Path) -> None:
    reach = {who: served(corpus, who) for who in CALLERS}
    assert reach["ops"] == set(NAMESPACED), f"positive control: the bound caller misses {set(NAMESPACED) - reach['ops']}"
    assert {"zqCUSTFIELD", "zqROOTBACK"} <= reach[None], f"positive control: the unbound caller misses {reach[None]}"


def test_an_erase_tombstones_each_derived_block_in_the_namespace_that_holds_it(corpus: Path) -> None:
    reply = erase(corpus)
    assert '"status": "deleted"' in reply, reply
    statuses = {marker: status_in(corpus, rel, block_id) for marker, (rel, block_id, _src) in NAMESPACED.items()}
    assert statuses == dict.fromkeys(NAMESPACED, "tombstoned"), statuses
    assert status_in(corpus, "agents/bob/decisions/DECISIONS.md", "D-BOB-ACT") == "active", "a block not derived from S was written"


def test_after_an_erase_no_user_surface_serves_a_namespaced_derived_block(corpus: Path) -> None:
    assert '"status": "deleted"' in erase(corpus)
    for who in CALLERS:
        assert not served(corpus, who), f"{who!r} was served erased text from a namespace"
    release(corpus, NS_FIELD)
    release(corpus, BOB_EDGE)
    for who in CALLERS:
        assert not served(corpus, who), f"a release decision readmitted a namespaced tombstone for {who!r}"


def test_the_authorisation_row_names_the_namespace_of_each_tombstone(corpus: Path) -> None:
    from test_derivation_closure import _chain

    assert '"status": "deleted"' in erase(corpus)
    admitted = [row["metadata"] for row in _chain(str(corpus)) if row["metadata"].get("delete_phase") == "admitted"][-1]
    names = admitted["closure_namespaces"]
    expected = {NS_FIELD: ["shared"], NS_EDGE: ["shared"], BOB_FIELD: ["agents/bob"], BOB_EDGE: ["agents/bob"]}
    assert {bid: names[bid] for bid in expected} == expected
    assert names[CUSTOM_FIELD] == ["projects"] and names[ROOT_BACK] == [""], names
    assert admitted["closure_absent"] == [], admitted
    tombstone = [row["metadata"] for row in _chain(str(corpus)) if row["metadata"].get("door") == "derivation_closure.tombstone"][-1]
    assert tombstone["closure_namespaces"] == names, "the tombstone row names other corpora than the authorisation row"


def test_an_id_held_in_two_corpora_is_tombstoned_in_both(corpus: Path) -> None:
    from mind_mem import sqlite_index
    from mind_mem.derivation_closure import plan_delete, tombstone_closure
    from mind_mem.governance_gate import get_gate

    _w(corpus, "decisions/DECISIONS.md", _blk(NS_FIELD, "zqROOTTWINcanary", extra=f"\nDerivedFrom: {S}"))
    sqlite_index.build_index(str(corpus))
    plan = plan_delete(str(corpus), {S})
    assert plan.namespaces()[NS_FIELD] == ["", "shared"], plan.namespaces()
    written = tombstone_closure(get_gate(str(corpus)), plan, "test", "")
    assert written.count(NS_FIELD) == 1 and len(written) == len(set(written)), written
    assert status_in(corpus, "decisions/DECISIONS.md", NS_FIELD) == status_in(corpus, NAMESPACED["zqNSFIELD"][0], NS_FIELD) == "tombstoned"


# --- the walk must read every namespace class: each fault must go red ----------------------


def _without(namespaces: set[str]) -> Any:
    from mind_mem import derivation_corpora

    real = derivation_corpora.corpora

    def kept(workspace: str) -> tuple[Any, ...]:
        return tuple(c for c in real(workspace) if c.namespace == "" or not _matches(c.namespace, namespaces))

    return kept


def _matches(namespace: str, dropped: set[str]) -> bool:
    return namespace in dropped or ("agents/*" in dropped and namespace.startswith("agents/"))


@pytest.mark.parametrize(
    ("dropped", "leaks"),
    [
        (None, "zqNSFIELD"),  # the root corpus only
        ({"shared"}, "zqNSEDGE"),
        ({"agents/*"}, "zqBOBEDGE"),
        ({"projects"}, "zqCUSTFIELD"),
    ],
)
def test_a_walk_that_skips_a_namespace_class_leaves_its_block_served(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, dropped: set[str] | None, leaks: str
) -> None:
    from mind_mem import derivation_corpora

    monkeypatch.setattr(derivation_corpora, "corpora", _without({"shared", "agents/*", "projects"} if dropped is None else dropped))
    erase(corpus)
    assert leaks in served(corpus, "ops") | served(corpus, None), f"the oracle cannot see a walk without {dropped}"

# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""The erase closure walks on after each relation, and reads every DerivedFrom form.

* Mixed chains: a block reached by a ``derived_from`` edge is walked further,
  by the field and by the edge, and so is a block reached by the field. A walk
  that stops after one relation leaks every block past it.
* Value forms: the Markdown parser gives ``DerivedFrom`` as a scalar, a comma
  list (with or without a space), a ``- <id>`` list, a scalar followed by
  ``- <id>`` lines, ids split by spaces, tabs or a continuation line, an inline
  ``[a, b]`` list with or without quotes, and a repeated key (the earlier value
  kept in ``_unparsed``). An erase reaches a block in each form.
"""

from __future__ import annotations

import pytest
from test_derivation_closure import E, S, T, _append, _blk, _chain, _mcp_erase, _status, ws  # noqa: F401
from test_erase_class_and_bounds import _admitted_rows

#: Edge-reached E, then field, edge, field: E <-edge- S, F <-field- E, G <-edge- F, H <-field- G.
EDGE_FIRST = {"IMP-MIX-F": "field:DerivedFrom", "IMP-MIX-G": "edge:derived_from", "IMP-MIX-H": "field:DerivedFrom"}
#: Field-reached D2 (depth 2), then edge, field, edge: J <-edge- D2, K <-field- J, L <-edge- K.
FIELD_FIRST = {"IMP-MIX-J": "edge:derived_from", "IMP-MIX-K": "field:DerivedFrom", "IMP-MIX-L": "edge:derived_from"}

#: ``form name -> (the DerivedFrom lines as written in the file, the ids the parser form names)``.
#: S never comes first, so a reader that keeps only the first id of a form misses it.
FORMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "scalar": (f"DerivedFrom: {S}", (S,)),
    "comma_space": (f"DerivedFrom: {T}, {S}", (T, S)),
    "comma_tight": (f"DerivedFrom: {T},{S}", (T, S)),
    "comma_empty_items": (f"DerivedFrom: {T}, , {S},", (T, S)),
    "dash_list": (f"DerivedFrom:\n- {T}\n- {S}", (T, S)),
    "dash_list_indented": (f"DerivedFrom:\n  - {T}\n  - {S}", (T, S)),
    "scalar_then_dash": (f"DerivedFrom: {T}\n- {S}", (T, S)),
    "dash_item_comma": (f"DerivedFrom:\n- {T},{S}", (T, S)),
    "space": (f"DerivedFrom: {T} {S}", (T, S)),
    "tab": (f"DerivedFrom: {T}\t{S}", (T, S)),
    "continuation": (f"DerivedFrom: {T}\n  {S}", (T, S)),
    "inline_list": (f"DerivedFrom: [{T},{S}]", (T, S)),
    "inline_quoted": (f'DerivedFrom: ["{T}","{S}"]', (T, S)),
    "inline_single_quoted": (f"DerivedFrom: ['{T}','{S}']", (T, S)),
    "repeated_key": (f"DerivedFrom: {S}\nDerivedFrom: {T}", (T, S)),
}


def _form_id(name: str) -> str:
    return f"IMP-FORM-{name.upper().replace('_', '-')}"


def _form_block(name: str) -> str:
    lines, _ = FORMS[name]
    return f"[{_form_id(name)}]\nType: Decision\nDate: 2026-01-01\nStatement: form {name}\n{lines}\nStatus: active\n\n"


def _add_mixed_chains(ws: str) -> None:
    from mind_mem.block_lineage import add_block_edge

    text = _blk("IMP-MIX-F", "field after edge", f"\nDerivedFrom: {E}") + _blk("IMP-MIX-G", "edge after field")
    text += _blk("IMP-MIX-H", "field after edge", "\nDerivedFrom: IMP-MIX-G") + _blk("IMP-MIX-J", "edge after field")
    text += _blk("IMP-MIX-K", "field after edge", "\nDerivedFrom: IMP-MIX-J") + _blk("IMP-MIX-L", "edge after field")
    _append(ws, "memory/IMPORTED.md", text)
    for derived, source in (("IMP-MIX-G", "IMP-MIX-F"), ("IMP-MIX-J", "IMP-D6-D2"), ("IMP-MIX-L", "IMP-MIX-K")):
        add_block_edge(ws, derived, source, "derived_from")


# --- mixed chains ---------------------------------------------------------------------------


def test_the_closure_walks_on_after_an_edge_and_after_a_field(ws: str) -> None:
    from mind_mem.derivation_closure import derivation_closure
    from mind_mem.storage import get_block_store

    _add_mixed_chains(ws)
    reached = derivation_closure(ws, {S}, get_block_store(ws).get_all())
    assert {bid: reached.get(bid) for bid in EDGE_FIRST} == EDGE_FIRST, "the walk stopped after an edge-reached block"
    assert {bid: reached.get(bid) for bid in FIELD_FIRST} == FIELD_FIRST, "the walk stopped after a field-reached block"


def test_a_door_erase_tombstones_both_mixed_chains_to_the_end(ws: str) -> None:
    _add_mixed_chains(ws)
    chained = (*EDGE_FIRST, *FIELD_FIRST)
    assert all(_status(ws, bid) == "active" for bid in chained), "positive control: the chain blocks exist and are served"
    start = len(_chain(ws))
    assert _mcp_erase(ws)["status"] == "deleted"
    assert {bid: _status(ws, bid) for bid in chained} == dict.fromkeys(chained, "tombstoned")
    relations = _admitted_rows(ws, start)[0]["closure_relations"]
    assert {bid: relations.get(bid) for bid in chained} == {**EDGE_FIRST, **FIELD_FIRST}, "the frozen plan missed a chain block"


# --- DerivedFrom value forms ----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FORMS))
def test_every_parser_form_of_derived_from_names_each_source(name: str) -> None:
    from mind_mem.block_parser import parse_blocks
    from mind_mem.derivation_closure import source_ids_of

    (block,) = parse_blocks(_form_block(name))
    assert sorted(source_ids_of(block)) == sorted(FORMS[name][1]), (name, block.get("DerivedFrom"), block.get("_unparsed"))


def test_padding_and_empty_items_name_no_empty_source() -> None:
    from mind_mem.derivation_closure import source_ids_of

    assert source_ids_of({"DerivedFrom": f"  {S}  "}) == (S,)
    assert source_ids_of({"DerivedFrom": [f" {S} ", "", " "]}) == (S,)
    assert source_ids_of({"DerivedFrom": (T, S, T)}) == (T, S), "a repeated id is named once, first-seen order"
    assert source_ids_of({"DerivedFrom": None}) == () and source_ids_of({}) == ()
    assert source_ids_of({"_unparsed": ["Statement: DerivedFrom: X-1", f"DerivedFrom: {S}"]}) == (S,)


def test_a_door_erase_tombstones_a_block_in_every_form(ws: str) -> None:
    _append(ws, "memory/IMPORTED.md", "".join(_form_block(name) for name in sorted(FORMS)))
    ids = [_form_id(name) for name in sorted(FORMS)]
    assert all(_status(ws, bid) == "active" for bid in ids), "positive control: every form block exists and is served"
    assert _mcp_erase(ws)["status"] == "deleted"
    assert {bid: _status(ws, bid) for bid in ids} == dict.fromkeys(ids, "tombstoned")
    assert _status(ws, T) == "active"

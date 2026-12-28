"""An ontology with a wrong form is refused with its place, and the active one stays."""

from __future__ import annotations

import json

import pytest

from mind_mem.ontology import Ontology, software_engineering_ontology

PERSON = {"name": "PERSON", "required": ["name"]}


def _spec(**parts) -> dict:
    return {"version": "v1", "types": {"PERSON": PERSON}, **parts}


@pytest.mark.parametrize(
    ("spec", "words"),
    [
        (_spec(types={}), "at least one entity type"),
        ({"version": "v1"}, "at least one entity type"),
        (_spec(types=[]), "types must be an object"),
        (_spec(types={"PERSON": "x"}), "types.PERSON must be an object"),
        (_spec(type={}), "unknown keys ['type']"),
        (_spec(types={"PERSON": {**PERSON, "requires": []}}), "unknown keys ['requires']"),
        (_spec(types={"PERSON": {"name": "PERSON", "required": "name"}}), "types.PERSON.required must be a list"),
        (_spec(types={"PERSON": {**PERSON, "property_types": {"name": "text"}}}), "property_types.name must be one of"),
        (_spec(types={"A": {"name": "A", "parent": "B"}, "B": {"name": "B", "parent": "A"}}), "its own ancestor"),
        (_spec(predicates={"owned_by": {"domain": "PERSON"}}), "predicates.owned_by.domain must be a list"),
        (_spec(predicates={"owned_by": {"max_object": 1}}), "unknown keys ['max_object']"),
        (_spec(predicates={"owned_by": {"range": ["PERSONS"]}}), "unknown types ['PERSONS']"),
        (_spec(predicates={"owned_by": {"predicate": "part_of"}}), "does not match"),
        (_spec(version=1), "version must be a text"),
    ],
)
def test_a_wrong_form_is_refused_with_its_place(spec: dict, words: str) -> None:
    with pytest.raises(ValueError) as refused:
        Ontology.from_dict(spec)
    assert words in str(refused.value)


def test_a_right_form_is_read_and_written_the_same() -> None:
    spec = _spec(predicates={"owned_by": {"predicate": "owned_by", "domain": [], "range": ["PERSON"]}})
    built = Ontology.from_dict(spec)
    assert built.predicates["owned_by"].range == {"PERSON"}
    assert Ontology.from_dict(built.to_dict()) == built
    own = software_engineering_ontology()
    assert Ontology.from_dict(own.to_dict()) == own


def test_the_tool_refuses_an_empty_one_and_keeps_the_active_one(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import _helpers
    from mind_mem.mcp.tools.ontology import ontology_load

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(_helpers, "_ONTOLOGY_REGISTRY", None)
    (tmp_path / "decisions").mkdir()
    active = _helpers._ontology_registry().active().version
    with use_workspace(str(tmp_path)):
        for types in ("{}", "[]"):
            reply = json.loads(ontology_load(f'{{"version": "v2", "types": {types}}}', make_active=True))
            assert reply["error"].startswith("invalid ontology: types")
        reply = json.loads(ontology_load(json.dumps(_spec(predicates={"part_off": {}})), make_active=True))
        assert "predicates.part_off is no relation" in reply["error"]
    assert _helpers._ontology_registry().active().version == active


@pytest.mark.parametrize(("name", "bound"), [("since", "yesterday"), ("until", "01.02.2026"), ("since", "2026-1-2")])
def test_a_recall_refuses_a_bound_that_is_no_date(tmp_path, name: str, bound: str) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.public import recall

    (tmp_path / "decisions").mkdir()
    with use_workspace(str(tmp_path)):
        assert json.loads(recall("anything", **{name: bound}))["error"] == f"{name} must be a date as YYYY-MM-DD"


@pytest.mark.parametrize("bound", ["2026", "2026-01", "2026-01-02", "2026-01-02T10:00:00Z", "2026-01-02 10:00", "", None])
def test_a_date_in_each_written_form_passes(bound) -> None:
    from mind_mem.recall_conditions import check_filters

    check_filters(bound, bound)


FILTERS = [
    ({"since": "2026-13-45"}, "since must be a date"),
    ({"until": "2026-02-30"}, "until must be a date"),
    ({"lifecycle": "durabel"}, "lifecycle must be one of durable, ephemeral, generated"),
]


@pytest.mark.parametrize(("wrong", "words"), FILTERS)
@pytest.mark.parametrize("door", ["library", "index", "hybrid", "tool"])
def test_each_door_refuses_a_filter_that_no_block_can_meet(tmp_path, door: str, wrong: dict, words: str) -> None:
    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.public import recall as tool
    from mind_mem.recall import recall
    from mind_mem.sqlite_index import query_index

    ws = str(tmp_path)
    (tmp_path / "decisions").mkdir()
    if door == "tool":
        with use_workspace(ws):
            assert words in json.loads(tool("anything", **wrong))["error"]
        return
    doors = {"library": lambda: recall(ws, "anything", **wrong), "index": lambda: query_index(ws, "anything", **wrong)}
    doors["hybrid"] = lambda: HybridBackend({}).search("anything", ws, **wrong)
    with pytest.raises(ValueError, match=words):
        doors[door]()


def test_the_command_refuses_a_bound_that_is_no_date(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli

    monkeypatch.setattr(mm_cli, "_workspace", lambda: str(tmp_path))
    args = mm_cli.build_parser().parse_args(["recall", "anything", "--since", "yesterday"])
    assert args.func(args) == 2 and "since must be a date" in capsys.readouterr().err

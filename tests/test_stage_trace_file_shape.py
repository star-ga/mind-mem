"""Stage trace: a file of the wrong shape, or with stored lists that disagree, is unverified.

A trace file that parses as JSON can still hold a query, stage, probe or
header of the wrong type, a count that its stored list does not bear out, or
an edited stored list of a truncated stage, which only the document hash
covers. Each exits 2 with a reason, never a crash: exit 1 means a difference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest
from _stage_trace_fixture import diff, make, trace

from mind_mem import stage_trace
from mind_mem.stage_trace import STORED_CAP, encode_stage

pytestmark = pytest.mark.timeout(240)


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("fx")
    ws, queries = make(root / "fx")
    return trace(ws, queries, root / "a.json")


def _copy(doc: dict) -> dict:
    return json.loads(json.dumps(doc))


def _write(doc: dict, path: Path, *, reseal: bool = True) -> Path:
    if reseal:
        doc["file_sha256"] = stage_trace.file_sha256(doc)
        doc["document_sha256"] = stage_trace.document_sha256(doc)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _with_long_fuse(doc: dict) -> dict:
    ids = [f"D-20260101-{n:03d}" for n in range(STORED_CAP + 1)]
    for q in doc["queries"]:
        q["stages"] = [encode_stage("fuse", ids, [n / 7 for n in range(len(ids))])[0] if e["stage"] == "fuse" else e for e in q["stages"]]
    return doc


@pytest.mark.parametrize("edit", ["score", "id"])
def test_an_edited_stored_list_of_a_truncated_stage_exits_2(traced: dict, tmp_path: Path, edit: str) -> None:
    base = _with_long_fuse(_copy(traced))
    a = _write(_copy(base), tmp_path / "a.json")
    b_doc = json.loads(_write(_copy(base), tmp_path / "b.json").read_text(encoding="utf-8"))
    fuse = next(e for e in b_doc["queries"][0]["stages"] if e["stage"] == "fuse")
    assert fuse["truncated"] and fuse["count"] == STORED_CAP + 1
    if edit == "score":
        fuse["scores"][3] = "3ff0000000000000"
    else:
        fuse["ids"][3] = "D-20991231-999"
    code, lines = diff(a, _write(b_doc, tmp_path / "b.json", reseal=False))
    assert code == 2 and "B fails its document_sha256" in lines[0], lines


SHAPES: dict[str, Callable[[dict], Any]] = {
    "query-int": lambda d: d["queries"].__setitem__(0, 7),
    "stage-int": lambda d: d["queries"][0]["stages"].__setitem__(0, 7),
    "stages-not-list": lambda d: d["queries"][0].__setitem__("stages", "x"),
    "versions-list": lambda d: d.__setitem__("versions", ["python"]),
    "inputs-list": lambda d: d.__setitem__("inputs", ["x"]),
    "probes-not-list": lambda d: d.__setitem__("probes", {"x": 1}),
    "probe-int": lambda d: d["probes"].__setitem__(0, 7),
    "ids-not-list": lambda d: d["queries"][0]["stages"][1].__setitem__("ids", "D-1"),
    "id-not-text": lambda d: d["queries"][0]["stages"][1]["ids"].__setitem__(0, 5),
    "count-negative": lambda d: d["queries"][0]["stages"][1].__setitem__("count", -2),
    "count-too-large": lambda d: d["queries"][0]["stages"][1].__setitem__("count", 999),
    "count-is-text": lambda d: d["queries"][0]["stages"][1].__setitem__("count", "2"),
    "scores-other-length": lambda d: d["queries"][0]["stages"][1]["scores"].append("3ff0000000000000"),
    "truncated-not-bool": lambda d: d["queries"][0]["stages"][1].__setitem__("truncated", "no"),
    "stage-name-unknown": lambda d: d["queries"][0]["stages"][1].__setitem__("stage", "retrieve.other"),
    "probe-count-wrong": lambda d: d["probes"][0].__setitem__("count", d["probes"][0]["count"] + 1),
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_file_of_the_wrong_shape_exits_2_with_a_reason(traced: dict, tmp_path: Path, shape: str) -> None:
    doc = _copy(traced)
    assert doc["queries"][0]["stages"][1]["count"] > 0
    SHAPES[shape](doc)
    try:  # a forger reseals; a reseal that cannot run on the shape leaves the old hashes
        doc["file_sha256"] = stage_trace.file_sha256(doc)
        doc["document_sha256"] = stage_trace.document_sha256(doc)
    except (TypeError, AttributeError, KeyError):
        pass
    code, lines = diff(_write(_copy(traced), tmp_path / "a.json"), _write(doc, tmp_path / "b.json", reseal=False))
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


def test_a_truncated_stage_must_hold_the_cap_and_count_past_it(traced: dict, tmp_path: Path) -> None:
    doc = _with_long_fuse(_copy(traced))
    fuse = next(e for e in doc["queries"][0]["stages"] if e["stage"] == "fuse")
    fuse["count"] = STORED_CAP
    code, lines = diff(_write(_with_long_fuse(_copy(traced)), tmp_path / "a.json"), _write(doc, tmp_path / "b.json"))
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


def test_a_float_and_its_text_are_two_field_values() -> None:
    assert stage_trace._field(3.45) != stage_trace._field("3.45")

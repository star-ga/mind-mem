"""Stage trace: the whole file is checked against one schema before any field is used.

Each field of the document, the inputs, a query, a stage and a probe is
required and typed, and the counts must agree with what is stored. A file
that breaks any of it exits 2 with a reason, never a crash: exit 1 means a
difference. The table here names every field and a wrong value for it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


def _reseal(doc: dict) -> None:
    try:  # a forger reseals; a reseal that cannot run on the shape leaves the old hashes
        doc["file_sha256"] = stage_trace.file_sha256(doc)
        doc["document_sha256"] = stage_trace.document_sha256(doc)
    except (TypeError, AttributeError, KeyError, ValueError):
        pass


def _pair(traced: dict, doc: dict, tmp_path: Path) -> tuple[int, list[str]]:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(traced), encoding="utf-8")
    b.write_text(json.dumps(doc), encoding="utf-8")
    return diff(a, b)


def _at(doc: dict, level: str) -> dict:
    return {
        "doc": doc,
        "versions": doc["versions"],
        "inputs": doc["inputs"],
        "query": doc["queries"][0],
        "stage": doc["queries"][0]["stages"][1],
        "probe": doc["probes"][0],
    }[level]


#: (level, field, a wrong value): every field of the schema with a value of a wrong type.
WRONG: list[tuple[str, str, Any]] = [
    ("doc", "schema", 7),
    ("doc", "path", ["reference"]),
    ("doc", "arch", None),
    ("doc", "lexical", 7),
    ("doc", "package_version", 5.0),
    ("doc", "versions", ["python"]),
    ("doc", "inputs", ["x"]),
    ("doc", "queries", {"q": 1}),
    ("doc", "probes", 7),
    ("doc", "probes", None),
    ("doc", "file_sha256", 7),
    ("doc", "document_sha256", 7),
    ("versions", "python", 7),
    ("versions", "numpy", None),
    ("versions", "sqlite", ["3"]),
    ("versions", "libc", 3.0),
    ("inputs", "corpus_sha256", 7),
    ("inputs", "query_set_sha256", ["x"]),
    ("inputs", "config_sha256", 7),
    ("inputs", "scoring_instant", 20261201),
    ("query", "qid", ["x"]),
    ("query", "query_sha256", 7),
    ("query", "status", None),
    ("query", "reason", 7),
    ("query", "lexical", ["fts5"]),
    ("query", "stages", "x"),
    ("stage", "stage", ["fuse"]),
    ("stage", "count", True),
    ("stage", "count", 2.0),
    ("stage", "count", "2"),
    ("stage", "ids", "D-1"),
    ("stage", "ids", [5, 6]),
    ("stage", "scores", [1.0, 2.0]),
    ("stage", "truncated", "no"),
    ("stage", "truncated", 0),
    ("stage", "truncated", 1),
    ("stage", "order_sha256", None),
    ("stage", "score_sha256", 7),
    ("probe", "probe", ["x"]),
    ("probe", "domain", 7),
    ("probe", "count", True),
    ("probe", "bits", "0"),
    ("probe", "sha256", None),
]


@pytest.mark.parametrize(("level", "field", "value"), WRONG, ids=[f"{lv}.{f}={v!r}" for lv, f, v in WRONG])
def test_a_field_of_a_wrong_type_exits_2(traced: dict, tmp_path: Path, level: str, field: str, value: Any) -> None:
    doc = _copy(traced)
    _at(doc, level)[field] = value
    if field not in HASHES:  # a hash field is set after the reseal, or the reseal would overwrite it
        _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


HASHES = ("file_sha256", "document_sha256")
REQUIRED = [(lv, f) for lv, f, _v in WRONG if f != "document_sha256"]


@pytest.mark.parametrize(("level", "field"), sorted(set(REQUIRED)), ids=[f"{lv}.{f}" for lv, f in sorted(set(REQUIRED))])
def test_a_missing_field_exits_2(traced: dict, tmp_path: Path, level: str, field: str) -> None:
    doc = _copy(traced)
    del _at(doc, level)[field]
    if field not in HASHES:
        _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


def _long_fuse(doc: dict, stored: int | None = None) -> dict:
    ids = [f"D-20260101-{n:03d}" for n in range(STORED_CAP + 1)]
    entry = encode_stage("fuse", ids, [n / 7 for n in range(len(ids))])[0]
    if stored is not None:
        entry["ids"], entry["scores"] = entry["ids"][:stored], entry["scores"][:stored]
    q = doc["queries"][0]
    q["stages"] = [entry if e["stage"] == "fuse" else e for e in q["stages"]]
    return doc


@pytest.mark.parametrize("missing", ["order_sha256", "score_sha256"])
def test_a_truncated_stage_without_a_hash_exits_2(traced: dict, tmp_path: Path, missing: str) -> None:
    doc = _long_fuse(_copy(traced))
    del next(e for e in doc["queries"][0]["stages"] if e["stage"] == "fuse")[missing]
    _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


def test_a_count_one_past_the_stored_list_exits_2(traced: dict, tmp_path: Path) -> None:
    doc = _copy(traced)
    stage = doc["queries"][0]["stages"][1]
    stage["count"] += 1
    _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    count = stage["count"]
    expected = f"unverified: B is not a trace file: query 1 stage 2 counts {count} items but stores {count - 1} (truncated False)"
    assert (code, lines[0]) == (2, expected)


def test_a_truncated_stage_that_stores_less_than_the_cap_exits_2(traced: dict, tmp_path: Path) -> None:
    doc = _long_fuse(_copy(traced), stored=STORED_CAP - 1)
    _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and f"counts {STORED_CAP + 1} items but stores {STORED_CAP - 1}" in lines[0], lines


@pytest.mark.parametrize(("ids", "count"), [(["D-20260101-001"], True), ([], False)])
def test_a_true_or_false_count_exits_2(traced: dict, tmp_path: Path, ids: list[str], count: bool) -> None:
    doc = _copy(traced)
    doc["queries"][0]["stages"][1] = {**encode_stage("retrieve.bm25", ids, [1.0] * len(ids))[0], "count": count}
    _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


#: A wrong value at a later position: the schema checks every query, stage and probe.
POSITIONS: list[tuple[str, Any]] = [
    ("query 2", lambda doc: doc["queries"][1].__setitem__("qid", ["x"])),
    ("query 10", lambda doc: doc["queries"][9]["stages"][1].__setitem__("count", doc["queries"][9]["stages"][1]["count"] + 1)),
    ("stage 7", lambda doc: doc["queries"][0]["stages"][6].__setitem__("count", doc["queries"][0]["stages"][6]["count"] + 1)),
    ("stage 8", lambda doc: doc["queries"][0]["stages"][7].__setitem__("stage", ["final"])),
    ("probe 2", lambda doc: doc["probes"].append({**doc["probes"][0], "probe": ["x"]})),
]


@pytest.mark.parametrize(("where", "edit"), POSITIONS, ids=[w for w, _e in POSITIONS])
def test_a_wrong_value_at_a_later_position_exits_2(traced: dict, tmp_path: Path, where: str, edit: Any) -> None:
    doc = _copy(traced)
    edit(doc)
    _reseal(doc)
    code, lines = _pair(traced, doc, tmp_path)
    assert code == 2 and lines[0].startswith("unverified: B is not a trace file:"), lines


def _write_pair(traced: dict, tmp_path: Path, text: str) -> tuple[int, list[str]]:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(traced), encoding="utf-8")
    b.write_text(text, encoding="utf-8")
    return diff(a, b)


def test_an_integer_too_long_to_parse_exits_2(traced: dict, tmp_path: Path) -> None:
    text = json.dumps(traced).replace('"count": ', '"count": ' + "9" * 5000 + ', "x": ', 1)
    code, lines = _write_pair(traced, tmp_path, text)
    assert code == 2 and lines[0].startswith("unverified: B is not a readable trace file"), lines


def test_a_nesting_too_deep_exits_2_before_parsing(traced: dict, tmp_path: Path) -> None:
    code, lines = _write_pair(traced, tmp_path, "[" * 200000 + "]" * 200000)
    assert code == 2 and "nesting deeper than" in lines[0], lines


def test_a_file_too_large_exits_2_before_reading(traced: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import stage_trace_schema

    text = json.dumps(traced)
    monkeypatch.setattr(stage_trace_schema, "MAX_FILE_BYTES", len(text.encode("utf-8")) - 1)
    code, lines = _write_pair(traced, tmp_path, text)
    assert code == 2 and "larger than" in lines[0], lines


def test_a_pair_without_the_four_version_keys_exits_2(traced: dict, tmp_path: Path) -> None:
    a, b = _copy(traced), _copy(traced)
    for doc in (a, b):
        doc["versions"] = {}
        _reseal(doc)
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    code, lines = diff(pa, pb)
    assert code == 2 and lines[0].startswith("unverified: A is not a trace file: the versions have no"), lines

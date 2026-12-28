"""Stage trace: what the diff counts, and what the document hash covers.

The diff counts ranked items only: the normalise tokens are not items, so a
pair whose ranked stages all hold nothing is unverified even when tokens
match, and the count takes the larger side of each stage. The document hash
is a line manifest of every field, not a hash of JSON bytes, so a trace
writer in another language needs only that line form; a field outside the
known sets, or a file with no document hash, is refused.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import pytest
from _stage_trace_fixture import diff, make, trace

from mind_mem import stage_trace, stage_trace_diff, stage_trace_run
from mind_mem.stage_trace import encode_stage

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


def _ranked_emptied(doc: dict) -> dict:
    """Every ranked stage set to no items; the normalise tokens kept."""
    for q in doc["queries"]:
        q["stages"] = [e if e["stage"] == "normalise" else encode_stage(e["stage"], [], [])[0] for e in q["stages"]]
    return doc


def test_tokens_alone_are_no_compared_items(traced: dict, tmp_path: Path) -> None:
    doc = _ranked_emptied(_copy(traced))
    assert any(e["stage"] == "normalise" and e["count"] for q in doc["queries"] for e in q["stages"])
    code, lines = diff(_write(doc, tmp_path / "a.json"), _write(_copy(doc), tmp_path / "b.json"))
    assert (code, lines) == (2, ["unverified: zero ranked items compared"])


def test_the_item_count_takes_the_larger_side(traced: dict, tmp_path: Path) -> None:
    empty = _ranked_emptied(_copy(traced))
    for a, b in ((empty, _copy(traced)), (_copy(traced), empty)):
        code, lines = diff(_write(_copy(a), tmp_path / "a.json"), _write(_copy(b), tmp_path / "b.json"))
        assert code == 1 and lines[0].startswith("first difference:"), lines


def test_an_equal_pair_counts_ranked_items_only(traced: dict, tmp_path: Path) -> None:
    code, lines = diff(_write(_copy(traced), tmp_path / "a.json"), _write(_copy(traced), tmp_path / "b.json"))
    ranked = sum(e["count"] for q in traced["queries"] for e in q["stages"] if e["stage"] != "normalise")
    assert code == 0 and lines[0] == f"equal: 10 queries, 80 stages compared, {ranked} ranked items"


def test_a_file_with_no_document_hash_exits_2(traced: dict, tmp_path: Path) -> None:
    a = _write(_copy(traced), tmp_path / "a.json")
    bare = _copy(traced)
    bare["file_sha256"] = stage_trace.file_sha256(bare)
    bare.pop("document_sha256", None)
    code, lines = diff(a, _write(bare, tmp_path / "b.json", reseal=False))
    assert code == 2 and lines == ["unverified: B fails its document_sha256 (a field outside the manifest was changed)"]


def test_the_document_hash_is_the_line_manifest(traced: dict) -> None:
    lines = stage_trace.document_lines(traced)
    assert lines[: len(stage_trace.manifest_lines(traced))] == stage_trace.manifest_lines(traced)
    assert stage_trace.document_sha256(traced) == hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()
    assert traced["document_sha256"] == stage_trace.document_sha256(traced)
    assert not any(line.startswith(("{", "[")) for line in lines)
    assert "header\tarch\ts" + platform.machine() in lines


def test_a_field_value_is_typed_and_escaped() -> None:
    field = stage_trace._field
    assert [field(None), field(True), field(False), field(7), field("7")] == ["n", "b1", "b0", "i7", "s7"]
    assert field("a\tb\nc\\d\re") == "sa\\tb\\nc\\\\d\\re"
    assert stage_trace._fields(["x", "y"]) == "l2\tsx\tsy" and stage_trace._fields(None) == "n" and stage_trace._fields([]) == "l0"


def _edit(doc: dict, where: str) -> None:
    q, e, p = doc["queries"][0], doc["queries"][0]["stages"][1], doc["probes"][0]
    edits = {
        "path": lambda: doc.__setitem__("path", "port"),
        "lexical": lambda: doc.__setitem__("lexical", "scan"),
        "package_version": lambda: doc.__setitem__("package_version", "0.0.0"),
        "versions.libc": lambda: doc["versions"].__setitem__("libc", "forged"),
        "versions.extra": lambda: doc["versions"].__setitem__("extra", "1"),
        "query.query_sha256": lambda: q.__setitem__("query_sha256", "0" * 64),
        "query.lexical": lambda: q.__setitem__("lexical", "forged"),
        "stage.truncated": lambda: e.__setitem__("truncated", not e["truncated"]),
        "probe.domain": lambda: p.__setitem__("domain", "forged"),
        "probe.count": lambda: p.__setitem__("count", p["count"] + 1),
        "probe.sha256": lambda: p.__setitem__("sha256", "0" * 64),
        "probe.name": lambda: p.__setitem__("probe", "probe.forged"),
    }
    edits[where]()


@pytest.mark.parametrize(
    "where",
    sorted(
        [
            "path",
            "lexical",
            "package_version",
            "versions.libc",
            "versions.extra",
            "query.query_sha256",
            "query.lexical",
            "stage.truncated",
            "probe.domain",
            "probe.count",
            "probe.sha256",
            "probe.name",
        ]
    ),
)
def test_every_field_is_under_the_document_hash(traced: dict, where: str) -> None:
    doc = _copy(traced)
    _edit(doc, where)
    assert stage_trace.document_sha256(doc) != traced["document_sha256"]


@pytest.mark.parametrize("level", ["doc", "inputs", "query", "stage", "probe"])
def test_a_field_outside_the_known_sets_is_refused(traced: dict, tmp_path: Path, level: str) -> None:
    doc = _copy(traced)
    holder = {
        "doc": doc,
        "inputs": doc["inputs"],
        "query": doc["queries"][0],
        "stage": doc["queries"][0]["stages"][0],
        "probe": doc["probes"][0],
    }
    holder[level]["note"] = "added"
    code, lines = diff(_write(_copy(traced), tmp_path / "a.json"), _write(doc, tmp_path / "b.json"))
    assert code == 2 and "B has fields outside the document hash" in lines[0] and "note" in lines[0], lines


def test_the_header_records_the_libc_version() -> None:
    expected = "-".join(part for part in platform.libc_ver() if part) or "unknown"
    assert stage_trace_run._versions()["libc"] == expected


def test_bit_differences_count_length_and_a_missing_stage() -> None:
    two, one = encode_stage("fuse", ["a", "b"], [1.0, 2.0])[0], encode_stage("fuse", ["a"], [1.0])[0]
    assert stage_trace_diff._bit_differences(two, one) == 1
    assert stage_trace_diff._bit_differences(two, None) == 2 and stage_trace_diff._bit_differences(None, two) == 2


def test_probe_domains_of_another_length_are_named() -> None:
    a = {"probes": [{"probe": "probe.cosine", "bits": ["0" * 16, "3ff0000000000000"]}]}
    b = {"probes": [{"probe": "probe.cosine", "bits": ["0" * 16]}]}
    assert stage_trace_diff._probe_lines(a, b) == ["probe probe.cosine: domains differ, 2 | 1 items (report only)"]

"""What a trace run reads: a copy of the content, never of a link, and every input outside the workspace.

Each query runs on a copy that holds what each link points to, so a linked
state folder or file is written in the copy and never in the source, and no
query sees the writes of an earlier one. A link that cannot be copied makes
the record unverified with a reason. A retrieval input that the configuration
places outside the workspace is fingerprinted, so an edited external index
shows as differing inputs. Text that is not UTF-8 is unverified, never a
crash. The log probe grows with the corpus and no faster, and the writer
refuses a trace that the reader would refuse for its size.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest
from _stage_trace_fixture import _edit_config, diff, make

from mind_mem import stage_trace_run, stage_trace_schema
from mind_mem.mcp.infra import workspace as workspace_infra
from mind_mem.mcp.tools import recall as recall_tool

pytestmark = pytest.mark.timeout(300)


def _two_queries(ws: str, queries: str, tmp: Path) -> str:
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = doc["queries"][:2]
    path = tmp / "two.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _run(ws: str, queries: str, out: Path) -> dict:
    doc = stage_trace_run.run_trace(ws, queries)
    stage_trace_run.write_trace(doc, str(out))
    return doc


def _ledger_lines_seen(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The served ledger rows that each traced recall finds in its own copy before it runs."""
    seen: list[int] = []
    real = recall_tool.recall

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        ledger = Path(workspace_infra._workspace()) / ".mind-mem-ledger" / "served.jsonl"
        seen.append(len(ledger.read_bytes().splitlines()) if ledger.is_file() else 0)
        return real(*args, **kwargs)

    monkeypatch.setattr(recall_tool, "recall", spy)
    return seen


@pytest.mark.parametrize("linked", ["the ledger folder", "the ledger file"])
def test_a_linked_state_entry_is_written_in_the_copy_never_in_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    ws, queries = make(tmp_path / "fx")
    outside = tmp_path / "outside"
    outside.mkdir()
    if linked == "the ledger folder":
        os.symlink(outside, Path(ws) / ".mind-mem-ledger", target_is_directory=True)
    else:
        (Path(ws) / ".mind-mem-ledger").mkdir()
        (outside / "served.jsonl").write_bytes(b"")
        os.symlink(outside / "served.jsonl", Path(ws) / ".mind-mem-ledger" / "served.jsonl")
    before = {p.name: p.read_bytes() for p in outside.iterdir()}
    seen = _ledger_lines_seen(monkeypatch)
    doc = _run(ws, _two_queries(ws, queries, tmp_path), tmp_path / "a.json")
    assert [q["status"] for q in doc["queries"]] == ["ok", "ok"], doc["queries"]
    assert {p.name: p.read_bytes() for p in outside.iterdir()} == before  # the source is unchanged
    assert seen == [0, 0]  # the second query sees no row of the first


def _unverified_reasons(ws: str, queries: str, tmp: Path) -> tuple[list[str], int]:
    doc = _run(ws, _two_queries(ws, queries, tmp), tmp / "a.json")
    shutil.copyfile(tmp / "a.json", tmp / "b.json")
    code, _lines = diff(tmp / "a.json", tmp / "b.json")
    return [f"{q['status']}: {q['reason']}" for q in doc["queries"]], code


@pytest.mark.parametrize("case", ["dangling", "loop", "pipe"])
def test_a_link_that_cannot_be_copied_makes_the_run_unverified(tmp_path: Path, case: str) -> None:
    ws, queries = make(tmp_path / "fx")
    root = Path(ws)
    if case == "dangling":
        os.symlink(tmp_path / "gone.md", root / "decisions" / "gone.md")
        why = "points nowhere"
    elif case == "loop":
        os.symlink(root / "decisions", root / "decisions" / "again", target_is_directory=True)
        why = "link loop"
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("named pipes are a POSIX feature")
        os.mkfifo(tmp_path / "pipe")
        os.symlink(tmp_path / "pipe", root / "decisions" / "pipe.md")
        why = "not a regular file or a folder"
    reasons, code = _unverified_reasons(ws, queries, tmp_path)
    assert len(reasons) == 2 and all(r.startswith("unverified: ") and why in r for r in reasons), reasons
    assert code == 2


def test_a_valid_non_ascii_qid_passes(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = [dict(doc["queries"][0], qid="q-é-01")]
    path = tmp_path / "q.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _run(ws, str(path), tmp_path / "a.json")
    shutil.copyfile(tmp_path / "a.json", tmp_path / "b.json")
    code, lines = diff(tmp_path / "a.json", tmp_path / "b.json")
    assert code == 0, lines


@pytest.mark.parametrize("where", ["a top field", "a nested value", "a key"])
def test_text_that_is_not_utf8_is_unverified(tmp_path: Path, where: str) -> None:
    ws, queries = make(tmp_path / "fx")
    _run(ws, _two_queries(ws, queries, tmp_path), tmp_path / "a.json")
    text = (tmp_path / "a.json").read_text(encoding="utf-8")
    if where == "a top field":
        bad = text.replace('"arch": "', '"arch": "\\ud800', 1)
    elif where == "a nested value":
        bad = text.replace('"qid": "', '"qid": "\\ud800', 1)
    else:
        bad = text.replace('"inputs": {', '"inputs": {"\\udfff": null, ', 1)
    assert bad != text
    (tmp_path / "b.json").write_text(bad, encoding="utf-8")
    code, lines = diff(tmp_path / "a.json", tmp_path / "b.json")
    assert code == 2 and lines == ["unverified: B is not a trace file: the document holds text that is not UTF-8 (a lone surrogate)"], lines


def test_the_log_probe_grows_with_the_corpus_and_no_faster() -> None:
    small, large = stage_trace_run._probe_log(10), stage_trace_run._probe_log(1000)
    assert (small["count"], large["count"]) == (11, 1001)
    assert "N = 1000" in large["domain"]


def test_a_last_bit_change_in_log_is_still_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = stage_trace_run._probe_log(50)
    real = math.log

    def off_by_one_bit(x: float) -> float:
        value = real(x)
        return math.nextafter(value, math.inf) if x == (50 - 7 + 0.5) / (7 + 0.5) + 1 else value

    monkeypatch.setattr(stage_trace_run.math, "log", off_by_one_bit)
    moved = stage_trace_run._probe_log(50)
    assert plain["sha256"] != moved["sha256"]
    assert sum(1 for a, b in zip(plain["bits"], moved["bits"]) if a != b) == 1


def test_a_large_scan_backed_trace_is_written_and_accepted(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx", "scan")
    extra = "".join(f"\n[D-29{n:06d}]\nStatement: filler note {n}\nStatus: active\nDate: 2026-01-01\n" for n in range(6000))
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as fh:
        fh.write(extra)
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = doc["queries"][:1]
    path = tmp_path / "one.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    trace = _run(ws, str(path), tmp_path / "a.json")
    assert [p["count"] for p in trace["probes"] if p["probe"] == "probe.log"] == [stage_trace_run._block_count(ws) + 1]
    shutil.copyfile(tmp_path / "a.json", tmp_path / "b.json")
    assert diff(tmp_path / "a.json", tmp_path / "b.json")[0] == 0


def test_the_writer_refuses_a_trace_that_the_reader_would_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, queries = make(tmp_path / "fx")
    doc = stage_trace_run.run_trace(ws, _two_queries(ws, queries, tmp_path))
    size = len(stage_trace_run.dumps_trace(doc).encode("utf-8"))
    monkeypatch.setattr(stage_trace_run, "MAX_FILE_BYTES", size - 1)
    with pytest.raises(stage_trace_run.TraceTooLarge, match="trace-diff would refuse it; nothing was written"):
        stage_trace_run.write_trace(doc, str(tmp_path / "a.json"))
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "a.json.tmp").exists()
    monkeypatch.setattr(stage_trace_run, "MAX_FILE_BYTES", size)
    stage_trace_run.write_trace(doc, str(tmp_path / "a.json"))
    assert stage_trace_schema.read_document(str(tmp_path / "a.json"))["schema"] == doc["schema"]


def _external_index(tmp_path: Path) -> tuple[str, str, Path]:
    ws, queries = make(tmp_path / "fx")
    outside = tmp_path / "vectors"
    shutil.move(str(Path(ws) / ".mind-mem-vectors"), str(outside))
    _edit_config(ws, lambda r: r.__setitem__("index_path", str(outside)))
    return ws, _two_queries(ws, queries, tmp_path), outside


def test_an_edited_external_index_shows_as_differing_inputs(tmp_path: Path) -> None:
    ws, queries, outside = _external_index(tmp_path)
    a = _run(ws, queries, tmp_path / "a.json")
    assert [q["status"] for q in a["queries"]] == ["ok", "ok"], a["queries"]
    _run(ws, queries, tmp_path / "same.json")
    assert diff(tmp_path / "a.json", tmp_path / "same.json")[0] == 0
    with open(outside / "index.json", "a", encoding="utf-8") as fh:
        fh.write(" ")  # the same vectors, other bytes
    _run(ws, queries, tmp_path / "b.json")
    code, lines = diff(tmp_path / "a.json", tmp_path / "b.json")
    assert code == 2 and lines == ["unverified: inputs differ: config_sha256"], lines


@pytest.mark.parametrize("edited", ["vectors.db", "vectors.db-wal"])
def test_an_edited_external_sqlite_vec_file_shows_as_differing_inputs(tmp_path: Path, edited: str) -> None:
    ws, queries = make(tmp_path / "fx")
    two = _two_queries(ws, queries, tmp_path)
    (tmp_path / "vectors.db").write_bytes(b"one")
    _edit_config(ws, lambda r: r.__setitem__("sqlite_vec_db", str(tmp_path / "vectors.db")))
    a = _run(ws, two, tmp_path / "a.json")
    assert [q["status"] for q in a["queries"]] == ["ok", "ok"], a["queries"]
    _run(ws, two, tmp_path / "same.json")
    assert diff(tmp_path / "a.json", tmp_path / "same.json")[0] == 0
    (tmp_path / edited).write_bytes(b"two")
    _run(ws, two, tmp_path / "b.json")
    assert diff(tmp_path / "a.json", tmp_path / "b.json") == (2, ["unverified: inputs differ: config_sha256"])


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a file that its reader may not open")
def test_an_external_folder_that_cannot_be_read_is_a_reason_not_a_crash(tmp_path: Path) -> None:
    ws, queries, outside = _external_index(tmp_path)
    (outside / "index.json").chmod(0)
    doc = stage_trace_run.run_trace(ws, queries)
    reasons = {(q["status"], q["reason"]) for q in doc["queries"]}
    assert reasons == {("unverified", "an external retrieval input cannot be read (PermissionError)")}


def test_a_workspace_with_no_external_input_keeps_its_config_fingerprint(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    doc = stage_trace_run.run_trace(ws, _two_queries(ws, queries, tmp_path))
    config = (Path(ws) / "mind-mem.json").read_bytes()
    assert doc["inputs"]["config_sha256"] == stage_trace_run._sha256_bytes(config)


@pytest.mark.parametrize("provider", ["qdrant", "pinecone", "postgres"])
def test_a_remote_vector_store_makes_the_run_unverified(tmp_path: Path, provider: str) -> None:
    ws, queries = make(tmp_path / "fx")
    _edit_config(ws, lambda r: r.__setitem__("provider", provider))
    doc = stage_trace_run.run_trace(ws, _two_queries(ws, queries, tmp_path))
    assert all(q["status"] == "unverified" and provider in q["reason"] for q in doc["queries"]), doc["queries"]


@pytest.mark.skipif(sys.platform == "win32", reason="one platform is enough for the embedder rule")
def test_a_query_with_no_vector_and_a_model_known_by_name_is_unverified(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = [doc["queries"][0], {k: v for k, v in doc["queries"][1].items() if k != "vector"}]
    path = tmp_path / "q.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    trace = stage_trace_run.run_trace(ws, str(path))
    assert trace["queries"][0]["status"] == "ok"
    assert trace["queries"][1]["status"] == "unverified" and "known only by name" in trace["queries"][1]["reason"]


@pytest.mark.skipif(sys.platform != "linux", reason="needs a file system that takes a name that is not UTF-8")
def test_a_file_name_that_is_not_utf8_is_fingerprinted_and_stops_nothing(tmp_path: Path) -> None:
    ws, queries = make(tmp_path)
    before = stage_trace_run.run_trace(ws, _two_queries(ws, queries, tmp_path))["inputs"]["corpus_sha256"]
    with open(os.path.join(os.fsencode(ws), b"a\xff.txt"), "wb") as fh:
        fh.write(b"x")
    after = _run(ws, _two_queries(ws, queries, tmp_path), tmp_path / "out.json")["inputs"]["corpus_sha256"]
    assert after != before

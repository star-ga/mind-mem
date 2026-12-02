# Copyright 2026 STARGA, Inc.
"""P7390: the replay sampler through the served doors (CLI, REST with a bearer key), its two guards, and the OFF bytes.

Golden hashes were taken on BASE ``4fd4c7f0`` (before the lane) from the fixture below with the
flag absent: engine results, MCP ``results`` and the retrieval diagnostics. A changed served
character turns ``test_flag_absent_serves_the_bytes_of_base`` red.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import pytest

from mind_mem import recall_replay as rr
from mind_mem.init_workspace import init

BASE_SHA = "4fd4c7f0"
BASE_RESULTS_SHA = "dc20ac1f8853c2cb91bde12fe690c3aad9231e226188099affd06f59048ecd25"
BASE_DIAGNOSTICS_SHA = "6ae5931775b0bac888714ecbde64b97b0b8976d097de293eb5f73689dc0784df"
FLAG_ON = {"recall": {"replay_sample": {"enabled": True}}}


def _quartz_workspace(tmp_path: Path, config: dict) -> str:
    (tmp_path / "decisions").mkdir()
    text = "".join(f"[D-20260101-{n:03d}]\nDate: 2026-01-01\nStatus: active\nStatement: quartz widget item {n}\n\n" for n in range(1, 15))
    (tmp_path / "decisions" / "DECISIONS.md").write_text(text, encoding="utf-8")
    (tmp_path / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    return str(tmp_path)


def _rows(ws: str) -> list[dict]:
    with open(rr.sample_path(ws), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- engine door, through the CLI ---------------------------------------------------------------


def test_cli_recall_is_sampled_and_replays_to_overlap_one(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli

    ws = _quartz_workspace(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    assert mm_cli.main(["recall", "quartz widget"]) == 0
    capsys.readouterr()
    assert [r["entry"] for r in _rows(ws)] == ["engine"]
    assert mm_cli.main(["recall-replay"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok" and report["verified"] == 1 and report["overlap_at_k"] == 1.0
    assert len(_rows(ws)) == 1  # the replay owns its rerun: it records no sample of its own


def test_cli_recall_with_flag_off_writes_no_sample(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli

    ws = _quartz_workspace(tmp_path, {})
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    assert mm_cli.main(["recall", "quartz widget"]) == 0
    assert not os.path.exists(rr.sample_path(ws))


def test_a_filtered_engine_recall_is_never_sampled_for_an_unfiltered_replay(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _quartz_workspace(tmp_path, FLAG_ON)
    recall(ws, "quartz widget", since="2026-02-01", until=None)  # a value that differs from the default
    recall(ws, "quartz widget", active_only=True)
    assert [r.get("dropped") for r in _rows(ws)] == [rr.NOT_PLAIN, rr.NOT_PLAIN]  # counted, with no served ids to compare
    assert all("served" not in r for r in _rows(ws))
    recall(ws, "quartz widget", active_only=False, since=None, until=None)  # same values as the defaults: plain
    assert [r["entry"] for r in _rows(ws)][2:] == ["engine"] and "served" in _rows(ws)[2]


def test_plain_call_compares_values_not_names() -> None:
    import inspect

    def engine(workspace, query, limit=10, active_only=False, *, since=None):  # noqa: ANN001
        return None

    sig = inspect.signature(engine)
    free = frozenset({"workspace", "query", "limit"})
    assert rr._plain_call(sig, free, ("w", "q"), {"active_only": False, "since": None}) is not None
    assert rr._plain_call(sig, free, ("w", "q"), {"since": "2026-01-01"}) is None
    assert rr._plain_call(sig, free, ("w", "q", 5, True), {}) is None
    assert rr._plain_call(sig, free, (), {}) is None  # does not bind


# --- authenticated door: REST with a bearer key -----------------------------------------------

fastapi = pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from mind_mem.api import rest  # noqa: E402
from mind_mem.api.api_keys import APIKeyStore  # noqa: E402

QUERY = "frost telemetry rollout"


def _block(block_id: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: {QUERY} {block_id}\nStatus: active\n\n"


@pytest.fixture
def scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "ws"
    init(str(root))
    for prefix, tag in (("", "ROOT"), ("shared/", "SHARED")):
        target = root / (prefix + "decisions/DECISIONS.md")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write("".join(_block(f"D-{tag}-{n:02d}") for n in range(12)))
    cfg = json.loads((root / "mind-mem.json").read_text(encoding="utf-8"))
    cfg["recall"]["replay_sample"] = {"enabled": True}
    (root / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    acl = {"default_policy": "deny", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}
    (root / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST"):
        monkeypatch.delenv(name, raising=False)
    db = str(tmp_path / "keys.db")
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", db)
    key = APIKeyStore(db).create("eve", ["user"])
    with TestClient(rest.create_app(str(root)), raise_server_exceptions=False) as client:
        yield str(root), client, {"Authorization": f"Bearer {key}"}


def test_rest_recall_with_an_agent_id_is_one_scoped_row_replayed_in_scope(scoped, monkeypatch) -> None:
    ws, client, headers = scoped
    served = client.post("/v1/recall", headers=headers, json={"query": QUERY, "limit": 20})
    assert served.status_code == 200
    ids = {r["_id"] for r in served.json()["results"]}
    assert ids and all(i.startswith("D-SHARED-") for i in ids)  # control: eve is scoped to shared
    rows = _rows(ws)
    assert len(rows) == 1  # REST calls the MCP tool, which calls the engine: still one row
    assert rows[0]["entry"] == "mcp" and rows[0]["agent_id"] == "eve"
    assert rows[0]["namespaces"] == ["shared"] and rows[0]["scope_bound"] is True
    replayed: list[list[str]] = []

    def spy(workspace: str, row: dict, blocks):
        out = rr.exact_pipeline_rank(workspace, row, blocks)
        replayed.append(out)
        return out

    report = rr.replay_samples(ws, exact_rank=spy)
    assert report["status"] == "ok" and report["verified"] == 1 and report["overlap_at_k"] == 1.0
    assert replayed and all(i.startswith("D-SHARED-") for i in replayed[0])  # no block outside the namespace
    # positive control: the same pipeline without a scope does reach the root blocks
    from mind_mem.recall import recall

    assert any(r["_id"].startswith("D-ROOT-") for r in recall(ws, QUERY, limit=20, scoring_instant=date(2026, 1, 1)))


def test_the_scoped_corpus_holds_only_the_files_the_agent_may_read(scoped) -> None:
    from mind_mem.recall_replay_scope import load_scoped_blocks

    ws, _client, _headers = scoped
    eve = {b["_id"] for b in load_scoped_blocks(ws, "eve") or []}
    assert eve and all(i.startswith("D-SHARED-") for i in eve)
    assert {b["_id"] for b in rr.load_workspace_blocks(ws)} >= {f"D-ROOT-{n:02d}" for n in range(12)}  # control: root blocks exist


def test_a_scope_that_cannot_be_rebuilt_is_counted_unverified_never_replayed_workspace_wide(scoped) -> None:
    ws, client, headers = scoped
    client.post("/v1/recall", headers=headers, json={"query": QUERY, "limit": 20})
    cfg = json.loads(Path(ws, "mind-mem.json").read_text(encoding="utf-8"))
    cfg["recall"]["namespace_properties"] = {"customns": {"reachability": "searchable", "floor": "none"}}
    Path(ws, "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    from mind_mem import recall_replay_scope as scope

    assert scope._declares_custom_namespaces(ws)  # control: the declaration is seen
    report = rr.replay_samples(ws)
    assert report["status"] == "unverified" and report["verified"] == 0
    assert report["unverified_reasons"] == {"scope_not_bound": 1} and report["recalls"] == 1


def test_a_row_with_an_invalid_agent_id_is_recorded_unbound_and_counted(tmp_path) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    rr.record_sample(ws, "quartz widget", 10, ["D-20260101-001"], agent_id="../etc")
    row = _rows(ws)[0]
    assert row["scope_bound"] is False and row["corpus_digest"] == ""
    report = rr.replay_samples(ws)
    assert report["unverified_reasons"] == {"scope_not_bound": 1} and "overlap_at_k" not in report


def test_mcp_recall_by_an_authenticated_agent_is_scoped_not_workspace_wide(scoped, monkeypatch) -> None:
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.tools.recall import _recall_impl

    ws, _client, _headers = scoped
    with bind_current_agent("eve"):
        _recall_impl(query=QUERY, limit=20)
    assert [r["agent_id"] for r in _rows(ws)] == ["eve"]  # an unbound row would replay workspace-wide


# --- OFF: the flag absent serves the bytes of base ----------------------------------------------


def test_flag_absent_serves_the_bytes_of_base(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl
    from mind_mem.recall import recall
    from mind_mem.recall_replay_store import diagnostics_with_replay

    ws = _quartz_workspace(tmp_path, {})
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    engine = json.dumps(recall(ws, "quartz widget", scoring_instant=date(2026, 1, 1)), sort_keys=True, default=str)
    envelope = json.loads(_recall_impl(query="quartz widget", limit=10, scoring_instant="2026-01-01"))
    assert _sha(engine) == BASE_RESULTS_SHA, f"engine results differ from base {BASE_SHA}"
    assert _sha(json.dumps(envelope["results"], sort_keys=True, default=str)) == BASE_RESULTS_SHA
    assert sorted(set(envelope) - {"attestation"}) == [
        "_schema_version",
        "backend",
        "count",
        "query",
        "query_id",
        "results",
        "scoring_instant",
    ]
    assert _sha(json.dumps(diagnostics_with_replay(ws, last_n=20), sort_keys=True, default=str)) == BASE_DIAGNOSTICS_SHA
    assert not os.path.exists(rr.sample_path(ws))

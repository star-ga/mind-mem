# Copyright 2026 STARGA, Inc.
"""P7390: the scope path guard, a pinned scoring instant, counted non-plain recalls, and a free OFF path."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem import recall_replay as rr
from mind_mem.init_workspace import init

FLAG_ON = {"recall": {"replay_sample": {"enabled": True}}}


def _quartz(tmp_path: Path, config: dict | None) -> str:
    (tmp_path / "decisions").mkdir(exist_ok=True)
    text = "".join(f"[D-20260101-{n:03d}]\nDate: 2026-01-01\nStatus: active\nStatement: quartz widget item {n}\n\n" for n in range(1, 15))
    (tmp_path / "decisions" / "DECISIONS.md").write_text(text, encoding="utf-8")
    if config is not None:
        (tmp_path / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    return str(tmp_path)


def _rows(ws: str) -> list[dict]:
    with open(rr.sample_path(ws), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _block(block_id: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: frost telemetry {block_id}\nStatus: active\n\n"


# --- the realpath ACL guard of the scoped loader ---------------------------------------------------


def _scoped_ws(root: Path, link_to: str) -> str:
    init(str(root))
    with (root / "decisions" / "DECISIONS.md").open("a", encoding="utf-8") as handle:
        handle.write("".join(_block(f"D-ROOT-{n:02d}") for n in range(3)))
    (root / "shared" / "decisions").mkdir(parents=True, exist_ok=True)
    os.symlink(link_to, root / "shared" / "decisions" / "DECISIONS.md")
    acl = {"default_policy": "deny", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}
    (root / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    return str(root)


def test_a_symlink_from_a_readable_folder_to_an_unreadable_root_file_adds_no_block(tmp_path) -> None:
    from mind_mem.recall_replay_scope import load_scoped_blocks

    ws = _scoped_ws(tmp_path / "ws", str(tmp_path / "ws" / "decisions" / "DECISIONS.md"))
    assert {b["_id"] for b in rr.load_workspace_blocks(ws)} >= {"D-ROOT-00", "D-ROOT-01", "D-ROOT-02"}  # control: they exist
    assert load_scoped_blocks(ws, "eve") == []  # eve may read shared only: the link target is root content


def test_a_symlink_that_leaves_the_workspace_adds_no_block(tmp_path) -> None:
    from mind_mem.recall_replay_scope import load_scoped_blocks

    outside = tmp_path / "outside.md"
    outside.write_text("".join(_block(f"D-OUT-{n:02d}") for n in range(3)), encoding="utf-8")
    ws = _scoped_ws(tmp_path / "ws", str(outside))
    assert load_scoped_blocks(ws, "eve") == []


# --- a pinned scoring instant stays comparable ---------------------------------------------------


def test_mcp_recall_with_a_pinned_scoring_instant_is_one_row_and_replays_exactly(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _quartz(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _recall_impl(query="quartz widget", limit=10, scoring_instant="2026-01-01")
    rows = _rows(ws)
    assert len(rows) == 1 and rows[0]["entry"] == "mcp" and rows[0]["scoring_instant"] == "2026-01-01"
    report = rr.replay_samples(ws)
    assert report["status"] == "ok" and report["verified"] == 1 and report["overlap_at_k"] == 1.0


# --- a sampled recall that is not plain is counted, never silently dropped -------------------------


def test_a_filtered_engine_recall_is_counted_without_its_query(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _quartz(tmp_path, FLAG_ON)
    recall(ws, "quartz widget", active_only=True)
    assert _rows(ws) == [{"dropped": rr.NOT_PLAIN, "entry": "engine"}]  # one row, no query text
    report = rr.replay_samples(ws)
    assert report["recalls"] == 1 and report["unverified"] == 1 and report["verified"] == 0
    assert report["unverified_reasons"] == {rr.NOT_PLAIN: 1} and "overlap_at_k" not in report


def test_a_filtered_mcp_recall_is_counted_beside_a_plain_one(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _quartz(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _recall_impl(query="quartz widget", limit=10, since="2026-02-01")
    _recall_impl(query="quartz widget", limit=10)
    assert [r.get("dropped") for r in _rows(ws)] == [rr.NOT_PLAIN, None]
    report = rr.replay_samples(ws)
    assert (report["recalls"], report["verified"], report["unverified"]) == (2, 1, 1)
    assert report["unverified_reasons"] == {rr.NOT_PLAIN: 1} and report["overlap_at_k"] == 1.0


# --- the OFF path is silent and free -----------------------------------------------------------


@pytest.mark.parametrize("config", [None, {}, {"recall": {"provider": "local"}}])
def test_the_off_path_never_parses_the_config(tmp_path, monkeypatch, config) -> None:
    import mind_mem.mcp.infra.config as cfg

    ws = _quartz(tmp_path, config)
    calls: list[str] = []

    def counting(path: str) -> dict:
        calls.append(path)
        return {}

    monkeypatch.setattr(cfg, "_load_config", counting)
    # Called outside record_engine_serve: that hook swallows every exception, so a raising stub could not fail it.
    assert rr._sampling_rate(ws) == 0.0
    assert rr.record_engine_serve(ws, "quartz widget", (), {}, ["R"]) == ["R"]
    assert calls == []
    assert not os.path.exists(rr.sample_path(ws))


def test_a_config_that_names_the_sampler_is_parsed(tmp_path, monkeypatch) -> None:
    import mind_mem.mcp.infra.config as cfg

    ws = _quartz(tmp_path, FLAG_ON)  # positive control: the counter above does see a parse
    calls: list[str] = []
    monkeypatch.setattr(cfg, "_load_config", lambda path: calls.append(path) or FLAG_ON)
    assert rr._sampling_rate(ws) == 1.0
    assert calls == [ws]


def _decode_warnings(monkeypatch) -> list[str]:
    """Record the config loader's warnings. Its handler binds sys.stderr at creation, so caplog and capfd miss it."""
    import mind_mem.mcp.infra.config as cfg

    events: list[str] = []
    monkeypatch.setattr(cfg._log, "warning", lambda event, **_kw: events.append(event))
    return events


def test_the_off_path_logs_nothing_on_a_malformed_config(tmp_path, monkeypatch) -> None:
    ws = _quartz(tmp_path, None)
    (tmp_path / "mind-mem.json").write_text("{bad json", encoding="utf-8")
    events = _decode_warnings(monkeypatch)
    for _ in range(3):
        rr.record_engine_serve(ws, "quartz widget", (), {}, [])
    assert events == []


def test_a_malformed_config_that_names_the_sampler_does_log(tmp_path, monkeypatch) -> None:
    ws = _quartz(tmp_path, None)  # positive control: the recorder does see the decode warning
    (tmp_path / "mind-mem.json").write_text('{bad json "replay_sample"', encoding="utf-8")
    events = _decode_warnings(monkeypatch)
    rr.record_engine_serve(ws, "quartz widget", (), {}, [])
    assert events == ["config_json_decode_error"]


def test_the_scan_still_finds_the_key_so_the_flag_turns_sampling_on(tmp_path) -> None:
    ws = _quartz(tmp_path, FLAG_ON)  # positive control for the byte scan
    assert rr._config_names_sampler(ws) is True
    assert rr.record_engine_serve(ws, "quartz widget", (), {}, [{"_id": "D-20260101-001"}])
    assert len(_rows(ws)) == 1

# Copyright 2026 STARGA, Inc.
"""Entity ingest names each scanned file from the workspace root, and parses each text one time.

Admission binds a block to its live row by the path of its file. The scan gave the bare name ``SIGNALS.md`` (or the
name of the daily log), so with the content lifecycle policy of ``docs/content-lifecycle.md`` on, every block was
withheld and nothing was mined. Each new entity also parsed the whole text again to find its source blocks.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from mind_mem import block_parser, entity_ingest
from mind_mem.derivation_sources import admitted_text, block_text, workspace_path
from mind_mem.init_workspace import init

POLICY = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 7}}}
TEXT = "[SIG-20260101-001]\nDate: 2026-01-01\nStatus: active\nExcerpt: we moved to https://github.com/star-ga/foozle last week\n\n"


def _ws(tmp_path: Path, policy: bool = True) -> str:
    root = str(tmp_path / "ws")
    init(root)
    config = Path(root, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    if policy:
        data.setdefault("recall", {})["validity_gate"] = POLICY
    config.write_text(json.dumps(data), encoding="utf-8")
    Path(root, "intelligence", "SIGNALS.md").write_text(TEXT, encoding="utf-8")
    return root


def _scan(ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str) -> str:
    monkeypatch.setattr(sys, "argv", ["entity_ingest", ws, "--dry-run", *args])
    entity_ingest.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("policy", [False, True], ids=["no-policy", "policy"])
def test_an_admitted_signal_is_mined(tmp_path: Path, monkeypatch: Any, capsys: Any, policy: bool) -> None:
    from mind_mem.content_lifecycle import workspace_policy

    ws = _ws(tmp_path, policy)
    assert (workspace_policy(ws) is not None) is policy, "positive control: the policy is live"
    assert "foozle" in _scan(ws, monkeypatch, capsys)


def test_an_admitted_daily_log_block_is_mined(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    ws = _ws(tmp_path)
    log = Path(ws, "memory", f"{date.today().isoformat()}.md")
    log.write_text(TEXT.replace("foozle", "daylog").replace("SIG-20260101-001", "SIG-20260101-009"), encoding="utf-8")
    assert "daylog" in _scan(ws, monkeypatch, capsys)


@pytest.mark.parametrize("form", ["relative", "absolute"])
def test_a_named_source_inside_the_workspace_is_mined(tmp_path: Path, monkeypatch: Any, capsys: Any, form: str) -> None:
    ws = _ws(tmp_path)
    monkeypatch.chdir(ws)
    source = "intelligence/SIGNALS.md" if form == "relative" else str(Path(ws, "intelligence", "SIGNALS.md"))
    assert "foozle" in _scan(ws, monkeypatch, capsys, "--source", source)


def test_a_credential_block_of_a_named_source_is_read_with_its_live_status(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    ws = _ws(tmp_path)
    monkeypatch.chdir(ws)
    path = Path(ws, "intelligence", "SIGNALS.md")
    path.write_text(TEXT.replace("Status: active\n", "Status: active\nContentCategory: credential\n"), encoding="utf-8")
    assert "foozle" in _scan(ws, monkeypatch, capsys, "--source", "intelligence/SIGNALS.md")
    path.write_text(path.read_text(encoding="utf-8").replace("Status: active\n", "Status: revoked\n"), encoding="utf-8")
    assert "foozle" not in _scan(ws, monkeypatch, capsys, "--source", "intelligence/SIGNALS.md"), "a revoked credential was mined"


def test_a_path_is_named_from_the_workspace_root(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    assert workspace_path(str(ws), str(ws / "memory" / "a.md")) == "memory/a.md"
    assert workspace_path(str(ws) + os.sep, str(ws / "memory" / ".." / "a.md")) == "a.md"
    assert workspace_path(str(ws), str(tmp_path / "ws-other" / "a.md")) is None, "a sibling with the same prefix is outside"
    assert workspace_path(str(ws), str(ws)) is None


@pytest.mark.parametrize("entities", [1, 40])
@pytest.mark.parametrize("producer", ["entity-ingest", "dream-cycle"])
def test_each_text_is_parsed_one_time_whatever_the_number_of_entities(
    tmp_path: Path, monkeypatch: Any, capsys: Any, producer: str, entities: int
) -> None:
    ws = _ws(tmp_path, policy=False)
    rows = [TEXT.replace("SIG-20260101-001", f"SIG-20260101-{n:03d}").replace("foozle", f"repo-{n}x") for n in range(1, entities + 1)]
    mined = Path(ws, "intelligence", "SIGNALS.md") if producer == "entity-ingest" else Path(ws, "memory", f"{date.today().isoformat()}.md")
    mined.write_text("".join(rows), encoding="utf-8")
    parsed: list[str] = []
    real = block_parser.parse_blocks

    def parse_blocks(text: str, *args: Any, **kwargs: Any) -> Any:
        parsed.append(text)
        return real(text, *args, **kwargs)

    monkeypatch.setattr(block_parser, "parse_blocks", parse_blocks)
    if producer == "entity-ingest":
        found = _scan(ws, monkeypatch, capsys).count("NEW project")
    else:
        from mind_mem.dream_cycle import pass_entity_discovery

        found = len([p for p in pass_entity_discovery(ws) if p.entity_type == "project"])
    assert found == entities, "positive control: every entity is found"
    assert sum(f"repo-{entities}x" in text for text in parsed) == 1, f"the text was parsed {len(parsed)} times"


def test_the_sources_of_an_excerpt_are_the_kept_blocks_it_touches(tmp_path: Path) -> None:
    ids = [f"SIG-20260101-00{n}" for n in (1, 2, 3)]
    blocks = [f"[{bid}]\nStatus: {status}\nExcerpt: shared {bid}\n" for bid, status in zip(ids, ("active", "pending", "active"))]
    text = "lead shared\n" + "".join(blocks)
    mined = admitted_text(_ws(tmp_path, policy=False), "intelligence/SIGNALS.md", text)
    assert mined.ids == (ids[0], ids[2]) and mined.text.count("\n") == text.count("\n")
    assert mined.sources_of("shared") == (ids[0], ids[2]) and mined.sources_of("lead") == () and mined.sources_of("") == ()
    assert mined.sources_of(f"shared {ids[2]}") == (ids[2],) and mined.sources_of(ids[1]) == ()
    whole = block_text(text, lambda blocks: blocks)
    assert whole.sources_of(f"{ids[0]}\n[{ids[1]}]") == (ids[0], ids[1]) and whole.sources_of("shared") == tuple(ids)

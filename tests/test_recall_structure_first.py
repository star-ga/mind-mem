"""Structure-first recall (roadmap L5671): heading tree, heading BM25 leg, flag, chat scope."""

from __future__ import annotations

import json
import os

import pytest

import mind_mem._recall_core as recall_core
import mind_mem.recall_structure_first as sf
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.recall_structure_first import (
    StructureFirstConfig,
    apply_structure_first,
    heading_path_at,
    parse_heading_tree,
    resolve_structure_first_config,
)

DOC = """# Top
## Group T
### T3 supersession
text
```
# not a heading
```
## Group U
### Status
"""

QUERY = "supersession admission"


def test_heading_tree_records_full_path_and_skips_fences():
    tree = parse_heading_tree(DOC)
    assert heading_path_at(tree, 4) == ("# Top", "## Group T", "### T3 supersession")
    assert heading_path_at(tree, 6) == ("# Top", "## Group T", "### T3 supersession")
    assert heading_path_at(tree, 9) == ("# Top", "## Group U", "### Status")
    assert heading_path_at(tree, 0) == ()


OFF_CONFIGS = [
    None,
    {},
    {"retrieval": {}},
    {"retrieval": {"structure_first": {"enabled": "true"}}},
    {"retrieval": {"structure_first": []}},
]


@pytest.mark.parametrize("cfg", OFF_CONFIGS)
def test_flag_resolves_off(cfg):
    assert resolve_structure_first_config(cfg) == StructureFirstConfig()


def test_flag_on_resolves_with_defaults_and_bad_knobs():
    cfg = resolve_structure_first_config({"retrieval": {"structure_first": {"enabled": True, "mode": "x", "top_k": 0}}})
    assert (cfg.enabled, cfg.mode, cfg.top_k) == (True, "boost", sf.DEFAULT_TOP_K)


@pytest.fixture
def ws(tmp_path):
    root = str(tmp_path / "ws")
    os.makedirs(root)
    init(root)
    body = (
        "# Decisions\n\n## Supersession admission\n\n[D-20260901-001]\nType: Decision\nStatement: gate the rollout step\nStatus: active\n\n"
        "## Coffee\n\n[D-20260901-002]\nType: Decision\nStatement: gate the rollout step for "
        "supersession admission rules\nStatus: active\n\n"
    )
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "w", encoding="utf-8") as fh:
        fh.write(body)
    yield root
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def _set(ws, section, stamp):
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg.pop("retrieval", None)
    if section is not None:
        cfg["retrieval"] = {"structure_first": section}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    os.utime(path, (stamp, stamp))
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def test_flag_on_routes_by_heading_and_changes_the_ranking(ws):
    q = "gate rollout supersession admission"
    _set(ws, None, 7_000_001)
    off = recall(ws, q, limit=5)
    assert off[0]["_id"] == "D-20260901-002"  # more body terms win flat
    _set(ws, {"enabled": True, "boost": 6.0}, 7_000_002)
    on = recall(ws, q, limit=5)
    assert on[0]["_id"] == "D-20260901-001"


def test_restrict_mode_drops_other_sections(ws):
    _set(ws, {"enabled": True, "mode": "restrict", "top_k": 1}, 7_000_003)
    hits = recall(ws, "gate rollout supersession admission", limit=5)
    assert [h["_id"] for h in hits] == ["D-20260901-001"]


def test_flag_off_is_byte_identical_and_does_no_work(ws, monkeypatch):
    for stamp, section in enumerate([None, {"enabled": False}, {"enabled": "yes"}], start=7_000_010):
        _set(ws, section, stamp)

        def boom(*_a, **_k):
            raise AssertionError("structure-first code ran while the flag is off")

        monkeypatch.setattr(sf, "apply_structure_first", boom)
        monkeypatch.setattr(sf, "_file_tree", boom)
        wired = recall(ws, "gate rollout supersession admission", limit=5)
        monkeypatch.undo()
        monkeypatch.setattr(sf, "apply_structure_first", lambda results, **_k: results)
        baseline = recall(ws, "gate rollout supersession admission", limit=5)
        monkeypatch.undo()
        assert json.dumps(wired, sort_keys=True) == json.dumps(baseline, sort_keys=True)


def test_apply_does_not_mutate_input(ws):
    hits = [{"_id": "a", "score": 1.0, "file": "decisions/DECISIONS.md", "line": 5}]
    out = apply_structure_first(hits, workspace=ws, query_tokens=["supersess"], config=StructureFirstConfig(enabled=True))
    assert hits[0]["score"] == 1.0 and out[0]["score"] == 1.5


# --- path containment, size bound, cache bound -----------------------------


def _escape_cases(ws, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("# Secret\n## Leak\n", encoding="utf-8")
    os.symlink(str(outside), os.path.join(ws, "decisions", "link.md"))
    big = os.path.join(ws, "decisions", "big.md")
    with open(big, "w", encoding="utf-8") as fh:
        fh.write("# Big\n" + "x" * 64)
    return {
        "dotdot": os.path.join("..", "outside.md"),
        "absolute": str(outside),
        "symlink": os.path.join("decisions", "link.md"),
        "oversize": os.path.join("decisions", "big.md"),
    }


@pytest.mark.parametrize("case", ["dotdot", "absolute", "symlink", "oversize"])
def test_file_tree_refuses_escape_and_oversize_without_reading(ws, tmp_path, monkeypatch, case):
    rel = _escape_cases(ws, tmp_path)[case]
    monkeypatch.setattr(sf, "_MAX_FILE_BYTES", 32)

    def boom(*_a, **_k):
        raise AssertionError("file text was parsed")

    monkeypatch.setattr(sf, "parse_heading_tree", boom)
    monkeypatch.setattr(sf, "_tree_cache", {})
    assert sf._file_tree(ws, rel) == []
    hits = [{"_id": "a", "score": 1.0, "file": rel, "line": 2}]
    out = apply_structure_first(hits, workspace=ws, query_tokens=["leak", "secret", "big"], config=StructureFirstConfig(enabled=True))
    assert out == hits and not sf._tree_cache


def test_file_tree_refuses_a_sibling_folder_that_shares_the_root_prefix(tmp_path):
    root = tmp_path / "ws"
    sibling = tmp_path / "ws2"
    root.mkdir()
    sibling.mkdir()
    (sibling / "x.md").write_text("# Sibling\n## Leak\n", encoding="utf-8")
    (root / "x.md").write_text("# Inside\n", encoding="utf-8")
    assert sf._file_tree(str(root), os.path.join("..", "ws2", "x.md")) == []
    assert sf._file_tree(str(root), str(sibling / "x.md")) == []
    assert sf._file_tree(str(root), "x.md")  # positive control: a file inside the root reads


def test_file_tree_reads_at_most_the_size_bound_if_stat_lies(ws, monkeypatch):
    rel = os.path.join("decisions", "grown.md")
    with open(os.path.join(ws, rel), "w", encoding="utf-8") as fh:
        fh.write("# Grown\n" + "x" * 200)
    real_stat = os.stat
    monkeypatch.setattr(sf, "_MAX_FILE_BYTES", 32)
    monkeypatch.setattr(sf, "_tree_cache", {})
    monkeypatch.setattr(sf.os, "stat", lambda p, *a, **k: type("S", (), {"st_size": 1, "st_mtime_ns": real_stat(p).st_mtime_ns})())
    seen: list[int] = []
    monkeypatch.setattr(sf, "parse_heading_tree", lambda text: seen.append(len(text)) or [])
    sf._file_tree(ws, rel)
    assert seen == [32]


def test_file_tree_inside_root_still_reads(ws):
    tree = sf._file_tree(ws, os.path.join("decisions", "DECISIONS.md"))
    assert heading_path_at(tree, 5) == ("# Decisions", "## Supersession admission")


def test_tree_cache_is_bounded(ws, monkeypatch):
    monkeypatch.setattr(sf, "_MAX_CACHED_TREES", 3)
    sf._tree_cache.clear()
    for n in range(8):
        name = os.path.join("decisions", f"f{n}.md")
        with open(os.path.join(ws, name), "w", encoding="utf-8") as fh:
            fh.write(f"# H{n}\n")
        assert sf._file_tree(ws, name)
    assert len(sf._tree_cache) == 3
    sf._tree_cache.clear()


def test_boost_must_exceed_one_else_default():
    for bad in (1.0, 0.5, True, "2"):
        cfg = resolve_structure_first_config({"retrieval": {"structure_first": {"enabled": True, "boost": bad}}})
        assert cfg.boost == sf.DEFAULT_BOOST, bad
    cfg = resolve_structure_first_config({"retrieval": {"structure_first": {"enabled": True, "boost": 2}}})
    assert cfg.boost == 2.0


def test_top_k_limits_the_kept_sections_and_restrict_fails_open(ws):
    rel = os.path.join("decisions", "DECISIONS.md")
    hits = [
        {"_id": "a", "score": 1.0, "file": rel, "line": 5},  # ## Supersession admission
        {"_id": "b", "score": 1.0, "file": rel, "line": 12},  # ## Coffee
    ]
    tokens = ["supersess", "coffee"]
    one = StructureFirstConfig(enabled=True, mode="restrict", top_k=1)
    two = StructureFirstConfig(enabled=True, mode="restrict", top_k=2)
    assert len(apply_structure_first(hits, workspace=ws, query_tokens=tokens, config=one)) == 1
    assert len(apply_structure_first(hits, workspace=ws, query_tokens=tokens, config=two)) == 2
    # Fail open: a query that matches no heading, and hits with no heading path, come back unchanged.
    assert apply_structure_first(hits, workspace=ws, query_tokens=["zzz"], config=two) == hits
    bare = [{"_id": "c", "score": 1.0, "file": "?", "line": 0}]
    assert apply_structure_first(bare, workspace=ws, query_tokens=tokens, config=two) == bare

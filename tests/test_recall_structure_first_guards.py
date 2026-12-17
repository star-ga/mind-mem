"""Guards of the structure-first leg that the unit file does not reach (roadmap L5667, L5671).

* ORDER: the leg runs after the agent ACL filter, so a block the caller may not read never shapes the
  section ranking (restrict mode would otherwise drop the caller's own hits in favour of a hidden section).
* OFF path: with the flag absent the leg does no parse, no tokenisation and no section work, and the
  indexed recall and the chat citation check read the config exactly as often as base 8ec7f350 did.
"""

from __future__ import annotations

import json
import os

import pytest

import mind_mem._recall_core as recall_core
import mind_mem.recall_structure_first as sf
import mind_mem.sqlite_index as sqlite_index
from mind_mem._recall_core import recall
from mind_mem.chat_citations import validate_answer
from mind_mem.chat_memory import chat_with_memory
from mind_mem.chat_scope import scope_flag_reader
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index

QUERY = "gate rollout supersession admission"
RESTRICT = {"structure_first": {"enabled": True, "mode": "restrict", "top_k": 1}}
ACL = {
    "default_policy": "read",
    "agents": {
        "alice": {"namespaces": ["shared"], "read": ["shared"], "write": []},
        "bob": {"namespaces": ["shared", "agents/bob"], "read": ["shared", "agents/bob"], "write": []},
    },
}
SHARED = (
    "# Decisions\n\n## Gate notes\n\n[SHARED-1]\nType: Decision\nStatement: gate the step\nStatus: active\n\n"
    "## Lunch\n\n[SHARED-2]\nType: Decision\nStatement: lunch menu rollout\nStatus: active\n\n"
)
BOB = (
    "# Private\n\n## Supersession admission gate rollout\n\n[BOB-1]\nType: Decision\n"
    "Statement: supersession admission gate rollout plan\nStatus: active\n\n"
)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _set_config(root, stamp, retrieval):
    path = os.path.join(root, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg.pop("retrieval", None)
    if retrieval is not None:
        cfg["retrieval"] = retrieval
    cfg["recall"] = {"backend": "sqlite", "knee_cutoff": False}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    os.utime(path, (stamp, stamp))
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


@pytest.fixture
def ws(tmp_path):
    root = str(tmp_path / "ws")
    os.makedirs(root)
    init(root)
    _write(os.path.join(root, "mind-mem-acl.json"), json.dumps(ACL))
    _write(os.path.join(root, "shared", "decisions", "DECISIONS.md"), SHARED)
    _write(os.path.join(root, "agents", "bob", "decisions", "DECISIONS.md"), BOB)
    filler = "".join(
        f"## Filler {n}\n\n[F-20260901-{n:03d}]\nType: Decision\nStatement: unrelated note {n} about menus\nStatus: active\n\n"
        for n in range(8)
    )
    _write(os.path.join(root, "shared", "tasks", "TASKS.md"), "# Tasks\n\n" + filler)
    _set_config(root, 7_200_001, RESTRICT)
    build_index(root)
    yield root
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def _ids(hits):
    return [h["_id"] for h in hits]


def test_the_hidden_section_is_real_for_the_caller_who_may_read_it(ws):
    # Control: bob reads the private block and its section wins the restrict ranking.
    assert _ids(recall(ws, QUERY, limit=5, agent_id="bob")) == ["BOB-1"]


def test_restrict_ranks_only_sections_the_agent_may_read(ws):
    got = _ids(recall(ws, QUERY, limit=5, agent_id="alice"))
    assert got == ["SHARED-1"], got


def _leaking_query_index(monkeypatch, target):
    """Make the index hand back what bob may read to a call made for alice: the ACL filter after it is the guard under test."""
    real = sqlite_index.query_index

    def leak(workspace, query, **kwargs):
        return real(workspace, query, **{**kwargs, "agent_id": "bob"})

    monkeypatch.setattr(*target, leak)


def test_core_door_runs_the_leg_after_the_agent_filter(ws, monkeypatch):
    # The index leaks BOB-1 to alice. The leg must not rank on it: its section would win top_k=1 and
    # restrict mode would then drop alice's own hits once the ACL filter removes BOB-1.
    _leaking_query_index(monkeypatch, (sqlite_index, "query_index"))
    got = _ids(recall(ws, QUERY, limit=5, agent_id="alice"))
    assert got == ["SHARED-1"], got


def test_core_door_runs_the_leg_after_the_namespace_filter(tmp_path, monkeypatch):
    # The index leaks a direct-only namespace block. Its section would win top_k=1 if the leg ran first,
    # and restrict mode would then lose the caller's own hit once the namespace filter removes the block.
    import mind_mem.namespace_retrieval as nr

    root = str(tmp_path / "ws")
    os.makedirs(root)
    init(root)
    stmt = "Type: Decision\nStatus: active\n\n"
    _write(
        os.path.join(root, "decisions", "DECISIONS.md"),
        f"# Decisions\n\n## Gate notes\n\n[D-20260901-001]\nStatement: gate the step\n{stmt}"
        f"## Lunch\n\n[D-20260901-002]\nStatement: lunch menu rollout\n{stmt}",
    )
    _write(
        os.path.join(root, "vault", "decisions", "DECISIONS.md"),
        f"# Private\n\n## Supersession admission gate rollout\n\n[VAULT-1]\nStatement: supersession admission gate rollout plan\n{stmt}",
    )
    _set_config(root, 7_200_020, RESTRICT)
    path = os.path.join(root, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["recall"]["namespace_properties"] = {"vault": {"reachability": "direct-only"}}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    os.utime(path, (7_200_021, 7_200_021))
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()
    build_index(root)
    monkeypatch.setattr(nr, "namespace_search_allowed", lambda *_a, **_k: True)  # leak at the index only
    got = _ids(recall(root, QUERY, limit=5))
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()
    assert got == ["D-20260901-001"], got


# --- OFF path: no parse, no tokenise, no section work ----------------------

_OFF_SECTIONS = [None, {"structure_first": {"enabled": False}}, {"structure_first": {"enabled": "yes"}}]


@pytest.mark.parametrize("retrieval", _OFF_SECTIONS)
def test_leg_does_no_work_beyond_the_flag_read_while_off(ws, monkeypatch, retrieval):
    _set_config(ws, 7_200_010, retrieval)

    def boom(*_a, **_k):
        raise AssertionError("structure-first work ran while the flag is off")

    for name in (
        "tokenize",
        "apply_structure_first",
        "_section_of",
        "_file_tree",
        "_bm25_sections",
        "parse_heading_tree",
        "heading_path_at",
    ):
        monkeypatch.setattr(sf, name, boom)
    hits = [{"_id": "x", "score": 1.0, "file": "decisions/DECISIONS.md", "line": 5}]
    cfg = {"retrieval": retrieval} if retrieval is not None else {}
    assert sf.structure_first_leg(hits, workspace=ws, config=cfg, query_tokens=QUERY) is hits  # str query: no tokenise
    assert _ids(recall(ws, QUERY, limit=5, agent_id="alice")) == ["SHARED-1", "SHARED-2"]  # the indexed door runs clean


# --- OFF path: config reads equal base 8ec7f350 ----------------------------


def _count_config_reads(monkeypatch):
    calls = [0]
    real = recall_core._get_config

    def counting(workspace):
        calls[0] += 1
        return real(workspace)

    monkeypatch.setattr(recall_core, "_get_config", counting)
    return calls


ROOT_BODY = (
    "# Decisions\n\n## Supersession admission\n\n[D-20260901-001]\nType: Decision\nStatement: gate the rollout step\nStatus: active\n\n"
    "## Coffee\n\n[D-20260901-002]\nType: Decision\nStatement: gate the rollout step for supersession admission rules\nStatus: active\n\n"
)


@pytest.fixture
def root_ws(tmp_path):
    root = str(tmp_path / "rootws")
    os.makedirs(root)
    init(root)
    _write(os.path.join(root, "decisions", "DECISIONS.md"), ROOT_BODY)
    _set_config(root, 7_200_050, None)
    build_index(root)
    yield root
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def test_indexed_recall_reads_the_config_as_often_as_base_with_the_flag_absent(root_ws, monkeypatch):
    ws = root_ws
    recall(ws, QUERY, limit=5)  # warm the caches
    calls = _count_config_reads(monkeypatch)
    recall(ws, QUERY, limit=5)
    assert calls[0] == BASE_INDEXED_RECALL_CONFIG_READS, calls[0]


BASE_INDEXED_RECALL_CONFIG_READS = 7  # measured on base 8ec7f350, root_ws fixture (sqlite backend, 2 blocks)


def _check(ws, answer, resolver, evidence=("SHARED-1", "SHARED-2")):
    return validate_answer(answer, resolver=resolver, evidence_ids=evidence, require_in_evidence=True, scope_flag=scope_flag_reader(ws))


def test_citation_scope_reads_no_config_when_every_citation_was_retrieved(ws, monkeypatch):
    calls = _count_config_reads(monkeypatch)
    report = _check(ws, "Claim [[SHARED-1]]. Other [[SHARED-2]].", lambda b: True)
    assert report.ok and calls[0] == 0


def test_citation_scope_off_reads_the_flag_once_and_only_for_an_unretrieved_id(ws, monkeypatch):
    _set_config(ws, 7_200_030, None)
    calls = _count_config_reads(monkeypatch)
    report = _check(ws, "Claim [[BOB-1]]. Again [[BOB-1]].", lambda b: True, ("SHARED-1",))
    # flag absent: the plain resolver decides, the id stays "outside the evidence", never "unresolvable"
    assert report.unresolved == () and report.out_of_evidence == ("BOB-1",) and calls[0] == 1
    plain = validate_answer("Claim [[BOB-1]].", resolver=lambda b: True, evidence_ids=("SHARED-1",), require_in_evidence=True)
    assert plain.unresolved == () and calls[0] == 1  # no flag reader: no read


def test_citation_scope_on_rejects_an_unretrieved_id_without_asking_the_resolver(ws):
    _set_config(ws, 7_200_031, {"structure_first": {"scope_citations": True}})
    asked: list[str] = []
    report = _check(ws, "Claim [[SHARED-1]]. Other [[BOB-1]].", lambda b: asked.append(b) or True, ("SHARED-1",))
    assert report.unresolved == ("BOB-1",) and asked == ["SHARED-1"]


def test_citation_scope_on_keeps_a_chunk_whose_parent_was_retrieved(ws):
    """The chunk fallback asks for the parent id inside the scope, as the resolver wrapper did."""
    _set_config(ws, 7_200_032, {"structure_first": {"scope_citations": True}})
    asked: list[str] = []
    report = _check(ws, "Claim [[SHARED-1.2]].", lambda b: asked.append(b) or True, ("SHARED-1",))
    assert report.unresolved == () and asked == ["SHARED-1"]


def test_chat_with_every_citation_retrieved_reads_the_config_as_often_as_base(root_ws, monkeypatch):
    ws = root_ws
    calls = _count_config_reads(monkeypatch)
    out = chat_with_memory(ws, QUERY, generator=lambda _r: "Claim [[D-20260901-001]].", on_invalid="reject")
    assert out.rejected is False
    assert calls[0] == BASE_CHAT_CONFIG_READS, calls[0]


BASE_CHAT_CONFIG_READS = 9  # measured on base 8ec7f350 (chat_with_memory over the sqlite fixture, one retrieved citation)


class _CountingIds:
    """A re-iterable id tuple that counts how often it is walked."""

    def __init__(self, ids):
        self.ids, self.walks = tuple(ids), 0

    def __iter__(self):
        self.walks += 1
        return iter(self.ids)


def test_chat_with_the_flag_absent_builds_no_scope_set(root_ws, monkeypatch):
    """B5: with the flag absent a cited answer walks the retrieved ids once, for the evidence check base 8ec7f350 ran; no scope set."""
    from mind_mem import chat_generators

    walked: list[_CountingIds] = []
    real = chat_generators.ChatRequest.evidence_ids

    def counting(self):
        walked.append(_CountingIds(real(self)))
        return walked[-1]

    monkeypatch.setattr(chat_generators.ChatRequest, "evidence_ids", counting)
    out = chat_with_memory(root_ws, QUERY, generator=lambda _r: "Claim [[D-20260901-001]].", on_invalid="reject")
    assert out.rejected is False and walked, "the cited answer did not reach the citation check: the probe is dead"
    assert [ids.walks for ids in walked] == [1] * len(walked), [ids.walks for ids in walked]

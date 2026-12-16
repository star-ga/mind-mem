"""Every id or key built from several fields reads back one way: a separator inside a field moves no boundary.

Two forms. A JSON array (outcome ids, interaction signal ids, structured
signal keys, read-back digests), or a join that refuses the separator in
any field that is not last (``preimage.checked_join``), which keeps every
id built before the same. Each case shows the collision it stops and, for
a kept join, that an ordinary id is unchanged.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from typing import Any, Callable

import pytest

from mind_mem.preimage import checked_join, id_set_digest


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_checked_join_refuses_a_field_that_holds_the_separator() -> None:
    assert checked_join("\x00", ["a", "", "b"]) == "a\x00\x00b"
    with pytest.raises(ValueError, match="contains the separator"):
        checked_join("\x00", ["a\x00b", "c"])
    assert id_set_digest(["b", "a"]) == _sha("a\nb")  # the digest of an ordinary id set is the one stored before
    with pytest.raises(ValueError):
        id_set_digest(["a\nb"])


def _kg(name: str) -> Callable[..., str]:
    from mind_mem import knowledge_graph

    return getattr(knowledge_graph, name)  # type: ignore[no-any-return]


def _cases() -> dict[str, tuple[Callable[..., Any], tuple[Any, ...]]]:
    """Each builder, with arguments that put the separator in a field that is not last."""
    from mind_mem.backup_restore import _id_digest as backup_digest
    from mind_mem.block_lineage import lineage_edge_id
    from mind_mem.causal_graph import causal_edge_id
    from mind_mem.compaction import _sweep_batch_id
    from mind_mem.http_transport import _clear_batch_id
    from mind_mem.importers.quarantine import batch_id_for
    from mind_mem.sqlite_index import _release_set_hash
    from mind_mem.tool_output.summarize import make_handle

    return {
        "lineage_edge_id": (lineage_edge_id, ("a\x00supersedes", "b", "c")),
        "causal_edge_id": (causal_edge_id, ("a\x00causes", "b", "c")),
        "edge_id": (_kg("edge_id"), ("a\x00b", "supports", "c", "D-1")),
        "edge_proposal_id": (_kg("_edge_proposal_id"), ("a\x00b", "supports", "c", "D-1")),
        "entity_merge_proposal_id": (_kg("_entity_merge_proposal_id"), ("a\x00b", "c")),
        "batch_id_for": (batch_id_for, ("chroma", ["IMP-a\x1fb", "IMP-c"])),
        "release_set_hash": (_release_set_hash, (frozenset({"a\x00b", "c"}),)),
        "sweep_batch_id": (_sweep_batch_id, ("sweep", ["a\nb", "c"])),
        "clear_batch_id": (_clear_batch_id, (["a\nb", "c"],)),
        "backup_id_digest": (backup_digest, (["a\nb"],)),
        "make_handle": (make_handle, ("text", "cmd\x00x")),
    }


@pytest.mark.parametrize("name", sorted(_cases()))
def test_a_separator_in_a_leading_field_is_refused(name: str) -> None:
    builder, args = _cases()[name]
    with pytest.raises(ValueError, match="contains the separator"):
        builder(*args)


def test_ordinary_ids_are_unchanged() -> None:
    from mind_mem.block_lineage import EDGE_ID_PREFIX, lineage_edge_id
    from mind_mem.tool_output.summarize import make_handle

    assert lineage_edge_id("A", "B", "supersedes") == EDGE_ID_PREFIX + _sha("A\x00supersedes\x00B")[:16]
    assert _kg("_entity_merge_proposal_id")("w", "l") == "EMP-" + _sha("mm-entity-merge-v1\x00w\x00l")[:16]
    assert make_handle("out\x00put", "cmd") == "to-" + _sha("cmd\x00out\x00put")[:16]  # a NUL in the text (last) is kept


def test_the_import_digest_refuses_a_separator_before_the_text_and_keeps_old_ids() -> None:
    from mind_mem.capture import content_hash
    from mind_mem.importers.engine import _record_digest
    from mind_mem.importers.records import ImportRecord

    record = ImportRecord(system="chroma", external_id="e1", text="a\x1fb")
    assert _record_digest(record) == content_hash("chroma\x1fe1\x1fa\x1fb")
    with pytest.raises(ValueError, match="contains the separator"):
        _record_digest(ImportRecord(system="chroma", external_id="e1\x1fa", text="b"))


def test_the_skill_mutation_fingerprint_refuses_a_separator_before_the_content() -> None:
    from mind_mem.skill_opt._types import Mutation
    from mind_mem.skill_opt.validator import mutation_fingerprint

    def mutation(skill: str, mid: str, content: str) -> Mutation:
        return Mutation(mutation_id=mid, skill_id=skill, original_hash="h", proposed_content=content, rationale="r")

    assert mutation_fingerprint(mutation("s", "m", "x\x1fy")) == _sha("s\x1fm\x1fx\x1fy")[:16]
    with pytest.raises(ValueError, match="contains the separator"):
        mutation_fingerprint(mutation("s\x1fm", "x", "y"))


def test_the_pipeline_hash_and_the_graph_schema_refuse_a_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import graph_schema
    from mind_mem.pipeline_hash import PipelineHashInputs, compute_pipeline_hash

    with pytest.raises(ValueError, match="contains the separator"):
        compute_pipeline_hash(PipelineHashInputs("1", "local", "m\x00x", "a", "b"))
    monkeypatch.setattr(graph_schema, "schema_components", lambda: {"a": "x\x00b=y", "c": "z"})
    with pytest.raises(ValueError, match="contains the separator"):
        graph_schema.current_version()


def test_json_keys_do_not_collide_on_a_shifted_separator() -> None:
    from mind_mem.block_create import block_digest
    from mind_mem.capture import signal_key
    from mind_mem.interaction_signals import _signal_id

    assert _signal_id("s", "a\x1fb", "c", "t") != _signal_id("s", "a", "b\x1fc", "t")
    left = {"text": "a\nb", "confidence": "high", "structure": {"rationale": "c", "tags": ["x,y"]}}
    right = {"text": "a", "confidence": "high", "structure": {"rationale": "b\nc", "tags": ["x", "y"]}}
    assert signal_key(left) != signal_key(right)
    assert block_digest({"a=b": "c"}) != block_digest({"a": "b=c"})


def test_the_extraction_stats_key_refuses_a_colon_after_the_model() -> None:
    from mind_mem.extraction_feedback import _stats_key

    assert _stats_key("family:small", "entities", "general") == "family:small:entities:general"  # a colon in the model is kept
    with pytest.raises(ValueError, match="must not contain"):
        _stats_key("family", "small:entities", "general")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold control characters")
def test_the_corpus_stamp_bypasses_the_cache_for_a_name_that_holds_its_separator(tmp_path: Any) -> None:
    from mind_mem.init_workspace import init
    from mind_mem.recall_cache import corpus_stamp

    ws = str(tmp_path / "ws")
    init(ws)
    index = os.path.join(ws, ".mind-mem-index")
    os.makedirs(index, exist_ok=True)
    old = time.time() - 3600
    for root, _dirs, files in os.walk(ws):
        for name in files:
            os.utime(os.path.join(root, name), (old, old))
    assert corpus_stamp(ws) is not None  # positive control: an ordinary workspace has a stamp
    odd = os.path.join(index, "a\x01b")
    with open(odd, "w", encoding="utf-8") as handle:
        handle.write("x")
    os.utime(odd, (old, old))
    assert corpus_stamp(ws) is None

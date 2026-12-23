# Copyright 2026 STARGA, Inc.
"""The 11 corpus-reader sites that take their store from the factory, and a sealed workspace with its plain twin.

Each site is called through the narrowest function that holds it. The open
counter watches every file under a corpus folder (each subfolder too, so
``intelligence/proposed/``) and every ``.md`` file of the workspace (so each
namespace root).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
from collections.abc import Callable
from typing import Any

import pytest
from test_apply_rollback_rows import _propose_mode, _seed, _stage
from test_encrypted_start_refuses_doors import GOOD, OTHER, TARGET, _counting_opens

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.corpus_registry import CORPUS_DIRS
from mind_mem.encryption import EncryptionManager
from mind_mem.init_workspace import init

NAMESPACE_FILE = os.path.join("always", "decisions", "BEHAVIOR.md")
NS_CONFIG = {
    "recall": {
        "namespace_properties": {"always": {"reachability": "always-injected", "floor": "none", "max_items": 4, "content_type": "behavior"}}
    }
}
RECALL_CONFIG = {"retrieval": {"multi_hop": {"enabled": True}, "kg_fusion": {"enabled": True}, "entity_prefetch": {"enabled": True}}}
QUERY = "What does Alice say about the alpha service plan"
#: Planted in a block and in the index built before the seal: no answer of a refused start may hold it.
TOKEN = "zetaftoken"
_EXTRAS = {
    os.path.join("intelligence", "SIGNALS.md"): "\n[SIG-20200101-001]\nDate: 2020-01-01\nStatus: resolved\nExcerpt: old\n",
    os.path.join(
        "entities", "people.md"
    ): f"\n[PER-ALICE]\nType: Person\nName: Alice\nStatus: active\nStatement: Alice owns alpha {TOKEN}.\n",
    NAMESPACE_FILE: "[BEHAVIOR-1]\nType: Behavior\nStatus: active\nStatement: always answer with the plan number\n",
}


def watched(ws: str) -> set[str]:
    """Every file under a corpus folder and its subfolders, and every .md file of the workspace (namespace roots)."""
    out: set[str] = set()
    for root, dirs, names in os.walk(ws):
        dirs[:] = [d for d in dirs if d != ".mind-mem-keys"]
        rel = os.path.relpath(root, ws).split(os.sep)[0]
        out.update(os.path.realpath(os.path.join(root, n)) for n in names if rel in CORPUS_DIRS or n.endswith(".md"))
    return out


def state(ws: str) -> dict[str, tuple[bytes, int, int]]:
    out = {}
    for path in sorted(watched(ws)):
        st = os.stat(path)
        with open(path, "rb") as fh:
            out[path] = (fh.read(), st.st_ino, st.st_mtime_ns)
    return out


def build(root: str, mode: str, *, index_first: bool = True, more: dict[str, str] | None = None) -> dict[str, str]:
    """A workspace sealed by ``encrypt_workspace`` (and its namespace file), with the plain twin copied before the seal.

    With *index_first* False, the workspace is sealed before its first index build (the no-new-plaintext run).
    *more* is text to append to files of the workspace before the build: relative path -> text.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        mp.setenv("MIND_MEM_SCOPE", "admin")
        ws = os.path.join(root, "ws")
        os.makedirs(ws)
        with contextlib.redirect_stdout(io.StringIO()):
            init(ws, backend="encrypted") if mode == "backend" else init(ws)
        _propose_mode(ws)
        _seed(ws, [(TARGET, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
        staged, _ = _stage(ws, OTHER, "bravo")
        for rel, text in [*_EXTRAS.items(), *(more or {}).items()]:
            os.makedirs(os.path.dirname(os.path.join(ws, rel)), exist_ok=True)
            with open(os.path.join(ws, rel), "a", encoding="utf-8") as fh:
                fh.write(text)
        from mind_mem.sqlite_index import build_index

        if index_first:
            build_index(ws, incremental=False)  # an index of the plain corpus, built before the seal
        plain = os.path.join(root, "plain")
        shutil.copytree(ws, plain, symlinks=True)
        assert encrypt_workspace(ws)["failed"] == 0
        manager = EncryptionManager(ws, GOOD)
        manager.encrypt_file(os.path.join(ws, NAMESPACE_FILE))  # encrypt_workspace walks the corpus folders only
        assert manager.is_encrypted(os.path.join(ws, "intelligence", "SIGNALS.md"))
        return {"ws": ws, "plain": plain, "staged": staged, "mode": mode}


def _mm(ws: str, argv: list[str]) -> Any:
    from mind_mem import mm_cli
    from mind_mem.block_store import BlockStoreError

    err = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(err):
        mp.setenv("MIND_MEM_WORKSPACE", ws)
        try:
            rc = mm_cli.main(argv)
        except SystemExit as stop:  # the CLI door's refusal: ERROR, the full message and the cause on stderr
            raise BlockStoreError(err.getvalue()) from stop
    return rc, json.loads(out.getvalue())


def _backend():
    from mind_mem.hybrid_recall import HybridBackend

    return HybridBackend(json.loads(json.dumps(RECALL_CONFIG)))


def _ids(blocks: Any) -> list[str]:
    return sorted(str(b.get("_id")) for b in blocks)


def _compaction(ws: str) -> Any:
    from mind_mem.compaction import compact_signals

    return compact_signals(ws, 30, False)


def _graph_ingest(ws: str) -> Any:
    from mind_mem.graph_ingest import approve_relation_signals

    return approve_relation_signals(ws, ["SIG-20991231-999"], approver="reviewer")


def _migrate(ws: str) -> Any:
    dsn = "postgresql://none@127.0.0.1:1/none"  # never contacted: the dry run stops before any connection
    rc, out = _mm(ws, ["migrate-store", "--from", "markdown", "--to", "postgres", "--dsn", dsn, "--dry-run"])
    return rc, out["block_count_total"], out["block_count_migratable"]


def _inspect(ws: str) -> Any:
    rc, out = _mm(ws, ["inspect", TARGET, "--format", "json"])
    return rc, out["block"]["Statement"]


def _load_corpus(ws: str) -> Any:
    return _ids(_backend()._load_corpus_if_needed(QUERY, ws) or [])


def _graph_expand(ws: str) -> Any:
    return _ids(_backend()._maybe_graph_expand(QUERY, ws, [{"_id": TARGET, "score": 1.0}], corpus=None))


def _kg_expand(ws: str) -> Any:
    from mind_mem.knowledge_graph import default_db_path

    db = default_db_path(ws)
    os.makedirs(os.path.dirname(db), exist_ok=True)
    open(db, "ab").close()  # the leg runs only when the graph file exists
    return _ids(_backend()._maybe_kg_expand(QUERY, ws, [{"_id": TARGET, "score": 1.0}], corpus=None))


def _entity_prefetch(ws: str) -> Any:
    from mind_mem.entity_prefetch import prefetch_entity_blocks

    return _ids(prefetch_entity_blocks(QUERY, ws, corpus=None))


def _namespace(ws: str) -> Any:
    from mind_mem.namespace_retrieval import always_injected_hits

    return _ids(always_injected_hits(ws, NS_CONFIG)[0])


def _item(ws: str) -> Any:
    from mind_mem.review_queue import ReviewItem

    rel = os.path.join("decisions", "DECISIONS.md")
    op = {"op": "append_block", "file": rel, "patch": "[D-20261217-901]\nStatement: preview probe\nStatus: active\nDate: 2026-12-17\n"}
    return ReviewItem("P-PREVIEW", rel, "edit", TARGET, "low", "staged", "2026-12-17", "", "fp", files_touched=(rel,), ops=(op,))


def _review_evidence(ws: str) -> Any:
    from mind_mem.review_evidence import gather

    return gather(ws, _item(ws)).target_excerpt


def _review_preview(ws: str) -> Any:
    from mind_mem.review_preview import preview_diff

    result = preview_diff(ws, _item(ws))
    return result.available, result.diff_text


#: site -> the narrowest function that holds it (the line is the construction the factory replaced).
SITES: dict[str, Callable[[str], Any]] = {
    "compaction.py:477": _compaction,
    "graph_ingest.py:388": _graph_ingest,
    "mm_cli.py:739": _migrate,
    "mm_cli.py:1612": _inspect,
    "hybrid_recall.py:1685": _load_corpus,
    "hybrid_recall.py:1796": _graph_expand,
    "hybrid_recall.py:1858": _kg_expand,
    "entity_prefetch.py:268": _entity_prefetch,
    "namespace_retrieval.py:332": _namespace,
    "review_evidence.py:105": _review_evidence,
    "review_preview.py:349": _review_preview,
}


@contextlib.contextmanager
def counting(ws: str):
    with _counting_opens(watched(ws)) as opens:
        yield opens

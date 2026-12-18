"""Sealing a corpus file without leaving its plaintext in a derived store.

``encrypt_workspace`` seals each plain corpus file in place. Before it seals a
file it removes what the derived stores hold of that file, then seals it. The
order matters for a crash: a crash after the removal leaves a plain file with
no rows, which the next build indexes again; a sealed file never keeps a row.

The derived stores are the recall index (``recall.db``: every content table,
through :func:`mind_mem.sealed_index.purge_file`, the one removal function the
builder also calls) and the local vector index. A ``DELETE`` alone leaves the
bytes of the removed rows in free pages, in FTS segments and in the WAL, so the
index connection runs with ``secure_delete`` on, and the end of the run merges
each FTS index, rebuilds the file and truncates the WAL (:func:`scrub`).

After the per-file loop one last pass removes the rows of every sealed file, so
a file that an earlier release sealed, a file that was skipped, and a build
that ran between the two steps all reach the same end state. A removal that
fails leaves the file plain and counts it in ``failed``; the log names the path
only.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from . import sealed_index
from .block_parser import _parse_content, parse_file
from .corpus_registry import CORPUS_DIRS
from .observability import get_logger

_log = get_logger("sealed_purge")

_INDEX_REL = os.path.join(".mind-mem-index", "recall.db")


def _index_path(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), _INDEX_REL)


def _connect(workspace: str) -> sqlite3.Connection | None:
    path = _index_path(workspace)
    if not os.path.isfile(path):
        return None
    conn = sqlite3.connect(path, timeout=30.0)
    conn.execute("PRAGMA secure_delete = ON")  # a removed row's bytes are zeroed in the page
    return conn


def _vector_dir(workspace: str) -> str:
    try:
        with open(os.path.join(workspace, "mind-mem.json"), encoding="utf-8") as fh:
            config = json.load(fh)
        path = (config.get("recall") or {}).get("index_path") if isinstance(config, dict) else None
    except (OSError, ValueError):
        path = None
    return str(path or ".mind-mem-vectors")


def block_ids(workspace: str, rel: str, blocks: list[dict[str, Any]]) -> list[str]:
    """Ids of *blocks* and of the rows that the index holds for *rel*."""
    ids = {str(b["_id"]) for b in blocks if b.get("_id")}
    conn = _connect(workspace)
    if conn is not None:
        try:
            ids.update(sealed_index._file_ids(conn, rel))
        finally:
            conn.close()
    return sorted(ids)


def _remove_vectors(workspace: str, rel: str, ids: list[str]) -> None:
    from .recall_vector import load_local_index, save_local_index

    index_path = _vector_dir(workspace)
    index, diagnostic = load_local_index(workspace, index_path)
    if index is None or diagnostic != "ok":
        return
    keep = [i for i, b in enumerate(index.get("blocks", [])) if b.get("_id") not in ids and b.get("file") != rel]
    if len(keep) == len(index.get("blocks", [])):
        return
    index["blocks"] = [index["blocks"][i] for i in keep]
    index["embeddings"] = [index["embeddings"][i] for i in keep]
    save_local_index(workspace, index_path, index)


def _graph_rows(workspace: str, ids: list[str]) -> int:
    """Edges and edge proposals of the knowledge graph whose source is one of *ids*."""
    path = os.path.join(os.path.abspath(workspace), "memory", "knowledge_graph.db")
    if not ids or not os.path.isfile(path):
        return 0
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        marks = ",".join("?" for _ in ids)
        n = 0
        for table in ("edges", "edge_proposals"):
            try:
                n += conn.execute(f"SELECT count(*) FROM {table} WHERE source_block_id IN ({marks})", ids).fetchone()[0]  # nosec B608
            except sqlite3.OperationalError:
                continue
        return int(n)
    finally:
        conn.close()


def remove_derived(workspace: str, rel: str, ids: list[str]) -> None:
    """Remove every derived row of *rel* and its block *ids*; raise when one cannot be removed.

    A knowledge-graph row is governed: it is not removed here, and a file that
    has one is not sealed.
    """
    if _graph_rows(workspace, ids):
        raise RuntimeError("the knowledge graph holds rows of this file")
    conn = _connect(workspace)
    if conn is not None:
        try:
            with conn:
                sealed_index.purge_file(conn, rel)
        finally:
            conn.close()
    _remove_vectors(workspace, rel, ids)


def scrub(workspace: str) -> None:
    """Drop the bytes that removed rows left in ``recall.db``: merge each FTS index, rebuild, truncate the WAL."""
    conn = _connect(workspace)
    if conn is None:
        return
    try:
        fts = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND sql LIKE 'CREATE VIRTUAL TABLE%fts5%'")]
        with conn:
            for table in fts:
                conn.execute(f'INSERT INTO "{table}"("{table}") VALUES (\'optimize\')')  # nosec B608 - names from sqlite_master
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def _record_sealed(workspace: str, sealed: list[str]) -> None:
    """Track each sealed file by the hash of its ciphertext and store the sealed count."""
    from .sqlite_index import _update_file_state

    conn = _connect(workspace)
    if conn is None:
        return
    try:
        with conn:
            for rel in sealed:
                _update_file_state(conn, workspace, rel)
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (sealed_index.SEALED_COUNT_KEY, str(len(sealed))))
    finally:
        conn.close()


def _corpus_files(workspace: str) -> list[tuple[str, str]]:
    """``(absolute path, workspace-relative path)`` of each ``.md`` corpus file."""
    root = os.path.abspath(workspace)
    out = []
    for d in CORPUS_DIRS:
        dir_path = os.path.join(root, d)
        if not os.path.isdir(dir_path):
            continue
        for base, _dirs, files in os.walk(dir_path):
            for fname in sorted(files):
                if fname.endswith(".md"):
                    path = os.path.join(base, fname)
                    out.append((path, os.path.relpath(path, root).replace(os.sep, "/")))
    return out


def last_pass(workspace: str, em: Any) -> tuple[list[str], int]:
    """Remove the rows of every sealed corpus file; return their relative paths and the failures."""
    sealed: list[str] = []
    failed = 0
    for path, rel in _corpus_files(workspace):
        if not sealed_index.is_sealed(path):
            continue
        sealed.append(rel)
        try:
            text = em.decrypt_file(path).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            blocks = _parse_content(text, path)
        except (OSError, ValueError):
            blocks = []  # a file this passphrase cannot open: its rows are still found by path
        try:
            remove_derived(workspace, rel, block_ids(workspace, rel, blocks))
        except Exception as exc:
            _log.warning("encrypt_workspace_failed", path=path, error=type(exc).__name__)
            failed += 1
    return sealed, failed


def seal_workspace(workspace: str, em: Any) -> dict[str, int]:
    """Remove, then seal, each plain corpus file; then the last pass, the record and the scrub."""
    encrypted = skipped = failed = 0
    for path, rel in _corpus_files(workspace):
        try:
            if sealed_index.is_sealed(path):
                skipped += 1
                continue
            remove_derived(workspace, rel, block_ids(workspace, rel, parse_file(path)))
            em.encrypt_file(path)
            encrypted += 1
        except Exception as exc:
            _log.warning("encrypt_workspace_failed", path=path, error=type(exc).__name__)
            failed += 1
    sealed, late = last_pass(workspace, em)
    _record_sealed(workspace, sealed)
    scrub(workspace)
    return {"encrypted": encrypted, "skipped": skipped, "failed": failed + late}


__all__ = ["block_ids", "last_pass", "remove_derived", "scrub", "seal_workspace"]

"""Sealing a corpus file without leaving its plaintext in a derived store.

``encrypt_workspace`` seals each plain corpus file in place. Before it seals a
file it removes what the derived stores hold of that file, then seals it. The
order matters for a crash: a crash after the removal leaves a plain file with
no rows, which the next build indexes again; a sealed file never keeps a row.

The derived stores are the knowledge graph (its rows move into a sealed record,
see :mod:`mind_mem.sealed_graph_rows`), the recall index (``recall.db``: every content table,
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

from . import key_check, sealed_index, sealed_vec_rows
from .block_parser import _parse_content
from .corpus_registry import CORPUS_DIRS
from .file_share import open_bytes, read_text
from .observability import get_logger
from .sealed_graph_rows import move_graph_rows
from .sealed_place import digest_logged_queries
from .storage.corpus_files import sealed_refusing_reader

_log = get_logger("sealed_purge")

_INDEX_REL = os.path.join(".mind-mem-index", "recall.db")


def _index_path(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), _INDEX_REL)


#: One row when an index was built in the file.
_BUILT = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
#: The tables that a removal reads. A build makes them all before its first row.
_ROWS_OF = (
    "blocks",
    "xref_edges",
    "file_state",
    "block_vectors",
    "block_meta",
    "index_meta",
    "ns_blocks",
    "ns_fts_tables",
    "supersede_edges",
)
UNFINISHED = "a first build of the recall index stopped before its first row: no row to remove, and the next build makes it whole"


def _unfinished(conn: sqlite3.Connection) -> bool:
    """True when a first build stopped part way: a table is missing and the others have no row. Raise when one has a row."""
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    missing = [t for t in _ROWS_OF if t not in present]
    if not missing:
        return False
    for table in sorted(present.intersection(_ROWS_OF)):
        if conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():  # nosec B608 - fixed table names
            raise RuntimeError(f"the recall index has rows and no table {', '.join(missing)}: build it again, then seal")
    return True


def _said_unfinished(workspace: str) -> bool:
    """The state of :func:`_unfinished` for the report of a seal run, with one line in the log."""
    conn = _connect(workspace, side=True)
    if conn is None:
        return False
    try:
        half = bool(conn.execute(_BUILT).fetchone()) and _unfinished(conn)
    except (sqlite3.Error, RuntimeError):  # each file of the run fails on it and is counted
        return False
    finally:
        conn.close()
    if half:
        _log.warning("seal_index_unfinished", detail=UNFINISHED)
    return half


def _connect(workspace: str, *, side: bool = False) -> sqlite3.Connection | None:
    """The recall index, or None when none was built; with *side* also a file that holds the side tables only."""
    path = _index_path(workspace)
    if not os.path.isfile(path):
        return None
    conn = sqlite3.connect(path, timeout=30.0)
    try:
        no_rows = not side and (not conn.execute(_BUILT).fetchone() or _unfinished(conn))
    except BaseException:
        conn.close()
        raise
    if no_rows:
        conn.close()  # side tables only (calibration, retrieval log), or a first build that stopped: no row to remove
        return None
    conn.execute("PRAGMA secure_delete = ON")  # a removed row's bytes are zeroed in the page
    return conn


def _vector_dir(workspace: str) -> str:
    try:
        config = json.loads(read_text(os.path.join(workspace, "mind-mem.json")))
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
    if diagnostic == "missing":
        return
    if index is None:  # a vector index that cannot be read may still hold the file's text: the seal of the file fails
        raise RuntimeError(f"the vector index cannot be read ({diagnostic}), so the vectors of {rel!r} cannot be removed")
    keep = [i for i, b in enumerate(index.get("blocks", [])) if b.get("_id") not in ids and b.get("file") != rel]
    if len(keep) == len(index.get("blocks", [])) and diagnostic == "ok":
        return  # a list-shaped index is written again in the canonical shape: each legacy record with text goes
    index["blocks"] = [index["blocks"][i] for i in keep]
    index["embeddings"] = [index["embeddings"][i] for i in keep]
    save_local_index(workspace, index_path, index)


def remove_derived(workspace: str, rel: str, ids: list[str], em: Any) -> None:
    """Remove every derived row of *rel* and its block *ids*; raise when one cannot be removed.

    The knowledge-graph rows of the blocks move first, sealed with *em*, into
    the record of :mod:`mind_mem.sealed_graph_rows`.
    """
    move_graph_rows(workspace, rel, ids, em)
    conn = _connect(workspace)
    if conn is not None:
        try:
            with conn:
                sealed_index.purge_file(conn, rel, ids, workspace)
        finally:
            conn.close()
    _remove_vectors(workspace, rel, ids)
    sealed_vec_rows.purge(workspace, rel, ids)


def scrub(workspace: str) -> None:
    """Drop the bytes that removed rows left in ``recall.db``: merge each FTS index, rebuild, truncate the WAL.

    The search words in the logs of that file become digests first: a search can be the text of a record.
    """
    conn = _connect(workspace, side=True)
    if conn is None:
        return
    try:
        with conn:
            digests = digest_logged_queries(conn)
        if not digests and not conn.execute(_BUILT).fetchone():
            return  # side tables only, with no search words in the clear: the file stays as it is
        fts = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND sql LIKE 'CREATE VIRTUAL TABLE%fts5%'")]
        with conn:
            for table in fts:
                conn.execute(f'INSERT INTO "{table}"("{table}") VALUES (\'optimize\')')  # nosec B608 - names from sqlite_master
        conn.execute("VACUUM")
        if (conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() or (0,))[0]:  # busy: a reader keeps the old pages
            raise ScrubIncomplete(
                "the recall index is open in another process, so the freed bytes of sealed files stay in its log: "
                "run it again when that process ends"
            )
    finally:
        conn.close()


class ScrubIncomplete(RuntimeError):
    """The index's freed bytes could not all be dropped: a reader holds the old pages. The run is not complete."""


def _purge_gone(workspace: str) -> int:
    """Remove the index rows of each file that is gone (renamed or deleted after the build); return 1 on a failure."""
    try:
        conn = _connect(workspace)
    except RuntimeError as exc:
        _log.warning("encrypt_workspace_failed", path="(the recall index)", error=str(exc))
        return 1
    if conn is None:
        return 0
    try:
        with conn:
            gone = sealed_index.purge_gone(conn, workspace)
        for rel, ids in gone.items():  # the vector copies of a file that is gone go too
            _remove_vectors(workspace, rel, ids)
            sealed_vec_rows.purge(workspace, rel, ids)
        if gone:
            _log.info("encrypt_workspace_gone_files_purged", files=sorted(gone))
        return 0
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        _log.warning("encrypt_workspace_failed", path="(files that are gone)", error=type(exc).__name__)
        return 1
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
            sealed_index.store_count(conn, workspace, len(sealed))
    finally:
        conn.close()


def _corpus_files(workspace: str, left_out: list[str] | None = None) -> list[tuple[str, str]]:
    """``(absolute path, workspace-relative path)`` of each ``.md`` corpus file.

    A link, to a folder or to a file, and a file whose real path is outside the workspace are left out and named in
    *left_out*: sealing one would seal data that the workspace's rotation does not reach.
    """
    root = os.path.abspath(workspace)
    real_root = os.path.realpath(root)
    out: list[tuple[str, str]] = []
    skipped = left_out if left_out is not None else []
    for d in CORPUS_DIRS:
        dir_path = os.path.join(root, d)
        if os.path.islink(dir_path):
            skipped.append(d)
            continue
        if not os.path.isdir(dir_path):
            continue
        for base, dirs, files in os.walk(dir_path):
            skipped.extend(
                os.path.relpath(os.path.join(base, x), root).replace(os.sep, "/") for x in dirs if os.path.islink(os.path.join(base, x))
            )
            for fname in sorted(files):
                if fname.endswith(".md"):
                    path = os.path.join(base, fname)
                    rel = os.path.relpath(path, root).replace(os.sep, "/")
                    if os.path.islink(path) or not os.path.realpath(path).startswith(real_root + os.sep):
                        skipped.append(rel)
                        continue
                    out.append((path, rel))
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
            remove_derived(workspace, rel, block_ids(workspace, rel, blocks), em)
        except Exception as exc:
            _log.warning("encrypt_workspace_failed", path=path, error=type(exc).__name__)
            failed += 1
    return sealed, failed


def seal_one(workspace: str, em: Any, path: str, rel: str, *, finish: bool = True) -> bool:
    """Seal the corpus file *path* (*rel* in the workspace); return False when it was sealed already.

    The one way a corpus file is sealed: the key of *em* is checked, the derived rows of the file and of its blocks
    are removed, the file is sealed, and the sealed bytes must open to the text that was read. With *finish*, the
    sealed files are counted and the index's freed bytes dropped (the seal run does that once, at its end).
    """
    from .encryption import has_magic

    with key_check.sealing(em):
        key_check.refuse(em)
        with open_bytes(path) as fh:
            plain = fh.read()
        if has_magic(plain):
            return False
        if finish:
            _said_unfinished(workspace)
        remove_derived(workspace, rel, block_ids(workspace, rel, sealed_refusing_reader(path)), em)
        em.encrypt_file(path)
        if em.decrypt_file(path) != plain:
            raise ValueError(f"{os.path.basename(path)!r} changed while it was sealed: run the seal again")
        if finish:
            _record_sealed(workspace, [r for p, r in _corpus_files(workspace) if sealed_index.is_sealed(p)])
            scrub(workspace)
    return True


def seal_workspace(workspace: str, em: Any) -> dict[str, Any]:
    """Remove, then seal, each plain corpus file; then the last pass, the record and the scrub.

    The run holds the workspace's rotation lock, and the key of *em* is checked
    before anything is removed: a manager that does not hold the workspace's key
    now writes nothing, and each plain file counts in ``failed``.
    """
    encrypted = skipped = failed = 0
    with key_check.sealing(em):
        refused = key_check.problem(em)
        if refused is not None:
            files = _corpus_files(workspace)
            skipped = sum(1 for path, _rel in files if sealed_index.is_sealed(path))
            _log.warning("encrypt_workspace_refused", reason=refused)
            return {"encrypted": 0, "skipped": skipped, "failed": len(files) - skipped}
        left_out: list[str] = []
        unfinished = _said_unfinished(workspace)
        for path, rel in _corpus_files(workspace, left_out):
            try:
                if seal_one(workspace, em, path, rel, finish=False):
                    encrypted += 1
                else:
                    skipped += 1
            except Exception as exc:
                _log.warning("encrypt_workspace_failed", path=path, error=type(exc).__name__)
                failed += 1
        sealed, late = last_pass(workspace, em)
        gone = _purge_gone(workspace)
        late += gone
        if not gone:  # an index that cannot be read takes no count
            _record_sealed(workspace, sealed)
        incomplete = None
        try:
            scrub(workspace)
        except ScrubIncomplete as exc:
            incomplete, late = str(exc), late + 1
    report: dict[str, Any] = {"encrypted": encrypted, "skipped": skipped, "failed": failed + late}
    if incomplete:
        report["incomplete"] = incomplete
    if unfinished:
        report["index"] = UNFINISHED
    if left_out:  # named, never sealed: a link, or a file outside the workspace
        _log.warning("encrypt_workspace_left_out", paths=sorted(left_out))
        report["left_out"] = sorted(left_out)
    return report


__all__ = ["ScrubIncomplete", "block_ids", "last_pass", "remove_derived", "scrub", "seal_one", "seal_workspace"]

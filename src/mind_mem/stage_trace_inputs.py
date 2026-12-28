# Copyright 2026 STARGA, Inc.
"""What a trace run reads, by content: the workspace copy and the inputs outside it.

Each query runs on a copy that holds the content of every link, never the
link, so a linked state folder (a linked ledger, say) is written in the copy
and never in the source, and no query sees the writes of an earlier one. A
link that cannot be copied (one that points nowhere, a loop, or a pipe, a
device or a socket behind it) makes the run unverified with a reason: a pipe
is never opened, so the run cannot hang on it.

The corpus fingerprint walks the tree the same way, so it covers what the copy
holds. A retrieval input that the configuration places outside the workspace
is fingerprinted by its content and joined to the config fingerprint, so an
edited external index shows as "inputs differ". The configuration keys that
can name such an input, and what the run does for each:

* ``recall.index_path`` (the local vector index folder): its tree, or "absent".
* ``recall.sqlite_vec_db`` (the sqlite-vec database): the file and its ``-wal``.
* ``recall.model`` with the local provider, for a query with no vector of its
  own: the model folder when the name is a path; a model known only by name
  lives in a download cache that the run does not fingerprint, so such a query
  is unverified.
* ``recall.cross_encoder.model``, when a reranker can run: the model folder
  when the name is a path. A query that another reranker put in order is
  unverified (:mod:`stage_trace_rerank`).
* ``recall.provider`` ``pinecone``, ``qdrant`` or ``postgres``, and a query with no vector of
  its own under ``llama_cpp`` or ``ollama``: a service that the run cannot
  fingerprint, so the run, or that query, is unverified.
* ``block_store.backend`` that is a database: the copy of the folder does not
  hold the blocks, and a search on it would read and write the live database,
  so no query is run.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from collections.abc import Iterator
from typing import Any


class InputRefused(Exception):
    """A retrieval input that the run cannot copy or fingerprint; the message is the reason."""


_REMOTE_STORES = frozenset({"pinecone", "qdrant", "postgres"})
_EMBED_SERVICES = frozenset({"llama_cpp", "ollama"})


def walk(root: str) -> Iterator[tuple[str, str, str]]:
    """Each ``(relative path, "dir" or "file", real path)`` under *root*, links followed, in sorted order.

    Raises :class:`InputRefused` for a link that points nowhere, a directory
    that holds a link to itself or to a folder above it, and anything that is
    neither a regular file nor a directory.
    """
    yield from _walk(root, "", (os.path.realpath(root),))


def _walk(path: str, rel: str, above: tuple[str, ...]) -> Iterator[tuple[str, str, str]]:
    for entry in sorted(os.scandir(path), key=lambda e: e.name):
        child = f"{rel}/{entry.name}" if rel else entry.name
        real = os.path.realpath(entry.path)
        try:
            mode = os.stat(entry.path).st_mode
        except OSError as exc:
            kind = "a link that points nowhere" if entry.is_symlink() else type(exc).__name__
            raise InputRefused(f"the workspace holds an entry that cannot be read ({kind})") from exc
        if stat.S_ISDIR(mode):
            if real in above:
                raise InputRefused("the workspace holds a link loop")
            yield child, "dir", real
            yield from _walk(entry.path, child, (*above, real))
        elif stat.S_ISREG(mode):
            yield child, "file", real
        else:
            raise InputRefused("the workspace holds an entry that is not a regular file or a folder")


def copy(source: str, target: str) -> None:
    """Copy the content of *source* into the new folder *target*; links become what they point to."""
    os.makedirs(target, mode=0o700)
    for rel, kind, real in walk(source):
        dest = os.path.join(target, *rel.split("/"))
        if kind == "dir":
            os.makedirs(dest, mode=0o700, exist_ok=True)
        else:
            shutil.copyfile(real, dest)


def tree_sha256(root: str, *, skip: frozenset[str] = frozenset()) -> str:
    """SHA-256 over every file under *root* (relative path, size, bytes), links followed, in sorted order."""
    digest = hashlib.sha256()
    files = sorted((rel, real) for rel, kind, real in walk(root) if kind == "file" and rel not in skip)  # by the whole path
    for rel, real in files:
        digest.update(os.fsencode(rel) + f"\t{os.path.getsize(real)}\n".encode())  # a name need not be UTF-8
        with open(real, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _outside(workspace: str, value: Any) -> str | None:
    """The real path that *value* names when it lies outside *workspace*, else None."""
    if not isinstance(value, str) or not value:
        return None
    real = os.path.realpath(os.path.join(workspace, value))
    root = os.path.realpath(workspace)
    return None if real == root or real.startswith(root.rstrip(os.sep) + os.sep) else real


def _path_sha256(path: str) -> str:
    try:
        if os.path.isdir(path):
            return "tree " + tree_sha256(path)
        if os.path.isfile(path):
            return "file " + _file_sha256(path)
    except OSError as exc:
        raise InputRefused(f"an external retrieval input cannot be read ({type(exc).__name__})") from exc
    if os.path.lexists(path):
        raise InputRefused("an external retrieval input is not a regular file or a folder")
    return "absent"


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def store_problem(workspace: str, config: dict[str, Any]) -> str | None:
    """Why no query of *workspace* can run on a copy: its blocks are in a database. Else None."""
    from .path_redact import config_value
    from .storage import _MARKDOWN_BACKENDS, _backend_name

    name = _backend_name(workspace, config)
    return None if name in _MARKDOWN_BACKENDS else f"the blocks are in a database ({config_value(name)}), which a copy does not hold"


def _model_folder(name: Any) -> str | None:
    """The real path of the folder that a model library loads for *name*, or None for a name that is no folder.

    The library reads a relative name from the folder of the process, not from the workspace.
    """
    return os.path.realpath(name) if isinstance(name, str) and name and os.path.isdir(name) else None


def reranker_folder(recall_cfg: dict[str, Any]) -> str | None:
    """The folder that the configuration names as the model of the reranker, or None."""
    from .cross_encoder_reranker import ce_model_args

    return _model_folder(ce_model_args(recall_cfg.get("cross_encoder")).get("model"))


def _reranker_can_run(recall_cfg: dict[str, Any]) -> bool:
    section = recall_cfg.get("cross_encoder")
    return isinstance(section, dict) and bool(section.get("enabled", False) or section.get("auto_enable", True))


def external_lines(workspace: str, recall_cfg: dict[str, Any]) -> list[str]:
    """One line per retrieval input that the configuration places outside *workspace*, with its fingerprint.

    Raises :class:`InputRefused` when the store is a remote service, or an input cannot be read.
    """
    provider = str(recall_cfg.get("provider", "local"))
    if provider in _REMOTE_STORES:
        raise InputRefused(f"the vector store is a remote service ({provider}) that the run cannot fingerprint")
    lines = []
    index = _outside(workspace, recall_cfg.get("index_path"))
    if index is not None:
        lines.append(f"recall.index_path\t{_path_sha256(index)}")
    vec_db = _outside(workspace, recall_cfg.get("sqlite_vec_db"))
    if vec_db is not None:
        lines.append(f"recall.sqlite_vec_db\t{_path_sha256(vec_db)}\t{_path_sha256(vec_db + '-wal')}")
    reranker = _outside(workspace, reranker_folder(recall_cfg)) if _reranker_can_run(recall_cfg) else None
    if reranker is not None:
        lines.append(f"recall.cross_encoder.model\t{_path_sha256(reranker)}")
    return lines


def embedder_problem(workspace: str, recall_cfg: dict[str, Any]) -> str | None:
    """Why a query with no vector of its own cannot be traced as verified, or None; also its model line."""
    provider = str(recall_cfg.get("provider", "local"))
    if provider in _EMBED_SERVICES:
        return f"the query embedder is a service ({provider}) that the run cannot fingerprint: give the query its own vector"
    return None


def model_line(workspace: str, recall_cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    """``(line, problem)`` for the embedding model that a query with no vector of its own uses."""
    problem = embedder_problem(workspace, recall_cfg)
    if problem is not None:
        return None, problem
    folder = _model_folder(recall_cfg.get("model"))
    if folder is not None:
        return (None if _outside(workspace, folder) is None else f"recall.model\t{_path_sha256(folder)}"), None
    return None, "the embedding model is known only by name, so its files are not fingerprinted: give the query its own vector"


__all__ = [
    "InputRefused",
    "copy",
    "embedder_problem",
    "external_lines",
    "model_line",
    "reranker_folder",
    "store_problem",
    "tree_sha256",
    "walk",
]

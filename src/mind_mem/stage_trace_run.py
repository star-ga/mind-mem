# Copyright 2026 STARGA, Inc.
"""Run a query set through the hybrid serving door and write its stage trace.

Each query runs on its OWN fresh copy of the workspace. Recall writes state
that later ranking reads (access counts, calibration weights, co-retrieval
boosts), so one shared copy would make a later query depend on the earlier
ones. The process-wide intent router is rebound to that copy for the query
for the same reason. A trace run is an ordinary hybrid recall through the MCP
``recall`` door: it attests and appends its ledger rows like any other, on the
copy, and nothing is written to the source workspace.

A query that carries its own ``vector`` is embedded as exactly that vector,
whichever provider the index names, so the dense leg needs no model; the
vector is part of the query file and so of ``query_set_sha256``. A query
without one uses the configured embedder, and is unverified when a provider
answered whose model the run cannot fingerprint. The same holds for a query
that a reranker of such a model put in order (:mod:`stage_trace_rerank`).

The query file is JSON::

    {"scoring_instant": "YYYY-MM-DD", "limit": 10,
     "queries": [{"qid": "q01", "text": "...", "vector": [0.25, ...]}]}

The query text is not stored in the trace; each query is named by its qid and
the SHA-256 of its text.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sqlite3
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

from . import stage_trace_inputs as inputs
from . import stage_trace_rerank
from .file_share import atomic_write
from .stage_trace import SCHEMA, VECTOR_STAGES, Recorder, document_sha256, file_sha256, query_record, recording, score_bits
from .stage_trace_schema import MAX_FILE_BYTES

_LOCK = threading.Lock()
_CONFIG_NAME = "mind-mem.json"
_BLOCK_HEADER = re.compile(r"^\[[^\]\n]+\]\s*$", re.MULTILINE)
DIM_PROBE = 32


class QueryFileError(ValueError):
    """The query file cannot be read as a query set."""


class TraceTooLarge(ValueError):
    """The trace document is larger than trace-diff reads; nothing is written."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_queries(path: str) -> tuple[dict[str, Any], bytes]:
    """Parse and check the query file; return it and its bytes."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QueryFileError(f"cannot read the query file: {type(exc).__name__}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("queries"), list):
        raise QueryFileError('the query file must be an object with a "queries" list')
    for q in doc["queries"]:
        if not isinstance(q, dict) or not isinstance(q.get("qid"), str) or not isinstance(q.get("text"), str):
            raise QueryFileError('each query needs a string "qid" and a string "text"')
        vec = q.get("vector")
        if vec is not None and (not isinstance(vec, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vec)):
            raise QueryFileError(f'query {q["qid"]}: "vector" must be a list of numbers')
    instant = doc.get("scoring_instant")
    if instant is not None and not isinstance(instant, str):
        raise QueryFileError('"scoring_instant" must be a YYYY-MM-DD string')
    limit = doc.get("limit", 10)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise QueryFileError('"limit" must be a positive integer')
    return doc, raw


def _versions() -> dict[str, str]:
    try:
        import numpy

        numpy_version = str(numpy.__version__)
    except ImportError:
        numpy_version = "absent"
    libc = "-".join(part for part in platform.libc_ver() if part) or "unknown"
    return {"python": platform.python_version(), "numpy": numpy_version, "sqlite": sqlite3.sqlite_version, "libc": libc}


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("mind-mem")
    except Exception:  # noqa: BLE001 - an uninstalled checkout has no metadata
        return "unknown"


@contextmanager
def _query_vector(q: dict[str, Any], recorder: Recorder | None = None) -> Iterator[None]:
    """Embed the text of the query *q* as its own vector, through every provider that the index can ask.

    Any other text, and a query with no vector, goes to the real embedder, and *recorder* is marked when that is one
    whose model the run cannot fingerprint. Only the vector is given: the search still checks the model of the index.
    """
    from .recall_vector import VectorBackend

    given = q.get("vector")
    fixed = None if given is None else [float(v) for v in given]

    def with_vector(real: Any, provider: str | None) -> Any:
        """*real* for one provider; None where the run fingerprints the files of the model."""

        def embed(self: Any, texts: list[str]) -> list[list[float]]:
            if fixed is not None and list(texts) == [q["text"]]:
                return [list(fixed)]
            vectors: list[list[float]] = real(self, texts)
            if recorder is not None and fixed is not None:
                recorder.mark("another text than the query was embedded, by a model that the run does not fingerprint")
            elif recorder is not None and provider is not None:
                recorder.mark(
                    f"the query was embedded by {provider}, whose model the run cannot fingerprint: give the query its own vector"
                )
            return vectors

        return embed

    with mock.patch.multiple(
        VectorBackend,
        embed=with_vector(VectorBackend.embed, None),
        embed_ollama=with_vector(VectorBackend.embed_ollama, "ollama"),
        embed_llama_cpp=with_vector(VectorBackend.embed_llama_cpp, "llama_cpp"),
        embed_fastembed=with_vector(VectorBackend.embed_fastembed, "fastembed"),
    ):
        yield


@contextmanager
def _fresh_router(copy: str) -> Iterator[None]:
    """Rebind the process-wide intent router to *copy*, so its statistics stay in the copy."""
    from . import intent_router

    with mock.patch.object(intent_router, "_router", intent_router.IntentRouter(workspace=copy)):
        yield


def _degraded(marker: Any) -> str:
    """Why a leg of the search did not do its work, in the fixed words of the search."""
    return f"leg degraded: {marker.get('leg')} ({marker.get('reason')})" if isinstance(marker, dict) else "leg degraded"


def _run_one(workspace: str, q: dict[str, Any], instant: str | None, limit: int, held: str | None) -> dict[str, Any]:
    from .mcp.infra.workspace import use_workspace
    from .mcp.tools import recall as recall_tool
    from .workspace_handles import release_workspace

    qid, qsha = q["qid"], _sha256_bytes(q["text"].encode("utf-8"))
    recorder = Recorder()
    with tempfile.TemporaryDirectory(prefix="mm-stage-trace-") as tmp:
        copy = os.path.join(tmp, "workspace")
        try:
            inputs.copy(workspace, copy)
        except (inputs.InputRefused, OSError) as exc:
            why = str(exc) if isinstance(exc, inputs.InputRefused) else f"the workspace cannot be copied ({type(exc).__name__})"
            return query_record(qid, qsha, None, status="unverified", reason=why)
        try:
            watch = stage_trace_rerank.watched(recorder)
            with _LOCK, _fresh_router(copy), _query_vector(q, recorder), watch, use_workspace(copy), recording(recorder):
                raw = recall_tool.recall(q["text"], limit=limit, backend="hybrid", scoring_instant=instant)
            envelope = json.loads(raw)
            if not isinstance(envelope, dict) or not isinstance(envelope.get("results"), list):
                raise TypeError("the serving door returned no result list")
        except Exception as exc:  # noqa: BLE001 - the type name is the record; the message may hold workspace text
            return query_record(qid, qsha, None, status="crashed", reason=type(exc).__name__)
        finally:
            release_workspace(copy)  # its cached handles close, and its record goes, before the folder is removed
    recorder.add("final", envelope["results"])
    status, reason = "ok", None
    if not instant:
        status, reason = "unverified", "scoring_instant not pinned"
    elif held is not None:
        status, reason = "unverified", held
    elif recorder.unverified:  # a fan-out first: its sub-searches can degrade a leg on their own
        status, reason = "unverified", recorder.unverified[0]
    elif envelope.get("backend") != "hybrid":
        status, reason = "unverified", f"served backend {envelope.get('backend')!r}, not hybrid"
    elif envelope.get("degraded"):
        status, reason = "unverified", _degraded(envelope["degraded"])
    elif [s for s in VECTOR_STAGES if s not in recorder.stages]:
        status, reason = "unverified", "the vector leg did not run: " + ", ".join(s for s in VECTOR_STAGES if s not in recorder.stages)
    return query_record(qid, qsha, recorder, status=status, reason=reason)


def _block_count(workspace: str) -> int:
    """The blocks of every Markdown file, links followed as the copy follows them; 0 when the copy is refused."""
    count = 0
    try:
        for rel, kind, real in inputs.walk(workspace):
            if kind == "file" and rel.endswith(".md"):
                with open(real, encoding="utf-8", errors="replace") as fh:
                    count += len(_BLOCK_HEADER.findall(fh.read()))
    except (inputs.InputRefused, OSError):
        return 0  # every query of the run is unverified then
    return count


def _probe(name: str, domain: str, bits: list[str]) -> dict[str, Any]:
    digest = hashlib.sha256()
    for b in bits:  # one bit string at a time: no joined copy of the list
        digest.update(f"{b}\n".encode())
    return {"probe": name, "domain": domain, "count": len(bits), "bits": bits, "sha256": digest.hexdigest()}


def _probe_log(blocks: int) -> dict[str, Any]:
    """The bits of ``math.log`` at every argument of the scan leg's IDF on the whole corpus: N blocks, df = 0..N.

    B + 1 values, not the B(B + 3)/2 of every N up to B, so the probe grows with the corpus and no faster.
    """
    bits = [score_bits(math.log((blocks - df + 0.5) / (df + 0.5) + 1)) for df in range(blocks + 1)]
    return _probe("probe.log", f"log((N - df + 0.5) / (df + 0.5) + 1), N = {blocks} (the corpus), df = 0..N", bits)


def _probe_vector(seed: int) -> list[float]:
    """A non-dyadic vector: components are integers over 199, so no product is exact."""
    return [((seed * 131 + j * 61) % 199 - 99) / 199.0 for j in range(DIM_PROBE)]


def _probe_cosine(queries: int, blocks: int) -> dict[str, Any]:
    """The bits of every query-block similarity on a second, non-dyadic vector set (report only)."""
    from .recall_vector import VectorBackend

    cosine = VectorBackend.cosine_similarity
    pairs = [(q, b) for q in range(1, queries + 1) for b in range(1, blocks + 1)]
    bits = [score_bits(cosine(None, _probe_vector(q), _probe_vector(1000 + b))) for q, b in pairs]  # type: ignore[arg-type]
    return _probe("probe.cosine", f"cosine of {queries} x {blocks} non-dyadic {DIM_PROBE}-d vectors", bits)


def _parsed(config_bytes: bytes) -> dict[str, Any]:
    try:
        config = json.loads(config_bytes.decode("utf-8")) if config_bytes else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        config = {}
    return config if isinstance(config, dict) else {}


def _fingerprints(workspace: str, config_bytes: bytes, queries: list[dict[str, Any]]) -> tuple[str, str, str | None, str | None]:
    """``(config_sha256, corpus_sha256, a reason that holds every query, a reason that holds a query with no vector)``.

    The config fingerprint is that of the file's bytes alone when no retrieval
    input lies outside the workspace, so a trace with none keeps its value.
    """
    held: str | None = None
    try:
        corpus = inputs.tree_sha256(workspace, skip=frozenset({_CONFIG_NAME}))
    except (inputs.InputRefused, OSError) as exc:
        held = str(exc) if isinstance(exc, inputs.InputRefused) else f"the workspace cannot be read ({type(exc).__name__})"
        corpus = _sha256_bytes(held.encode("utf-8"))
    section = _parsed(config_bytes).get("recall")
    recall_cfg: dict[str, Any] = section if isinstance(section, dict) else {}
    lines: list[str] = []
    embed_held: str | None = None
    try:
        lines = inputs.external_lines(workspace, recall_cfg)
        if any(q.get("vector") is None for q in queries):
            line, embed_held = inputs.model_line(workspace, recall_cfg)
            lines += [line] if line else []
    except inputs.InputRefused as exc:
        held = held or str(exc)
    config_sha = _sha256_bytes(config_bytes if not lines else config_bytes + b"\n\0external\n" + "\n".join(lines).encode("utf-8"))
    return config_sha, corpus, held, embed_held


def run_trace(workspace: str, queries_path: str) -> dict[str, Any]:
    """Trace every query of *queries_path* against *workspace*; return the trace document."""
    doc_q, raw = load_queries(queries_path)
    instant = doc_q.get("scoring_instant")
    limit = int(doc_q.get("limit", 10))
    config_path = os.path.join(workspace, _CONFIG_NAME)
    config_bytes = b""
    if os.path.isfile(config_path):
        with open(config_path, "rb") as fh:
            config_bytes = fh.read()
    config_sha, corpus_sha, held, embed_held = _fingerprints(workspace, config_bytes, doc_q["queries"])
    away = inputs.store_problem(workspace, _parsed(config_bytes))
    records: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for q in doc_q["queries"]:
        why = "duplicate qid" if q["qid"] in seen_qids else away
        if why is not None:
            records.append(query_record(q["qid"], _sha256_bytes(q["text"].encode("utf-8")), None, status="unverified", reason=why))
            continue
        seen_qids.add(q["qid"])
        records.append(_run_one(workspace, q, instant, limit, held or (embed_held if q.get("vector") is None else None)))
    lexical = sorted({r["lexical"] for r in records if r["lexical"]})
    blocks = _block_count(workspace)
    probes = [_probe_cosine(len(doc_q["queries"]), blocks)]
    if "scan" in lexical:
        probes.insert(0, _probe_log(blocks))
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "path": "reference",
        "arch": platform.machine(),
        "versions": _versions(),
        "package_version": _package_version(),
        "lexical": lexical[0] if len(lexical) == 1 else ("mixed" if lexical else None),
        "inputs": {
            "corpus_sha256": corpus_sha,
            "query_set_sha256": _sha256_bytes(raw),
            "config_sha256": config_sha,
            "scoring_instant": instant,
        },
        "queries": records,
        "probes": probes,
    }
    doc["file_sha256"] = file_sha256(doc)
    doc["document_sha256"] = document_sha256(doc)
    return doc


def dumps_trace(doc: dict[str, Any]) -> str:
    """The trace document as JSON with one query and one probe per line, keys sorted."""
    parts = []
    for key in sorted(doc):
        value = doc[key]
        if key in ("queries", "probes") and isinstance(value, list) and value:
            rows = ",\n".join("  " + json.dumps(item, sort_keys=True) for item in value)
            parts.append(f" {json.dumps(key)}: [\n{rows}\n ]")
        else:
            parts.append(f" {json.dumps(key)}: {json.dumps(value, sort_keys=True)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def write_trace(doc: dict[str, Any], out_path: str) -> None:
    """Write *doc* for its owner only; raise :class:`TraceTooLarge`, writing nothing, when trace-diff would refuse it for its size."""
    data = dumps_trace(doc).encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise TraceTooLarge(
            f"the trace is larger than {MAX_FILE_BYTES} bytes ({len(data)}), so trace-diff would refuse it; nothing was written"
        )
    atomic_write(out_path, data)


__all__ = ["QueryFileError", "TraceTooLarge", "dumps_trace", "load_queries", "run_trace", "write_trace"]

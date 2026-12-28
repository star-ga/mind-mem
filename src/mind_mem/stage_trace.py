# Copyright 2026 STARGA, Inc.
"""Recall stage trace: what each stage of the hybrid pipeline handed on, as hashes.

A trace run binds a :class:`Recorder`; the pipeline then reports the ordered
output of each stage through :func:`seen`, which returns its argument
unchanged. With no recorder bound, :func:`seen`, :func:`carry`,
:func:`fan_out` and :func:`service` read one context variable and return: no list is built, no
clock is read and no log line is written, so a serve that is not traced pays
one lookup per stage.

Stages, in the fixed order a trace file lists them::

    normalise, retrieve.bm25, retrieve.vector, admit.bm25, admit.vector,
    fuse, rerank, final

``normalise`` is the token list the lexical leg consumes; ``retrieve.*`` is
each leg's list as its worker returned it (a leg drops the rows whose block it
may not serve, so a withheld block is there only when it was withheld after the
leg read it); ``admit.*`` is that list after the admission filter (which runs
before fusion); ``fuse`` and ``rerank`` are the
fused list before and after the reranker; ``final`` is the served list, which
the runner records from what the serving door returns.

Each stage is written as ``count``, ``order_sha256`` (SHA-256 over every id
followed by "\\n") and ``score_sha256`` (SHA-256 over every
``id TAB bits`` line, where *bits* is the 16 lower-case hex digits of the
score's IEEE-754 binary64 value, big-endian, with -0.0 written as +0.0, and
``nan``, ``inf`` or ``-inf`` for a non-finite score). Both hashes cover the
full list; only the stored ``ids`` and ``scores`` stop at :data:`STORED_CAP`.

A query whose trace cannot be compared is ``unverified`` with a reason: a
stage recorded twice, a fan-out, a degraded leg, a vector leg that did not
run, a model that the run cannot fingerprint, a reranker that was due and did
not run, a non-finite score, or an
id or token that is empty, not a string, or holds a newline or a tab (the
line encoding would not be injective for it).
"""

from __future__ import annotations

import hashlib
import math
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, TypeVar

SCHEMA = "mind-mem.stage-trace/1"
STAGES: tuple[str, ...] = (
    "normalise",
    "retrieve.bm25",
    "retrieve.vector",
    "admit.bm25",
    "admit.vector",
    "fuse",
    "rerank",
    "final",
)
STORED_CAP = 256
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

T = TypeVar("T")


class Recorder:
    """The stage outputs of one traced query. Safe to feed from two threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stages: dict[str, tuple[list[Any], list[Any] | None]] = {}
        self.twice: list[str] = []
        self.unverified: list[str] = []
        self.lexical: str | None = None

    def add(self, stage: str, items: Sequence[Any], lexical: str | None = None) -> None:
        if stage == "normalise":
            ids: list[Any] = list(items)
            scores: list[Any] | None = None
        else:
            ids = [item.get("_id") if isinstance(item, dict) else None for item in items]
            scores = [item.get("score") if isinstance(item, dict) else None for item in items]
        with self._lock:
            if lexical is not None:
                self.lexical = lexical
            if stage in self.stages:
                # The text leg reads on with the same words when withheld rows took the places: that is one stage.
                if stage != "normalise" or self.stages[stage][0] != ids:
                    self.twice.append(stage)
                return
            self.stages[stage] = (ids, scores)

    def mark(self, reason: str) -> None:
        with self._lock:
            if reason not in self.unverified:
                self.unverified.append(reason)


_ACTIVE: ContextVar[Recorder | None] = ContextVar("mind_mem_stage_trace", default=None)


@contextmanager
def recording(recorder: Recorder) -> Iterator[Recorder]:
    """Bind *recorder* in this thread for the duration of the block."""
    token = _ACTIVE.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.reset(token)


def seen(stage: str, items: T, lexical: str | None = None) -> T:
    """Record *items* as the output of *stage* when a recorder is bound; return *items*."""
    recorder = _ACTIVE.get()
    if recorder is not None:
        recorder.add(stage, items, lexical)  # type: ignore[arg-type]
    return items


def carry(func: Callable[..., T]) -> Callable[..., T]:
    """Hand the bound recorder to the worker that will run *func*.

    Captured HERE, in the submitting thread: a pool worker starts in a fresh
    context, and ``request_context.bind_current`` carries only the request
    context, not this recorder. Returns *func* unchanged when nothing is bound.
    """
    recorder = _ACTIVE.get()
    if recorder is None:
        return func

    @wraps(func)
    def _carried(*args: Any, **kwargs: Any) -> T:
        with recording(recorder):
            return func(*args, **kwargs)

    return _carried


def fan_out(queries: Sequence[Any]) -> int:
    """Mark a traced query that fans out into sub-searches; return ``len(queries)``."""
    recorder = _ACTIVE.get()
    if recorder is not None:
        recorder.mark("fan-out not traced")
    return len(queries)


def service(url: T) -> T:
    """Mark a traced query whose text leg a model service puts in order; return *url*."""
    recorder = _ACTIVE.get()
    if recorder is not None:
        recorder.mark("the text leg was reranked by a model service that the run cannot fingerprint")
    return url


def score_bits(score: float) -> str:
    """The 16 hex digits of *score*'s binary64 bits, or ``nan`` / ``inf`` / ``-inf``."""
    if math.isnan(score):
        return "nan"
    if math.isinf(score):
        return "inf" if score > 0 else "-inf"
    return struct.pack(">d", 0.0 if score == 0 else score).hex()


def _encodable(value: Any) -> bool:
    return isinstance(value, str) and value != "" and "\n" not in value and "\t" not in value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def encode_stage(stage: str, ids: Sequence[Any], scores: Sequence[Any] | None) -> tuple[dict[str, Any], str | None]:
    """One stage entry of a trace file, and the reason it is unverified (or None)."""
    problem: str | None = None
    what = "token" if stage == "normalise" else "id"
    clean_ids: list[str] = []
    for value in ids:
        if not _encodable(value):
            problem = problem or f"{what} not encodable at {stage}"
            value = repr(value).replace("\n", "\\n").replace("\t", "\\t") or "''"
        clean_ids.append(value)
    order = hashlib.sha256("".join(f"{i}\n" for i in clean_ids).encode("utf-8")).hexdigest()
    bits: list[str] | None = None
    score_sha = _EMPTY_SHA256
    if scores is not None:
        bits = []
        for value in scores:
            if not _is_number(value):
                problem = problem or f"missing score at {stage}"
                bits.append("none")
                continue
            b = score_bits(float(value))
            if b in ("nan", "inf", "-inf"):
                problem = problem or f"non-finite score at {stage}"
            bits.append(b)
        lines = "".join(f"{i}\t{b}\n" for i, b in zip(clean_ids, bits))
        score_sha = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    entry: dict[str, Any] = {
        "stage": stage,
        "count": len(clean_ids),
        "ids": clean_ids[:STORED_CAP],
        "scores": None if bits is None else bits[:STORED_CAP],
        "truncated": len(clean_ids) > STORED_CAP,
        "order_sha256": order,
        "score_sha256": score_sha,
    }
    return entry, problem


def query_record(qid: str, query_sha256: str, recorder: Recorder | None, *, status: str, reason: str | None) -> dict[str, Any]:
    """The trace-file record of one query; a stage problem turns ``ok`` into ``unverified``."""
    stages: list[dict[str, Any]] = []
    if recorder is not None:
        for stage in STAGES:
            if stage not in recorder.stages:
                continue
            entry, problem = encode_stage(stage, *recorder.stages[stage])
            stages.append(entry)
            if problem and status == "ok":
                status, reason = "unverified", problem
        if status == "ok" and recorder.twice:
            status, reason = "unverified", f"stage recorded twice: {recorder.twice[0]}"
        if status == "ok" and recorder.unverified:
            status, reason = "unverified", recorder.unverified[0]
    return {
        "qid": qid,
        "query_sha256": query_sha256,
        "status": status,
        "reason": reason,
        "lexical": recorder.lexical if recorder is not None else None,
        "stages": stages,
    }


INPUT_KEYS: tuple[str, ...] = ("corpus_sha256", "query_set_sha256", "config_sha256", "scoring_instant")


def manifest_lines(doc: dict[str, Any]) -> list[str]:
    """The lines ``file_sha256`` covers: the inputs, then one line per stage.

    A query with no stage (a crash, say) contributes one line with stage
    ``-``, so its status is covered too. Nothing host-specific is in it, so an
    equal run has one digest on every CPU.
    """
    inputs = doc.get("inputs") or {}
    lines = [f"{key}\t{inputs.get(key) or ''}" for key in INPUT_KEYS]
    for q in doc.get("queries") or []:
        entries = q.get("stages") or []
        if not entries:
            lines.append(f"{q.get('qid')}\t{q.get('status')}\t-\t0\t-\t-")
        for e in entries:
            lines.append(
                f"{q.get('qid')}\t{q.get('status')}\t{e.get('stage')}\t{e.get('count')}\t{e.get('order_sha256')}\t{e.get('score_sha256')}"
            )
    return lines


def file_sha256(doc: dict[str, Any]) -> str:
    return hashlib.sha256(("\n".join(manifest_lines(doc)) + "\n").encode("utf-8")).hexdigest()


#: The stages of the vector leg: a query whose trace lacks either did not run the hybrid pipeline.
VECTOR_STAGES: tuple[str, ...] = ("retrieve.vector", "admit.vector")


#: The fields a trace document may hold, at each level. A field outside these
#: sets would sit outside ``document_sha256``, so the diff refuses the file.
DOC_KEYS = frozenset({"schema", "path", "arch", "lexical", "package_version", "versions", "inputs", "queries", "probes"})
DOC_KEYS |= {"file_sha256", "document_sha256"}
QUERY_KEYS = frozenset({"qid", "query_sha256", "status", "reason", "lexical", "stages"})
STAGE_KEYS = frozenset({"stage", "count", "order_sha256", "score_sha256", "ids", "scores", "truncated"})
PROBE_KEYS = frozenset({"probe", "domain", "count", "bits", "sha256"})
HEADER_KEYS: tuple[str, ...] = ("schema", "path", "arch", "lexical", "package_version")


def _field(value: Any) -> str:
    """One value as a manifest field: a type letter, then the value; tab, newline and backslash escaped."""
    if value is None:
        return "n"
    if isinstance(value, bool):
        return "b1" if value else "b0"
    if isinstance(value, int):
        return f"i{value}"
    if isinstance(value, float):
        return f"f{value!r}"
    text = str(value).replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")
    return f"s{text}"


def _fields(values: Sequence[Any] | None) -> str:
    """A list as its length, then one field per value; ``n`` for no list."""
    if values is None:
        return "n"
    return "\t".join([f"l{len(values)}", *(_field(v) for v in values)])


def document_lines(doc: dict[str, Any]) -> list[str]:
    """The lines ``document_sha256`` covers: the manifest, then every other field, as lines.

    No JSON form is hashed, so a trace writer in another language needs only
    this line form. Each field is written by :func:`_field`; the order is the
    manifest, the header keys, the versions sorted by name, then per query
    its own fields and its stages' ids and scores, then the probes.
    """
    lines = manifest_lines(doc)
    lines += [f"header\t{key}\t{_field(doc.get(key))}" for key in HEADER_KEYS]
    versions = doc.get("versions") or {}
    lines += [f"version\t{_field(key)}\t{_field(versions[key])}" for key in sorted(versions)]
    for q in doc.get("queries") or []:
        qid = _field(q.get("qid"))
        lines.append("\t".join(["query", qid, *(_field(q.get(k)) for k in ("query_sha256", "status", "reason", "lexical"))]))
        for e in q.get("stages") or []:
            lines.append(
                "\t".join(
                    ["stage", qid, _field(e.get("stage")), _field(e.get("truncated")), _fields(e.get("ids")), _fields(e.get("scores"))]
                )
            )
    for p in doc.get("probes") or []:
        lines.append("\t".join(["probe", *(_field(p.get(k)) for k in ("probe", "domain", "count", "sha256")), _fields(p.get("bits"))]))
    return lines


def document_sha256(doc: dict[str, Any]) -> str:
    """SHA-256 over :func:`document_lines`, the host fields included.

    ``file_sha256`` covers the manifest only, so two CPUs share it; this one
    also covers arch, versions, reasons, stored lists and probe bits, so a
    header edited after the run is caught.
    """
    return hashlib.sha256(("\n".join(document_lines(doc)) + "\n").encode("utf-8")).hexdigest()


def unknown_fields(doc: dict[str, Any]) -> list[str]:
    """Each field of *doc* outside the known sets, as a dotted name."""
    out = [k for k in doc if k not in DOC_KEYS]
    out += [f"inputs.{k}" for k in doc.get("inputs") or {} if k not in INPUT_KEYS]
    for q in doc.get("queries") or []:
        out += [f"queries.{k}" for k in q if k not in QUERY_KEYS]
        for e in q.get("stages") or []:
            out += [f"stages.{k}" for k in e if k not in STAGE_KEYS]
    out += [f"probes.{k}" for p in doc.get("probes") or [] for k in p if k not in PROBE_KEYS]
    return sorted(set(out))

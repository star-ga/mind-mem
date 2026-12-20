# Copyright 2026 STARGA, Inc.
"""Compare two recall stage traces: the first differing stage and its first differing item.

Exit codes: 0 ``equal``; 1 a difference; 2 ``unverified`` (the two files
cannot be compared honestly). An unverified pair never prints ``equal``:

* either file is unreadable, has another schema, fails its ``file_sha256``
  (the manifest) or its ``document_sha256`` (every other field, the host
  fields, reasons and probe bits included), holds a field that the document
  hash does not cover, or holds a stored list that does not match its hash;
* the two arguments are one path; ``--expect-arch`` is not met;
* two ``reference`` files name different python, numpy, sqlite or libc
  versions;
* the inputs differ, or ``scoring_instant`` is not pinned;
* a query id occurs twice, the query ids differ, or any query is crashed or
  unverified in either file;
* the total of compared ranked items (the larger count of each compared stage
  other than normalise, whose tokens are not ranked) is zero.

Stages are compared in the fixed order of :data:`~mind_mem.stage_trace.STAGES`.
A stage that one file holds and the other lacks is a difference AT that
stage. A difference after the stored part of a list (both hashes cover the
full list, the stored ``ids`` stop at 256) is reported as "beyond position
256", never as ``equal``. When ``rerank`` is equal and ``final`` differs, the
line names the post-rerank steps, because expansion, boosts, dedup, validity
and supersession run between the two.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from typing import Any

from .stage_trace import INPUT_KEYS, SCHEMA, STAGES, STORED_CAP, document_sha256, file_sha256, unknown_fields

_VERSION_KEYS = ("python", "numpy", "sqlite", "libc")


class Unverified(Exception):
    """The pair cannot be compared; the message is the reason."""


def _load(path: str, label: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Unverified(f"{label} is not a readable trace file ({type(exc).__name__})") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("queries"), list):
        raise Unverified(f"{label} is not a trace file")
    if doc.get("schema") != SCHEMA:
        raise Unverified(f"{label} has schema {doc.get('schema')!r}, not {SCHEMA}")
    problem = _shape_problem(doc)
    if problem:
        raise Unverified(f"{label} is not a trace file: {problem}")
    unknown = unknown_fields(doc)
    if unknown:
        raise Unverified(f"{label} has fields outside the document hash: {', '.join(unknown)}")
    if doc.get("file_sha256") != file_sha256(doc):
        raise Unverified(f"{label} fails its file_sha256")
    if doc.get("document_sha256") != document_sha256(doc):
        raise Unverified(f"{label} fails its document_sha256 (a field outside the manifest was changed)")
    for q in doc["queries"]:
        for e in q.get("stages") or []:
            if not e.get("truncated") and not _stored_matches(e):
                raise Unverified(f"{label} {q.get('qid')} {e.get('stage')}: the stored list does not match its hash")
    return doc


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _texts(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _stage_problem(where: str, e: Any) -> str | None:
    if not isinstance(e, dict):
        return f"{where} is {type(e).__name__}, not an object"
    if e.get("stage") not in STAGES:
        return f"{where} names no known stage"
    ids: Any = e.get("ids")
    scores: Any = e.get("scores")
    count: Any = e.get("count")
    truncated: Any = e.get("truncated")
    if not _texts(ids) or not (scores is None or _texts(scores)):
        return f"{where} holds ids or scores that are not lists of text"
    if not _is_count(count) or not isinstance(truncated, bool):
        return f"{where} holds a count that is not a whole number of 0 or more, or a truncated flag that is not true or false"
    if scores is not None and len(scores) != len(ids):
        return f"{where} holds {len(scores)} scores for {len(ids)} ids"
    if truncated != (count > STORED_CAP) or len(ids) != min(count, STORED_CAP):
        return f"{where} counts {count} items but stores {len(ids)} (truncated {truncated})"
    return None


def _shape_problem(doc: dict[str, Any]) -> str | None:
    """Why *doc* is not shaped as a trace file, or None."""
    for key in ("versions", "inputs"):
        if key in doc and not isinstance(doc[key], dict):
            return f"{key} is {type(doc[key]).__name__}, not an object"
    probes = doc.get("probes", [])
    if not isinstance(probes, list):
        return "probes is not a list"
    for n, q in enumerate(doc["queries"]):
        if not isinstance(q, dict) or not isinstance(q.get("stages"), list):
            return f"query {n + 1} is not an object with a list of stages"
        for m, e in enumerate(q["stages"]):
            problem = _stage_problem(f"query {n + 1} stage {m + 1}", e)
            if problem:
                return problem
    for n, p in enumerate(probes):
        if not isinstance(p, dict) or not _texts(p.get("bits")) or p.get("count") != len(p["bits"]):
            return f"probe {n + 1} is not an object whose count is the length of its list of bits"
    return None


def _stored_matches(e: dict[str, Any]) -> bool:
    ids = e.get("ids") or []
    if hashlib.sha256("".join(f"{i}\n" for i in ids).encode("utf-8")).hexdigest() != e.get("order_sha256"):
        return False
    scores = e.get("scores")
    if scores is None:
        return e.get("score_sha256") == hashlib.sha256(b"").hexdigest()
    lines = "".join(f"{i}\t{b}\n" for i, b in zip(ids, scores))
    return len(scores) == len(ids) and hashlib.sha256(lines.encode("utf-8")).hexdigest() == e.get("score_sha256")


def _bits_repr(bits: str | None) -> str:
    if bits is None:
        return "-"
    if bits in ("nan", "inf", "-inf", "none"):
        return bits
    try:
        return f"{bits} ({struct.unpack('>d', bytes.fromhex(bits))[0]!r})"
    except (ValueError, struct.error):
        return bits


def _check_pair(a: dict[str, Any], b: dict[str, Any], expect_arch: tuple[str, str] | None) -> None:
    if expect_arch is not None and (a.get("arch"), b.get("arch")) != expect_arch:
        raise Unverified(f"expected arch {expect_arch[0]},{expect_arch[1]}, found {a.get('arch')},{b.get('arch')}")
    if a.get("path") == "reference" and b.get("path") == "reference":
        va, vb = a.get("versions") or {}, b.get("versions") or {}
        for key in _VERSION_KEYS:
            if va.get(key) != vb.get(key):
                raise Unverified(f"{key} versions differ: {va.get(key)} | {vb.get(key)}")
    ia, ib = a.get("inputs") or {}, b.get("inputs") or {}
    for key in INPUT_KEYS:
        if ia.get(key) != ib.get(key):
            raise Unverified(f"inputs differ: {key}")
    if not ia.get("scoring_instant"):
        raise Unverified("scoring_instant not pinned")
    for label, doc in (("A", a), ("B", b)):
        qids = [q.get("qid") for q in doc["queries"]]
        if len(set(qids)) != len(qids):
            raise Unverified(f"a query id occurs twice in {label}")
        for q in doc["queries"]:
            if q.get("status") != "ok":
                raise Unverified(f"{q.get('qid')} in {label} is {q.get('status')} ({q.get('reason')})")
    if [q.get("qid") for q in a["queries"]] != [q.get("qid") for q in b["queries"]]:
        raise Unverified("the query ids differ")


def _first_item(ea: dict[str, Any], eb: dict[str, Any]) -> str:
    ia, ib = ea.get("ids") or [], eb.get("ids") or []
    sa, sb = ea.get("scores"), eb.get("scores")
    for pos in range(max(len(ia), len(ib))):
        id_a = ia[pos] if pos < len(ia) else None
        id_b = ib[pos] if pos < len(ib) else None
        bit_a = sa[pos] if sa is not None and pos < len(sa) else None
        bit_b = sb[pos] if sb is not None and pos < len(sb) else None
        if id_a != id_b or bit_a != bit_b:
            left = "(end of list)" if id_a is None else f"{id_a} {_bits_repr(bit_a)}"
            right = "(end of list)" if id_b is None else f"{id_b} {_bits_repr(bit_b)}"
            return f"position {pos + 1}: A {left} | B {right}"
    if ea.get("count") != eb.get("count"):
        return f"count A {ea.get('count')} | B {eb.get('count')}"
    return f"beyond position {STORED_CAP}"


def _bit_differences(ea: dict[str, Any] | None, eb: dict[str, Any] | None) -> int:
    if ea is None or eb is None:
        return int((ea or eb or {}).get("count", 0))
    pa = list(zip(ea.get("ids") or [], ea.get("scores") or [None] * len(ea.get("ids") or [])))
    pb = list(zip(eb.get("ids") or [], eb.get("scores") or [None] * len(eb.get("ids") or [])))
    return sum(1 for x, y in zip(pa, pb) if x != y) + abs(len(pa) - len(pb))


def compare(path_a: str, path_b: str, *, expect_arch: tuple[str, str] | None = None) -> tuple[int, list[str]]:
    """Compare two trace files; return the exit code and the lines to print."""
    try:
        if os.path.realpath(path_a) == os.path.realpath(path_b):
            raise Unverified("the two arguments are one path")
        a, b = _load(path_a, "A"), _load(path_b, "B")
        _check_pair(a, b, expect_arch)
    except Unverified as exc:
        return 2, [f"unverified: {exc}"]
    first: str | None = None
    per_query: list[str] = []
    stage_bits: dict[str, int] = dict.fromkeys(STAGES, 0)
    compared = items = 0
    for qa, qb in zip(a["queries"], b["queries"]):
        ma = {e["stage"]: e for e in qa.get("stages") or []}
        mb = {e["stage"]: e for e in qb.get("stages") or []}
        query_first: str | None = None
        for stage in STAGES:
            ea, eb = ma.get(stage), mb.get(stage)
            if ea is None and eb is None:
                continue
            compared += 1
            if stage != "normalise":  # tokens are not ranked items
                items += max(int((ea or {}).get("count") or 0), int((eb or {}).get("count") or 0))
            stage_bits[stage] += _bit_differences(ea, eb)
            if query_first is not None:
                continue
            if ea is None or eb is None:
                query_first = f"{qa['qid']} stage {stage}: missing in {'A' if ea is None else 'B'}"
            elif (ea["order_sha256"], ea["score_sha256"]) != (eb["order_sha256"], eb["score_sha256"]):
                note = ""
                if stage == "final" and "rerank" in ma and "rerank" in mb and ma["rerank"]["score_sha256"] == mb["rerank"]["score_sha256"]:
                    note = " (rerank equal: post-rerank steps)"
                what = "order" if ea["order_sha256"] != eb["order_sha256"] else "score"
                query_first = f"{qa['qid']} stage {stage}{note} {what} {_first_item(ea, eb)}"
        if query_first is not None:
            per_query.append(query_first)
            first = first or query_first
    if compared == 0 or items == 0:
        return 2, ["unverified: zero ranked items compared"]
    lines = [f"stage {s}: {n} items differ in bits" for s, n in stage_bits.items()]
    lines += _probe_lines(a, b)
    if first is None:
        return 0, [f"equal: {len(a['queries'])} queries, {compared} stages compared, {items} ranked items", *lines]
    head = [f"first difference: {first}", f"queries that differ: {len(per_query)} of {len(a['queries'])}"]
    return 1, head + [f"  {line}" for line in per_query] + lines


def _probe_lines(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    pa = {p.get("probe"): p for p in a.get("probes") or []}
    pb = {p.get("probe"): p for p in b.get("probes") or []}
    out = []
    for name in sorted(set(pa) | set(pb)):
        if name not in pa or name not in pb:
            out.append(f"probe {name}: only in {'A' if name in pa else 'B'} (report only)")
            continue
        xa, xb = pa[name].get("bits") or [], pb[name].get("bits") or []
        if len(xa) != len(xb):
            out.append(f"probe {name}: domains differ, {len(xa)} | {len(xb)} items (report only)")
            continue
        out.append(f"probe {name}: {sum(1 for x, y in zip(xa, xb) if x != y)} of {len(xa)} differ in bits (report only)")
    return out

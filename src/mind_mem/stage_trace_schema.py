# Copyright 2026 STARGA, Inc.
"""The shape of a stage trace file: every field, its type, and how the fields agree.

``mm trace-diff`` checks a file against this schema before it uses any field,
so a file that parses as JSON but holds a wrong type anywhere is unverified
with a reason (exit 2) and never a crash, which would exit 1, the code of a
difference. Each field of a document, an input, a query, a stage and a probe is
required and typed here; ``document_sha256`` may be missing, and the hash check
then names it. Beyond the types, a stage must count what it stores (a stage
past :data:`~mind_mem.stage_trace.STORED_CAP` items stores exactly the cap and
says it is truncated), hold one score per id when it holds scores, and a probe
must count its bits.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable
from typing import Any

from .file_share import open_bytes
from .stage_trace import INPUT_KEYS, STAGES, STORED_CAP

Rule = tuple[str, Callable[[Any], bool]]

#: The library versions every trace file names (the diff compares them on a pair of reference files).
VERSION_KEYS = ("python", "numpy", "sqlite", "libc")
#: A trace file larger than this, or nested deeper, is unverified before it is parsed.
MAX_FILE_BYTES = 256 * 1024 * 1024
_CHUNK = 1024 * 1024
MAX_DEPTH = 32
_MARK = re.compile(r'["\[\]{}]')
_PLAIN = re.compile(r'[^"\\]*')


class FileProblem(Exception):
    """The file cannot be read as a trace document; the message is the reason."""


def read_document(path: str) -> Any:
    """Parse *path* as JSON after its size and nesting depth are within the caps.

    The size is the stat size and the count of bytes read, of which at most
    one past the cap is read, so a stream with no size is capped too. The
    read takes chunks of at most 1 MiB, so it reserves no memory for the cap.

    Every way a parse can fail (bad bytes, bad JSON, an integer past the
    interpreter's digit limit, recursion, running out of memory) raises
    :class:`FileProblem`, so a hostile file is unverified with a reason and
    never a crash. On running out of memory, what was read is dropped first.
    """
    try:
        return _parse(path)
    except MemoryError:
        pass  # leaving the handler drops the frames that hold what was read
    raise FileProblem("is too large for the memory of this process (MemoryError)")


def _parse(path: str) -> Any:
    try:
        mode = os.stat(path).st_mode  # the type before the open: a folder gives another error on each system
        if not (stat.S_ISREG(mode) or stat.S_ISFIFO(mode) or stat.S_ISCHR(mode)):
            raise FileProblem("is not a regular file")
        size = os.path.getsize(path)
        if size > MAX_FILE_BYTES:
            raise FileProblem(f"is larger than {MAX_FILE_BYTES} bytes ({size})")
        chunks: list[bytes] = []
        total = 0
        with open_bytes(path) as fh:  # at most one byte past the cap, whatever the file is: a pipe has no size
            while total <= MAX_FILE_BYTES and (chunk := fh.read(min(_CHUNK, MAX_FILE_BYTES + 1 - total))):
                chunks.append(chunk)
                total += len(chunk)
        if total > MAX_FILE_BYTES:
            raise FileProblem(f"is larger than {MAX_FILE_BYTES} bytes (more were read)")
        text = b"".join(chunks).decode("utf-8")
    except (OSError, ValueError) as exc:  # ValueError: bad bytes, or a path that holds a NUL byte
        raise FileProblem(f"is not a readable trace file ({type(exc).__name__})") from exc
    if _depth(text) > MAX_DEPTH:
        raise FileProblem(f"has nesting deeper than {MAX_DEPTH}")
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise FileProblem(f"is not a readable trace file ({type(exc).__name__})") from exc


def _string_end(text: str, start: int) -> int:
    """The index just past the string that opens at *start*; no copy of the text is made.

    A string that never closes is not JSON: it raises :class:`FileProblem` at
    once, so no character is scanned twice.
    """
    pos = start + 1
    while True:
        plain = _PLAIN.match(text, pos)  # never None: the pattern matches the empty string
        pos = plain.end() if plain is not None else pos
        if pos >= len(text):
            raise FileProblem("has a string that never closes")
        if text[pos] == '"':
            return pos + 1
        pos += 2  # an escape: the backslash and the character after it


def _depth(text: str) -> int:
    """How deep the brackets of *text* nest, brackets inside strings not counted, stopping once past the cap.

    The scan holds no copy of the text and costs no memory per character: one
    step per bracket, quote or escape, each character read once. A string that
    never closes raises :class:`FileProblem`.
    """
    depth = deepest = pos = 0
    while (mark := _MARK.search(text, pos)) is not None:
        pos = mark.end()
        if mark.group() == '"':
            pos = _string_end(text, mark.start())
            continue
        depth += 1 if mark.group() in "[{" else -1
        if depth > deepest:
            deepest = depth
            if deepest > MAX_DEPTH:
                break
    return deepest


TEXT: Rule = ("text", lambda v: isinstance(v, str))
TEXT_OR_NONE: Rule = ("text or none", lambda v: v is None or isinstance(v, str))
COUNT: Rule = ("a whole number of 0 or more", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0)
FLAG: Rule = ("true or false", lambda v: isinstance(v, bool))
LIST: Rule = ("a list", lambda v: isinstance(v, list))
OBJECT: Rule = ("an object", lambda v: isinstance(v, dict))
TEXTS: Rule = ("a list of text", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v))
TEXTS_OR_NONE: Rule = ("a list of text or none", lambda v: v is None or TEXTS[1](v))
STAGE_NAME: Rule = ("a known stage name", lambda v: isinstance(v, str) and v in STAGES)

DOCUMENT: dict[str, Rule] = {
    "schema": TEXT,
    "path": TEXT,
    "arch": TEXT,
    "lexical": TEXT_OR_NONE,
    "package_version": TEXT,
    "versions": OBJECT,
    "inputs": OBJECT,
    "queries": LIST,
    "probes": LIST,
    "file_sha256": TEXT,
}
INPUT: dict[str, Rule] = dict.fromkeys(INPUT_KEYS, TEXT_OR_NONE)
QUERY: dict[str, Rule] = {
    "qid": TEXT,
    "query_sha256": TEXT,
    "status": TEXT,
    "reason": TEXT_OR_NONE,
    "lexical": TEXT_OR_NONE,
    "stages": LIST,
}
STAGE: dict[str, Rule] = {
    "stage": STAGE_NAME,
    "count": COUNT,
    "ids": TEXTS,
    "scores": TEXTS_OR_NONE,
    "truncated": FLAG,
    "order_sha256": TEXT,
    "score_sha256": TEXT,
}
PROBE: dict[str, Rule] = {"probe": TEXT, "domain": TEXT, "count": COUNT, "bits": TEXTS, "sha256": TEXT}


def _fields_problem(where: str, value: Any, schema: dict[str, Rule]) -> str | None:
    if not isinstance(value, dict):
        return f"{where} is {type(value).__name__}, not an object"
    for key, (what, ok) in schema.items():
        if key not in value:
            return f"{where} has no {key}"
        if not ok(value[key]):
            return f"{where}: {key} is not {what}"
    return None


def _stage_agrees(where: str, e: dict[str, Any]) -> str | None:
    count, ids, scores, truncated = e["count"], e["ids"], e["scores"], e["truncated"]
    if scores is not None and len(scores) != len(ids):
        return f"{where} holds {len(scores)} scores for {len(ids)} ids"
    if truncated != (count > STORED_CAP) or len(ids) != min(count, STORED_CAP):
        return f"{where} counts {count} items but stores {len(ids)} (truncated {truncated})"
    return None


def _not_utf8(doc: Any) -> bool:
    """Whether any text of *doc*, keys included, cannot be encoded as UTF-8 (a lone surrogate from a JSON escape)."""
    stack = [doc]
    while stack:
        value = stack.pop()
        texts = [value] if isinstance(value, str) else list(value) if isinstance(value, dict) else []
        for text in texts:
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                return True
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return False


def shape_problem(doc: Any) -> str | None:
    """Why *doc* is not shaped as a trace file, or None when every field is."""
    if _not_utf8(doc):
        return "the document holds text that is not UTF-8 (a lone surrogate)"
    problem = _fields_problem("the document", doc, DOCUMENT)
    if problem:
        return problem
    if "document_sha256" in doc and not isinstance(doc["document_sha256"], str):
        return "the document: document_sha256 is not text"
    problem = _fields_problem("the inputs", doc["inputs"], INPUT)
    if problem:
        return problem
    for key in VERSION_KEYS:
        if key not in doc["versions"]:
            return f"the versions have no {key}"
    for key, version in doc["versions"].items():
        if not isinstance(version, str):
            return f"the versions: {key} is not text"
    for n, q in enumerate(doc["queries"], 1):
        problem = _fields_problem(f"query {n}", q, QUERY)
        if problem:
            return problem
        for m, e in enumerate(q["stages"], 1):
            problem = _fields_problem(f"query {n} stage {m}", e, STAGE) or _stage_agrees(f"query {n} stage {m}", e)
            if problem:
                return problem
    for n, p in enumerate(doc["probes"], 1):
        problem = _fields_problem(f"probe {n}", p, PROBE)
        if problem:
            return problem
        if p["count"] != len(p["bits"]):
            return f"probe {n} counts {p['count']} bits but holds {len(p['bits'])}"
    return None


__all__ = ["DOCUMENT", "INPUT", "PROBE", "QUERY", "STAGE", "VERSION_KEYS", "FileProblem", "read_document", "shape_problem"]

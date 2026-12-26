# Copyright 2026 STARGA, Inc.
"""The text that each admitted write left in the corpus, and whether the corpus still holds it.

A close record names the ids that a write scope landed. Up to 5.0.6 it said
nothing of their text, so a record that was changed in the file after its
approval still verified. Now each write of a Markdown corpus file notes, in
the open admission, the digest of every record it changed
(:func:`note_texts`), and the record that closes the scope carries them as
``texts``: ``{file: {id: digest}}``, an empty digest for a record that the
scope removed. A restore writes whole files: ``texts_whole`` names them, and
what was known of them before is replaced. One row lists at most
:data:`MAX_TEXTS` records: a scope that changed more writes the first ones in
rows of their own (``texts_part``) before its close record, so every one is named.

:func:`compare` reads those rows in order and looks at each record of the
corpus: ``changed`` is a record whose text no admission left there, ``missing``
one that no file holds any more, ``altered_states`` an ``APPLIED_STATE.json``
that is not the one its apply recorded. A record that no row names is ``not_compared``
and is counted: it was written before this release.

The digest leaves out trailing spaces and separator lines
(:func:`mind_mem.apply_writes.digest_of`). The rows are as trustworthy as the
evidence chain that holds them: SECURITY.md says what that proves.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

from .block_parser import BLOCK_HEADER_RE
from .observability import get_logger

_log = get_logger("landed_text")
#: Records that one evidence row lists; :func:`write_parts` gives a scope that changed more a row for each such part.
MAX_TEXTS: Final = 4096


def records_of(text: str) -> Iterator[tuple[str, str]]:
    """Each ``(id, text)`` of *text* in file order, a second record under one id too."""
    from .record_gaps import boundary_lines

    lines, indices = boundary_lines(text)  # only lines starting with "[" or "---" move a boundary
    bid, start = None, 0
    for i in [*indices, len(lines)]:
        line = lines[i] if i < len(lines) else "[END-OF-TEXT]"
        ends = line.startswith("[") and bool(BLOCK_HEADER_RE.match(line))  # the parser's header rule, raw line
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator or i == len(lines)):
            yield bid, "\n".join(lines[start : i + 1 if separator else i])
            bid = None
        match = BLOCK_HEADER_RE.match(line) if line.startswith("[") and i < len(lines) else None
        if match:
            bid, start = match.group(1), i


# --------------------------------------------------------------------------- The writer side


def note_texts(path: str, changes: Mapping[str, tuple[str, str]]) -> None:
    """After *path* was replaced: note ``{id: (digest, write id)}`` in the open admission. Without one, nothing is noted."""
    from .admission import current_admission

    receipt = current_admission()
    if receipt is not None and changes:
        real = os.path.realpath(path)
        receipt.landings.texts.update({(real, bid): value for bid, value in changes.items()})


def note_settled(ws: str, records: Iterable[tuple[str, str, str, str | None]]) -> None:
    """In the open admission: ``(file, id, digest, write id)`` of records that a process left and never recorded.

    The write id ``None`` is the one that the record has now; a record that another writer changed since is left out later.
    """
    from . import write_ids
    from .admission import current_admission

    receipt = current_admission()
    if receipt is None:
        return
    live: dict[str, dict[str, str]] = {}  # one read for each file
    for where, bid, digest, wid in records:
        path = os.path.realpath(os.path.join(ws, where))
        if wid is None and path not in live:
            live[path] = write_ids.read(path)
        receipt.landings.texts[(path, bid)] = (digest, live[path].get(bid, "") if wid is None else wid)


def note_whole_file(path: str) -> None:
    """A restore wrote or removed the corpus file *path* as a whole: its records are read when the scope closes."""
    from .admission import current_admission

    receipt = current_admission()
    if receipt is not None and path.endswith(".md"):
        receipt.landings.whole_files.add(os.path.realpath(path))


def _file_digests(path: str) -> dict[str, str]:
    from .apply_writes import digest_of

    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return {bid: digest_of(bid, segment) for bid, segment in records_of(handle.read())}
    except (OSError, ValueError) as exc:  # a sealed file: its records are not compared
        _log.info("restored_file_not_read", file=os.path.basename(path), error=type(exc).__name__)
        return {}


def _still_ours(path: str, noted: Mapping[str, tuple[str, str]]) -> dict[str, str]:
    """``{id: digest}`` of the *noted* writes that are the last ones: another writer that came after one notes its own text."""
    from . import write_ids

    if write_ids.sidecar_path(path) is None:
        return {bid: digest for bid, (digest, _wid) in noted.items()}  # no write ids here: the order of the rows decides
    live = write_ids.read(path)  # one read for the file, not one for each record
    return {bid: digest for bid, (digest, wid) in noted.items() if (live.get(bid, "") == wid if digest else not live.get(bid))}


def text_metadata(landings: Any, ws: str) -> dict[str, Any]:
    """The ``texts`` keys of the record that closes a scope; empty when it changed no Markdown record."""
    root = os.path.realpath(ws) + os.sep
    out: dict[str, dict[str, str]] = {}
    whole = sorted(path for path in landings.whole_files if path.startswith(root))
    for path in whole:
        out[_rel(path, root)] = _file_digests(path)
    by_file: dict[str, dict[str, tuple[str, str]]] = {}
    for (path, bid), value in landings.texts.items():
        if path.startswith(root) and path not in landings.whole_files:
            by_file.setdefault(path, {})[bid] = value
    for path, noted in by_file.items():
        out[_rel(path, root)] = _still_ours(path, noted)
    meta: dict[str, Any] = {}
    if any(out.values()) or whole:
        meta["texts"] = out
    if whole:
        meta["texts_whole"] = [_rel(path, root) for path in whole]
    if landings.sealed_states:
        meta["sealed_states"] = dict(landings.sealed_states)
    return meta


def _rel(path: str, root: str) -> str:
    return path[len(root) :].replace(os.sep, "/")


def _parts(texts: Mapping[str, Mapping[str, str]], whole: Iterable[str]) -> list[dict[str, Any]]:
    """*texts* in rows of at most :data:`MAX_TEXTS` records; the first row that names a whole file has it in ``texts_whole``."""
    entries = [(name, bid, digest) for name in sorted(texts) for bid, digest in texts[name].items()]
    fresh, rows = set(whole), []
    for at in range(0, len(entries), MAX_TEXTS):
        part: dict[str, dict[str, str]] = {} if at else {name: {} for name in sorted(fresh) if not texts[name]}
        for name, bid, digest in entries[at : at + MAX_TEXTS]:
            part.setdefault(name, {})[bid] = digest
        begun = sorted(fresh & part.keys())
        fresh -= set(begun)
        rows.append({"texts": part, **({"texts_whole": begun} if begun else {})})
    return rows


def write_parts(gate: Any, receipt: Any, subject_id: str, target_file: str, meta: dict[str, Any]) -> dict[str, Any]:
    """The keys of the row that closes a scope, from *meta*. What that row has no room for is written before it, in rows
    with ``texts_part``, so the close record is still the last row of the scope."""
    texts = meta.get("texts") or {}
    if sum(map(len, texts.values())) <= MAX_TEXTS:
        return meta
    *before, last = _parts(texts, meta.get("texts_whole") or ())
    for number, part in enumerate(before, 1):
        gate.admit(
            action="CLOSE",
            block_id=subject_id,
            content=json.dumps(part, sort_keys=True),
            actor=receipt.actor,
            target_file=target_file,
            metadata={"texts_part": number, "admission_evidence_id": receipt.evidence_id, **part},
        )
    return {**{key: value for key, value in meta.items() if key not in ("texts", "texts_whole")}, **last}


# --------------------------------------------------------------------------- The reader side


@dataclass(frozen=True)
class TextReport:
    """What :func:`compare` found. ``changed`` and ``missing`` hold ``(file, id)``."""

    changed: tuple[tuple[str, str], ...] = ()
    missing: tuple[tuple[str, str], ...] = ()
    compared: int = 0
    not_compared: int = 0
    altered_states: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.changed and not self.missing and not self.altered_states


def _closing_rows(evidence: Any) -> Iterator[Mapping[str, Any]]:
    from .governance_gate import PHASE_CLOSED, PHASE_REMOVED

    for row in evidence.get_latest(n=len(evidence)):
        meta = getattr(row, "metadata", None)
        if not isinstance(meta, Mapping):
            continue
        if "texts_part" in meta or meta.get("write_phase") == PHASE_CLOSED or meta.get("delete_phase") == PHASE_REMOVED:
            yield meta


def known_texts(evidence: Any) -> dict[str, dict[str, str]]:
    """``{file: {id: digest}}``: what the last admitted write of each record left."""
    known: dict[str, dict[str, str]] = {}
    for meta in _closing_rows(evidence):
        texts = meta.get("texts")
        if not isinstance(texts, Mapping):
            continue
        cut = set(texts) if meta.get("texts_truncated") else set()  # a row that names not all: what it left out is not known
        replaced = set(meta.get("texts_whole") or ()) | cut
        for name, noted in texts.items():
            before = {} if name in replaced else known.get(str(name), {})
            known[str(name)] = {**before, **{str(bid): str(digest) for bid, digest in noted.items()}}
    return known


def sealed_states(evidence: Any) -> dict[str, str]:
    """``{snapshot id: digest}``: the sealed state that each apply recorded. An apply of an older release has none."""
    found: dict[str, str] = {}
    for meta in _closing_rows(evidence):
        states = meta.get("sealed_states")
        if isinstance(states, Mapping):
            found.update({str(snap): str(digest) for snap, digest in states.items()})
    return found


def compare(ws: str, evidence: Any) -> TextReport:
    """Compare every record of the Markdown corpus of *ws* with what the last admitted write of it left. Reads only."""
    from .apply_writes import digest_of
    from .corpus_registry import discover_corpus_files

    known = known_texts(evidence)
    accepted: dict[str, set[str]] = {}
    for noted in known.values():
        for bid, digest in noted.items():
            accepted.setdefault(bid, set()).add(digest)
    names = sorted({rel for _label, rel in discover_corpus_files(ws)} | set(known))
    changed: set[tuple[str, str]] = set()
    seen: set[str] = set()
    compared = not_compared = 0
    for name in names:
        for bid, segment in _live_records(ws, name):
            seen.add(bid)
            if bid not in accepted:
                not_compared += 1
                continue
            compared += 1
            expected = known.get(name, {}).get(bid, "")
            digest = digest_of(bid, segment)
            if digest != expected if expected else digest not in accepted[bid]:
                changed.add((name, bid))
    missing = {(name, bid) for name, noted in known.items() for bid, digest in noted.items() if digest and bid not in seen}
    return TextReport(tuple(sorted(changed)), tuple(sorted(missing)), compared, not_compared, _altered_states(ws, evidence))


def _altered_states(ws: str, evidence: Any) -> tuple[str, ...]:
    from .undo_journal import SEALED, altered_state

    out = []
    for snap, digest in sorted(sealed_states(evidence).items()):
        folder = os.path.join(ws, "intelligence", "applied", snap)
        if os.path.isfile(os.path.join(folder, SEALED)) and altered_state(folder, digest):  # a pruned snapshot is not altered
            out.append(snap)
    return tuple(out)


def _live_records(ws: str, name: str) -> Iterable[tuple[str, str]]:
    path = os.path.join(ws, *name.split("/"))
    try:
        with open(path, encoding="utf-8") as handle:
            return list(records_of(handle.read()))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):  # the unanchored_blocks check fails on a file that cannot be read, and names it
        return []


def in_markdown(ws: str) -> bool:
    """Whether the records of *ws* are plain text in Markdown files: rows of a database and sealed files are not compared."""
    from .storage import _backend_name

    return _backend_name(ws) == "markdown"


def report(ws: str) -> TextReport:
    """:func:`compare` for the workspace *ws*; an empty report when it has no evidence chain or no plain Markdown corpus."""
    path = os.path.join(ws, "memory", "evidence_chain.jsonl")
    if not in_markdown(ws) or not os.path.isfile(path):
        return TextReport()
    from .evidence_objects import EvidenceChain

    return compare(ws, EvidenceChain(store_path=path))


def accept(ws: str, found: TextReport, *, actor: str = "") -> tuple[list[str], list[str]]:
    """Admit the text that the corpus holds now for each record of *found*: ``(accepted ids, skipped ids)``.

    The operator's answer to a change made by hand, after a look at it. Nothing in the corpus is written. An id that
    one file holds two times is skipped: which of the two is meant is not known.
    """
    from . import write_ids
    from .admission import require_admission
    from .apply_text_ops import duplicate_ids
    from .apply_writes import digest_of
    from .enums import IngestTier
    from .governance_gate import get_gate
    from .mind_filelock import FileLock

    pairs = sorted({*found.changed, *found.missing})
    if not pairs:
        return [], []
    ids = sorted({bid for _name, bid in pairs})
    done: list[str] = []
    with get_gate(ws).admit_batch(
        action="WRITE",
        batch_id=f"accept-changed-{len(ids)}",
        block_ids=ids,
        content="\n".join(ids),
        tier=IngestTier.RESTAMP,
        actor=actor or "anchoring",
        metadata={"accept_changed": True, "blocks": len(ids)},
    ):
        for name in sorted({name for name, _bid in pairs}):
            path = os.path.join(ws, *name.split("/"))
            with FileLock(path):
                text = open(path, encoding="utf-8").read() if os.path.isfile(path) else ""
                live, doubled = dict(records_of(text)), duplicate_ids(text)
                wanted = [b for n, b in pairs if n == name and b not in doubled]
                write_ids.stamp(path, {}, [b for b in wanted if b not in live])  # a record removed by hand left its write id
                wids = write_ids.read(path)
                for bid in wanted:
                    receipt = require_admission(bid)
                    receipt.landings.texts[(os.path.realpath(path), bid)] = (digest_of(bid, live.get(bid)), wids.get(bid, ""))
                    done.append(bid)
    return sorted(set(done)), sorted(set(ids) - set(done))


# --------------------------------------------------------------------------- The operator's view (``mm anchor``)


def listing(found: TextReport, limit: int = 20) -> list[str]:
    """The lines ``mm anchor`` prints for *found*; none when every record holds its admitted text."""
    if found.ok:
        return []
    lines = [f"\n{len(found.changed)} record(s) changed and {len(found.missing)} gone since their last admitted write:"]
    lines += [f"  changed  {bid}  ({name})" for name, bid in found.changed[:limit]]
    lines += [f"  gone     {bid}  ({name})" for name, bid in found.missing[:limit]]
    lines += [f"  altered  {snap}  (its rollback is refused)" for snap in found.altered_states[:limit]]
    hidden = sum(max(0, len(part) - limit) for part in (found.changed, found.missing, found.altered_states))
    lines += [f"  … and {hidden} more (--json lists all)"] if hidden else []
    if found.changed or found.missing:
        lines.append("\nlook at each one; re-run with --accept-changed to admit what the corpus holds now")
    return lines


def accept_command(ws: str, *, actor: str, as_json: bool) -> int:
    """``mm anchor --accept-changed``: exit 1 when a record was skipped."""
    accepted, skipped = accept(ws, report(ws), actor=actor)
    if as_json:
        print(json.dumps({"applied": True, "accepted": accepted, "skipped": skipped}, indent=2))
    else:
        print(f"accepted the present text of {len(accepted)} record(s); {len(skipped)} skipped (an id that a file holds two times)")
    return 1 if skipped else 0

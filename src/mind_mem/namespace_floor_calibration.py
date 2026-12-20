# Copyright 2026 STARGA, Inc.
"""Measure per-namespace score gaps and propose evidence-backed floors (M3).

A numeric namespace floor is accepted only with ``evidence``. This module
produces that evidence from a labelled query set: for each query it records
the score of every candidate at the floor stage of recall (after the
score-producing legs, before any floor or cut), splits them into labelled
correct hits and noise by namespace, and proposes a floor only when the
lowest correct score sits at least ``required_ratio`` times above the highest
noise score. The proposed floor is the geometric mean of the two, so it lies
inside the measured gap.

It never changes behaviour on its own:

* it scores on a disposable copy of the workspace (the served ledger left
  out) through the serving entry under ``serving_scope()``, so nothing is
  recorded to the ledger; the access metadata and intent statistics that
  scoring writes land in the copy;
* it writes no configuration; the report carries a ``declaration`` that the
  operator may merge into ``recall.namespace_properties``;
* the report holds counts, scores, hashes and ids, never query text.

Verdicts per namespace: ``floor`` (gap measured), ``gap_too_small``,
``overlap`` (a floor would drop a correct hit), ``no_noise`` (nothing to
suppress; a bounded namespace needs no floor), ``too_few`` (under
``min_samples`` correct hits or noise scores), ``no_positive_noise``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
from datetime import date
from pathlib import Path
from typing import Any
from unittest import mock

from . import __version__
from .namespace_floor_observer import observing_floor_stage
from .namespace_retrieval import namespace_for_path
from .scoring_instant import resolve_scoring_instant

SCHEMA = "mind-mem/namespace-floor-calibration/1"
MAX_LABEL_BYTES = 4 * 1024 * 1024
MAX_QUERIES = 10_000
DEFAULT_LIMIT = 50
DEFAULT_REQUIRED_RATIO = 10.0
DEFAULT_MIN_SAMPLES = 5
_LEDGER_DIR = ".mind-mem-ledger"
_LOCK = threading.Lock()

__all__ = ["SCHEMA", "LabelError", "add_floor_parser", "calibrate", "date", "load_labels"]


class LabelError(ValueError):
    """The labelled query set is missing, malformed or too large."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise LabelError(f"duplicate key in labels: {key!r}")
        out[key] = value
    return out


def load_labels(path: str | Path) -> tuple[list[tuple[str, frozenset[str]]], str]:
    """Return ``[(query, relevant ids)]`` and the sha256 of the label file bytes."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise LabelError(f"cannot read labels: {exc}") from exc
    if len(raw) > MAX_LABEL_BYTES:
        raise LabelError("labels file is over the size limit")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelError(f"labels are not JSON: {exc}") from exc
    if not isinstance(value, dict) or set(value) - {"schema", "queries"} or not isinstance(value.get("queries"), list):
        raise LabelError('labels must be an object {"queries": [...]}')
    queries = value["queries"]
    if not queries or len(queries) > MAX_QUERIES:
        raise LabelError(f"labels need 1 to {MAX_QUERIES} queries")
    out: list[tuple[str, frozenset[str]]] = []
    for item in queries:
        if not isinstance(item, dict) or set(item) != {"query", "relevant"}:
            raise LabelError('each label is exactly {"query": str, "relevant": [ids]}')
        query, relevant = item["query"], item["relevant"]
        if not isinstance(query, str) or not query.strip():
            raise LabelError("a label query is empty")
        if not isinstance(relevant, list) or not relevant or not all(isinstance(x, str) and x for x in relevant):
            raise LabelError("a label needs a non-empty list of relevant ids")
        out.append((query, frozenset(relevant)))
    return out, hashlib.sha256(raw).hexdigest()


def _copy_workspace(workspace: Path, target: Path) -> Path:
    """Copy *workspace* into *target* without its served ledger.

    A link inside the workspace is copied as the data it points to, never as a
    link: recall on the copy writes access metadata, and a copied link would
    carry those writes back into the source.
    """
    if not (workspace / "mind-mem.json").is_file():
        raise LabelError(f"not a workspace (no mind-mem.json): {workspace}")
    _refuse_uncopyable_links(workspace)
    copy = target / "ws"
    try:
        shutil.copytree(workspace, copy, symlinks=False, ignore=shutil.ignore_patterns(_LEDGER_DIR))
    except (shutil.Error, OSError) as exc:
        failed = exc.args[0][0][0] if isinstance(exc, shutil.Error) and exc.args and exc.args[0] else getattr(exc, "filename", None)
        raise LabelError(f"a workspace path cannot be copied: {_link_name(workspace, failed)}") from None
    return copy


def _link_name(workspace: Path, failed: object) -> str:
    """The first link on the way to *failed*, as a path inside the workspace."""
    try:
        parts = Path(str(failed)).relative_to(workspace).parts
    except ValueError:
        return "(outside the workspace)"
    for i in range(1, len(parts) + 1):
        if (workspace.joinpath(*parts[:i])).is_symlink():
            return "/".join(parts[:i])
    return "/".join(parts) or "."


def _refuse_uncopyable_links(workspace: Path) -> None:
    """Refuse a link that points nowhere, or back to a folder that holds it."""
    for folder, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d != _LEDGER_DIR]  # the copy leaves the ledger out, as a folder or a link
        for name in sorted(d for d in dirs + files if d != _LEDGER_DIR):
            path = Path(folder) / name
            if not path.is_symlink():
                continue
            rel = path.relative_to(workspace).as_posix()
            if not path.exists():
                raise LabelError(f"a workspace link cannot be copied (it points nowhere): {rel}")
            real = Path(os.path.realpath(path))
            if path.is_dir() and Path(os.path.realpath(folder)).is_relative_to(real):
                raise LabelError(f"a workspace link cannot be copied (it points back to a folder that holds it): {rel}")


_Captured = list[dict[str, tuple[str | None, float]]]


def _capture_scores(copy: Path, labels: list[tuple[str, frozenset[str]]], *, limit: int, instant: date) -> _Captured:
    """Score every query on *copy*; return per query ``{id: (namespace, score)}`` at the floor stage."""
    from . import intent_router
    from .recall import recall, serving_scope

    seen: _Captured = []

    def observe(hits: list[dict[str, Any]]) -> None:
        bucket = seen[-1]
        for hit in hits:
            hit_id = hit.get("_id")
            try:
                score = float(hit.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if not isinstance(hit_id, str) or not math.isfinite(score):
                continue
            namespace = namespace_for_path(hit.get("_source_file") or hit.get("file"))
            if hit_id not in bucket or score > bucket[hit_id][1]:
                bucket[hit_id] = (namespace, score)

    # The intent router is a process-wide singleton bound to the first workspace it saw; a fresh one
    # bound to the copy keeps its feedback writes inside the copy and loads the copy's own stats.
    router = intent_router.IntentRouter(workspace=str(copy))
    # A measurement, not a serve: the candidate sets are read for their scores and discarded, so they
    # go through the serving entry under ``serving_scope()`` and append nothing to the served ledger.
    with _LOCK, mock.patch.object(intent_router, "_router", router), observing_floor_stage(observe), serving_scope():
        for query, _relevant in labels:
            seen.append({})
            recall(str(copy), query, limit=limit, rerank=False, scoring_instant=instant, _allow_decompose=False)
    return seen


def _sig(value: float) -> float:
    return float(f"{value:.6g}")


def _verdict(correct: list[float], noise: list[float], *, required_ratio: float, min_samples: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"correct": len(correct), "noise": len(noise)}
    entry["correct_min"] = _sig(min(correct)) if correct else None
    entry["noise_max"] = _sig(max(noise)) if noise else None
    entry["gap_ratio"] = None
    entry["proposed"] = None
    if not noise:
        entry["verdict"] = "no_noise"
    elif len(correct) < min_samples or len(noise) < min_samples:
        entry["verdict"] = "too_few"
    elif max(noise) <= 0:
        entry["verdict"] = "no_positive_noise"
    elif min(correct) <= max(noise):
        entry["verdict"] = "overlap"
    else:
        ratio = min(correct) / max(noise)
        entry["gap_ratio"] = _sig(ratio)
        entry["verdict"] = "floor" if ratio >= required_ratio else "gap_too_small"
    return entry


def calibrate(
    workspace: str | Path,
    labels_path: str | Path,
    *,
    limit: int = DEFAULT_LIMIT,
    required_ratio: float = DEFAULT_REQUIRED_RATIO,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    scoring_instant: date | None = None,
) -> dict[str, Any]:
    """Measure the per-namespace gap for a labelled query set and propose floors."""
    if not (isinstance(limit, int) and 1 <= limit <= 1000):
        raise LabelError("limit must be an integer in [1, 1000]")
    if not (math.isfinite(required_ratio) and required_ratio >= 1.0):
        raise LabelError("required_ratio must be a finite number >= 1")
    if not (isinstance(min_samples, int) and min_samples >= 1):
        raise LabelError("min_samples must be a positive integer")
    labels, labels_sha = load_labels(labels_path)
    instant = resolve_scoring_instant(scoring_instant)  # None: today in UTC, as the recall seam resolves it
    with tempfile.TemporaryDirectory(prefix="mm-floor-cal-") as tmp:
        copy = _copy_workspace(Path(workspace).resolve(), Path(tmp))
        captured = _capture_scores(copy, labels, limit=limit, instant=instant)
    correct: dict[str, list[float]] = {}
    noise: dict[str, list[float]] = {}
    missed = uncaptured = 0
    for (_query, relevant), bucket in zip(labels, captured):
        if not bucket:
            uncaptured += 1
            continue
        missed += len(relevant - set(bucket))
        for hit_id, (namespace, score) in bucket.items():
            if namespace is None:
                continue
            (correct if hit_id in relevant else noise).setdefault(namespace, []).append(score)
    namespaces: dict[str, Any] = {}
    properties: dict[str, Any] = {}
    for namespace in sorted(set(correct) | set(noise)):
        entry = _verdict(correct.get(namespace, []), noise.get(namespace, []), required_ratio=required_ratio, min_samples=min_samples)
        if entry["verdict"] == "floor":
            evidence = {
                "method": SCHEMA,
                "labels_sha256": labels_sha,
                "queries": len(labels),
                "correct": entry["correct"],
                "noise": entry["noise"],
                "correct_min": entry["correct_min"],
                "noise_max": entry["noise_max"],
                "gap_ratio": entry["gap_ratio"],
                "required_ratio": required_ratio,
                "scoring_instant": instant.isoformat(),
                "mind_mem_version": __version__,
            }
            floor = _sig(math.sqrt(min(correct[namespace]) * max(noise[namespace])))
            entry["proposed"] = {"floor": floor, "evidence": evidence}
            properties[namespace] = dict(entry["proposed"])
        namespaces[namespace] = entry
    return {
        "schema": SCHEMA,
        "labels_sha256": labels_sha,
        "queries": len(labels),
        "uncaptured_queries": uncaptured,
        "relevant_not_retrieved": missed,
        "limit": limit,
        "required_ratio": required_ratio,
        "min_samples": min_samples,
        "scoring_instant": instant.isoformat(),
        "namespaces": namespaces,
        "declaration": {"recall": {"namespace_properties": properties}},
    }


def _cmd_calibrate(args: Any) -> int:
    workspace = os.path.realpath(os.environ.get("MIND_MEM_WORKSPACE", "").strip() or os.getcwd())
    try:
        report = calibrate(
            workspace,
            args.labels,
            limit=args.limit,
            required_ratio=args.required_ratio,
            min_samples=args.min_samples,
            scoring_instant=date.fromisoformat(args.scoring_instant) if args.scoring_instant else None,
        )
    except (LabelError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def add_floor_parser(sub: Any) -> None:
    """``mm namespace-floors calibrate``: measure the score gap and propose floors (writes nothing)."""
    parser = sub.add_parser("namespace-floors", help="Measure per-namespace score gaps and propose evidence-backed floors.")
    floors = parser.add_subparsers(dest="floors_cmd", required=True)
    cal = floors.add_parser("calibrate", help="Print a calibration report and a proposed declaration; writes nothing.")
    cal.add_argument("--labels", required=True, help='JSON {"queries": [{"query": str, "relevant": [ids]}]}.')
    cal.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Recall limit per query (default 50).")
    cal.add_argument("--required-ratio", type=float, default=DEFAULT_REQUIRED_RATIO, help="Lowest correct score over highest noise.")
    cal.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES, help="Correct hits and noise scores needed per namespace.")
    cal.add_argument("--scoring-instant", default=None, help="UTC date to score against (default today).")
    cal.set_defaults(func=_cmd_calibrate)

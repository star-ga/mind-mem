# Copyright 2026 STARGA, Inc.
"""The one rule that both index builders ask before they replace a live index.

A rebuild that covers fewer blocks than the live index, or whose vectors come from a fallback model, is refused.
An explicit option (``--force``) allows it, and the index metadata records that choice.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

from .admissibility import admit_corpus
from .corpus_registry import discover_corpus_files
from .observability import get_logger
from .storage.corpus_files import start_reader
from .vector_provenance import LesserIndexRefused, configured_model, identity, producer_model

__all__ = ["current_block_ids", "guard_rebuild", "live_local_blocks"]

_log = get_logger("vector_guard")


def current_block_ids(workspace: str) -> tuple[set[str], set[str]]:
    """The ids of the servable blocks with text in the workspace now, and the corpus files that cannot be read."""
    from .recall import extract_text

    read = start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read
    blocks: list[dict] = []
    unread: set[str] = set()
    for _label, rel_path in discover_corpus_files(workspace):
        path = os.path.join(workspace, rel_path)
        if not os.path.isfile(path):
            continue
        try:
            blocks.extend(read(path))
        except (OSError, UnicodeDecodeError, ValueError):
            unread.add(rel_path)
    admitted = admit_corpus(blocks, workspace=workspace)
    return {str(b.get("_id")) for b in admitted if extract_text(b).strip()}, unread


def live_local_blocks(index: Mapping[str, Any] | None) -> dict[str, str] | None:
    """``{block id: source file}`` of a local JSON index, or None when it holds nothing."""
    blocks = (index or {}).get("blocks") or []
    return {str(b.get("_id")): str(b.get("file", "")) for b in blocks if isinstance(b, dict)} or None


def guard_rebuild(
    backend: Any,
    workspace: str,
    *,
    old: Mapping[str, str] | None,
    new_ids: Iterable[str],
    provider: str,
    allow_lesser: bool,
) -> dict[str, Any]:
    """Refuse a build that is less than the live index, or give the choices that its metadata must record.

    Args:
        old: ``{block id: source file}`` of the live index, or None when there is no live index.
        new_ids: The ids of the new index.
        provider: The provider that made the new vectors, ``""`` when none is named.
        allow_lesser: The explicit option: build it anyway.

    A block that is no longer in the workspace is not lost coverage. A block of a file that cannot be read is.

    Raises:
        LesserIndexRefused: fewer covered blocks, or a fallback model, and *allow_lesser* is false.
    """
    used = producer_model(backend, provider) if provider else ""
    fallback = bool(used) and identity("", used) != identity("", configured_model(backend))
    if old is None:  # nothing to lose: the choice is recorded and logged
        if fallback:
            _log.warning("vector_index_built_with_fallback_model", provider=provider, model=used)
        return {"fallback_model": True} if fallback else {}
    kept = set(new_ids)
    missing = [block_id for block_id in old if block_id not in kept]
    lost: list[str] = []
    if missing:
        present, unread = current_block_ids(workspace)
        lost = [block_id for block_id in missing if block_id in present or old[block_id] in unread]
    reasons = []
    if lost:
        reasons.append(f"it covers fewer blocks ({len(lost)} that the old index holds would be missing)")
    if fallback:
        reasons.append(f"its vectors come from a fallback model ({provider}), not from the configured one")
    if reasons and not allow_lesser:
        _log.error("vector_rebuild_refused", lost_blocks=len(lost), fallback_model=fallback, provider=provider)
        raise LesserIndexRefused(
            "the new index is refused and the old index is kept: "
            + "; ".join(reasons)
            + ". To build it anyway: python3 -m mind_mem.recall_vector --index --force"
        )
    choice: dict[str, Any] = {}
    if lost:
        choice["lost_blocks"] = len(lost)
    if fallback:
        choice["fallback_model"] = True
    return choice

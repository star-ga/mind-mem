# Copyright 2026 STARGA, Inc.
"""Addressable memory URIs and the bounded, cited context bundle behind ``build_context``.

Three URI forms:

* ``memory://block/<id>`` — one block by id;
* ``memory://entity/<name>`` — the blocks whose text names *name* as a whole
  phrase (case-insensitive);
* ``memory://topic/<slot>`` — the blocks tagged *slot* (case-insensitive).

Entity and topic URIs resolve lexically over the admitted corpus: no model
and no index is consulted, so the answer is the same on every machine.

:func:`build_context` walks from a URI's blocks along the governed causal-graph
edges (the edges ``traverse_graph`` walks) and along ``memory://block/``
links written in block bodies, both ways, up to *depth* hops and
*limit* blocks. Every node is drawn from the admitted corpus the caller's read
scope allows, so a withheld or unreadable block is unresolvable by URI: it is
neither a root nor a hop, and a URI naming one answers exactly as a URI naming
nothing does.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, unquote

from .corpus import admitted_blocks, block_edges, block_text, evidence_hash

SCHEME = "memory://"
KINDS = ("block", "entity", "topic")
MAX_DEPTH = 3
MAX_LIMIT = 50
_URI = re.compile(r"memory://(block|entity|topic)/([^\s)\]>\"'`,;]+)")


class UriError(ValueError):
    """A string that is not a memory URI this build resolves."""


def block_uri(block_id: str) -> str:
    return f"{SCHEME}block/{quote(block_id, safe='-_.')}"


def parse(uri: str) -> tuple[str, str]:
    """``(kind, target)`` for *uri*, or :class:`UriError`."""
    match = _URI.fullmatch(uri.strip())
    if match is None:
        raise UriError(f"not a memory URI: {uri!r} (use memory://block/<id>, memory://entity/<name> or memory://topic/<slot>)")
    target = unquote(match.group(2)).strip()
    if not target:
        raise UriError(f"memory URI names nothing: {uri!r}")
    return match.group(1), target


def links_in(text: str) -> list[tuple[str, str]]:
    """Every memory URI written in *text*, as ``(kind, target)``, in order, once each."""
    seen: list[tuple[str, str]] = []
    for match in _URI.finditer(text):
        found = (match.group(1), unquote(match.group(2)))
        if found not in seen:
            seen.append(found)
    return seen


def _tags(block: dict[str, Any]) -> set[str]:
    return {t.strip().lower() for t in str(block.get("Tags", "")).split(",") if t.strip()}


def _roots(kind: str, target: str, corpus: dict[str, dict[str, Any]]) -> list[str]:
    if kind == "block":
        return [target] if target in corpus else []
    if kind == "topic":
        return [bid for bid, block in corpus.items() if target.lower() in _tags(block)]
    phrase = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)", re.IGNORECASE)
    return [bid for bid, block in corpus.items() if phrase.search(block_text(block))]


def _link_edges(corpus: dict[str, dict[str, Any]]) -> list[tuple[str, str, str]]:
    """``(source, "memory link", target)`` for every ``memory://block/`` link between admitted blocks."""
    return [
        (bid, "memory link", target)
        for bid, block in corpus.items()
        for kind, target in links_in(block_text(block))
        if kind == "block" and target in corpus and target != bid
    ]


def _neighbours(block_id: str, edges: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """``(neighbour, via)`` for *block_id* over graph edges and body links, both ways, sorted."""
    out: set[tuple[str, str]] = set()
    for source, edge_type, target in edges:
        if source == block_id:
            out.add((target, edge_type))
        elif target == block_id:
            out.add((source, f"{edge_type} (inbound)"))
    return sorted(out)


def _cite(block_id: str, block: dict[str, Any], hop: int, via: dict[str, str] | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "uri": block_uri(block_id),
        "id": block_id,
        "hop": hop,
        "status": block.get("Status", ""),
        "statement": block.get("Statement", ""),
        "evidence_hash": evidence_hash(block),
    }
    if via is not None:
        entry["via"] = via
    return entry


def build_context(
    workspace: str,
    uri: str,
    *,
    depth: int = 1,
    limit: int = 20,
    allows: Callable[[str], bool] = lambda _bid: True,
) -> dict[str, Any]:
    """The bounded, cited bundle for *uri*: roots first, then each hop in id order.

    *allows* is the caller's read scope; a block it refuses is treated as
    absent. Raises :class:`UriError` for a malformed URI.
    """
    kind, target = parse(uri)
    depth = max(0, min(int(depth), MAX_DEPTH))
    limit = max(1, min(int(limit), MAX_LIMIT))
    corpus = {str(b["_id"]): b for b in admitted_blocks(workspace, surface="build_context") if allows(str(b["_id"]))}
    edges = block_edges(workspace, set(corpus)) + _link_edges(corpus)
    roots = sorted(_roots(kind, target, corpus))
    bundle = [_cite(bid, corpus[bid], 0, None) for bid in roots[:limit]]
    seen = set(roots)
    layer = list(roots)
    truncated = len(roots) > limit
    for hop in range(1, depth + 1):
        nxt: list[str] = []
        for node in layer:
            for neighbour, via in _neighbours(node, edges):
                if neighbour in seen:
                    continue
                if len(bundle) >= limit:
                    truncated = True
                    break
                seen.add(neighbour)
                nxt.append(neighbour)
                bundle.append(_cite(neighbour, corpus[neighbour], hop, {"from": block_uri(node), "edge": via}))
        layer = sorted(nxt)
    return {
        "uri": f"{SCHEME}{kind}/{quote(target, safe='-_.')}",
        "depth": depth,
        "limit": limit,
        "found": bool(roots),
        "blocks": bundle,
        "truncated": truncated,
    }

# Copyright 2026 STARGA, Inc.
"""Checks a reply of an erase door against the bytes of every corpus file, and does what its advice says.

The reader here is a second one on purpose: it takes ids, statuses and sources from the text of the files, so a fault
of the product's reader cannot hide in a check.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from _erase_doors import rest

KEY = "erase_incomplete"
NAMESPACES = ("", "shared", "agents/bob", "agents/eve")
_BLOCK = re.compile(r"^\[([A-Z]+-[\w-]+)\]\n(.*?)(?=^\[|\Z)", re.M | re.S)


def files(root: str) -> dict[str, bytes]:
    """Every corpus file of every namespace, as bytes."""
    found = (p for ns in NAMESPACES for d in ("decisions", "tasks") for p in Path(root, ns, d).glob("*.md"))
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in found if p.is_file()}


def blocks(root: str) -> list[tuple[str, str, bool, tuple[str, ...]]]:
    """``(namespace, id, live, sources)`` of each block."""
    out = []
    for name, data in files(root).items():
        namespace = name.rsplit("/", 2)[0] if name.count("/") > 1 else ""
        for bid, body in _BLOCK.findall(data.decode("utf-8").replace("\r\n", "\n")):
            named = re.search(r"^DerivedFrom: (.*)$", body, re.M)
            out.append((namespace, bid, "Status: tombstoned" not in body, tuple(re.split(r",\s*", named[1])) if named else ()))
    return out


def derived_ids(root: str, sources: set[str]) -> set[str]:
    reached, size = set(sources), 0
    while size != len(reached):
        size = len(reached)
        reached |= {bid for _ns, bid, _live, named in blocks(root) if reached & set(named)}
    return reached - sources


def live_derived(root: str, *sources: str) -> list[str]:
    ids = derived_ids(root, set(sources))
    return sorted({bid for _ns, bid, live, _named in blocks(root) if live and bid in ids})


def copies_elsewhere(root: str, ids: set[str]) -> dict[str, list[str]]:
    held = [(ns, bid) for ns, bid, live, _named in blocks(root) if ns and live and bid in ids]
    return {bid: sorted(ns for ns, held_id in held if held_id == bid) for bid in sorted({bid for _ns, bid in held})}


def check_reply(root: str, before: dict[str, bytes], body: dict[str, Any], *sources: str) -> None:
    """Every statement of *body* is what the files say. *sources* are the ids of the call."""
    in_root = {bid for ns, bid, _live, _named in blocks(root) if not ns}
    dead, live = derived_ids(root, set(sources)), live_derived(root, *sources)
    state, text = body.get(KEY, body), json.dumps(body)
    if "source_removed" in state:
        assert state["source_removed"] is not bool(in_root & set(sources)), body
        done = sorted(dead - set(live))  # a success names only what this call withheld
        assert state["still_live"] == live and (state["tombstoned"] == done if KEY in body else set(state["tombstoned"]) <= set(done)), body
    if "nothing was removed" in text or "not found" in text or "refused by governance" in text or "governance_refused" in text:
        assert files(root) == before, body
    if "not found" in text:
        assert not in_root & set(sources), body
    if "not removed" in text:
        assert set(sources) <= in_root, body
    if body.get("status") == "deleted" or body.get("ok") is True:
        assert not in_root & set(sources) and live == [], body
    if state.get("verified") is not False:
        assert body.get("other_copies", {}) == copies_elsewhere(root, {*sources, *(live if KEY in body else ())}), body
        assert "other_copies" not in body or body["other_copies"], "an empty map is left out"


def follow(root: str, body: dict[str, Any], again: Callable[[], dict[str, Any]], sources: tuple[str, ...], rounds: int = 4) -> None:
    """Do each step of the advice in its order, then check that no derived block of *sources* is live."""
    text = body["error"]
    assert text.startswith("erase incomplete: ") and rounds, f"no advice, or it does not end: {body}"
    steps = {
        "the same call again": lambda: again(),
        "a delete of each id of removed": lambda: [_delete(root, bid, rounds) for bid in body["removed"]],
        "a delete of each id of still_live": lambda: [_delete(root, bid, rounds) for bid in body[KEY]["still_live"]],
        "a removal by hand of each block of still_live that other_copies names": lambda: _by_hand(root, body),
        "a delete of each other live block that names a removed source": lambda: [
            _delete(root, b, rounds) for b in live_derived(root, *sources)
        ],
    }
    found = sorted((text.index(words), words) for words in steps if words in text)
    assert found, text
    for _at, words in found:
        steps[words]()
    assert live_derived(root, *sources) == [], f"the advice left a derived block live: {text}"


def _delete(root: str, block_id: str, rounds: int) -> None:
    body = rest(root, block_id)[1]
    if KEY in body:
        follow(root, body, lambda: rest(root, block_id)[1], (block_id,), rounds - 1)


def _by_hand(root: str, body: dict[str, Any]) -> None:
    for block_id in body[KEY]["still_live"]:
        for namespace in body["other_copies"].get(block_id, ()):
            for path in Path(root, namespace).rglob("*.md"):
                path.write_text(_BLOCK.sub(lambda m: "" if m[1] == block_id else m[0], path.read_text(encoding="utf-8")), encoding="utf-8")

# Copyright 2026 STARGA, Inc.
"""Inline observation and relation lines, and the edge proposals relations become.

Two line forms, read from block bodies and from Markdown vault notes:

* ``- [category] text #tag #other`` — an observation: its category, its text
  and its tags. Observations are parsed and reported; nothing is staged for
  them.
* ``- relation_type [[Target]]`` — a relation from the block (or the note's
  block id) to *Target*. Each one becomes an **edge proposal** through the
  existing ``propose_edge`` door, never a direct edge, so it is applied only
  when an operator approves it. A relation type the typed-edge vocabulary does
  not know is reported and not proposed.

The Markdown view (``mm export --markdown``) writes its links in the same
relation form, so a note edited in a Markdown tool proposes edges the same way
an agent does.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

_OBSERVATION = re.compile(r"^\s*[-*]\s+\[([^\]\[]+)\]\s+(.+?)\s*$")
_RELATION = re.compile(r"^\s*[-*]\s+([A-Za-z][A-Za-z0-9_-]*)\s+\[\[([^\]|]+)(?:\|[^\]]*)?\]\]\s*$")
_TAG = re.compile(r"(?<!\S)#([\w-]+)")
_FRONT_ID = re.compile(r"\A---\n(?:.*\n)*?id:\s*(\S+)\s*\n(?:.*\n)*?---\n")


@dataclass(frozen=True)
class Observation:
    category: str
    text: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Relation:
    predicate: str
    target: str


@dataclass
class Parsed:
    observations: list[Observation] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


def parse(text: str) -> Parsed:
    """Every observation and relation line in *text*, in order."""
    out = Parsed()
    for line in text.splitlines():
        relation = _RELATION.match(line)
        if relation:
            out.relations.append(Relation(relation.group(1), relation.group(2).strip()))
            continue
        observation = _OBSERVATION.match(line)
        if observation:
            body = observation.group(2)
            tags = tuple(_TAG.findall(body))
            text_only = _TAG.sub("", body).strip()
            out.observations.append(Observation(observation.group(1).strip(), text_only, tags))
    return out


def _block_sources(workspace: str) -> list[tuple[str, str]]:
    from .corpus import admitted_blocks, block_text

    return [(str(block["_id"]), block_text(block)) for block in admitted_blocks(workspace, surface="inline_syntax")]


def _vault_sources(vault: str) -> list[tuple[str, str]]:
    sources = []
    for base, _dirs, files in sorted(os.walk(vault)):
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            path = os.path.join(base, name)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            front = _FRONT_ID.match(text)
            subject = front.group(1) if front else os.path.splitext(name)[0]
            if subject.startswith('"'):
                try:
                    subject = str(json.loads(subject))
                except ValueError:
                    subject = subject.strip('"')
            sources.append((subject, text))
    return sources


def _known(predicate: str) -> str | None:
    from ..knowledge_graph import Predicate

    try:
        value = Predicate.from_str(predicate).value
    except ValueError:
        return None
    return None if value == "same_as" else value


def stage_relations(workspace: str, *, vault: str = "") -> dict[str, Any]:
    """Stage one edge proposal per known relation line; report observations and unknown relations.

    Reads the admitted block bodies of *workspace*, or the ``*.md`` notes under
    *vault* (a note's subject is its front-matter ``id``, else its file stem).
    """
    from ..mcp.infra.workspace import use_workspace
    from ..mcp.tools.graph import propose_edge

    sources = _vault_sources(vault) if vault else _block_sources(workspace)
    report: dict[str, Any] = {"observations": [], "proposed": [], "duplicates": 0, "unknown": [], "refused": []}
    with use_workspace(workspace):
        for subject, text in sources:
            parsed = parse(text)
            for obs in parsed.observations:
                report["observations"].append({"subject": subject, "category": obs.category, "text": obs.text, "tags": list(obs.tags)})
            for rel in parsed.relations:
                predicate = _known(rel.predicate)
                if predicate is None:
                    report["unknown"].append({"subject": subject, "relation": rel.predicate, "target": rel.target})
                    continue
                reply = json.loads(propose_edge(subject, predicate, rel.target, subject))
                row = {"subject": subject, "predicate": predicate, "target": rel.target}
                if reply.get("duplicate") is True:
                    report["duplicates"] += 1
                elif reply.get("proposal_id") and reply.get("verified") is True:
                    report["proposed"].append({**row, "proposal_id": reply.get("proposal_id", "")})
                else:
                    report["refused"].append({**row, "reason": str(reply.get("error", reply))[:200]})
    return report

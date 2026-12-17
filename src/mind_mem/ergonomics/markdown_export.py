# Copyright 2026 STARGA, Inc.
"""Read-only Markdown view of the governed store (``mm export --markdown DIR``).

One note per admitted active block, with YAML front matter (id, type,
status, maturity, supersession, evidence hash) and ``[[wikilinks]]`` for the
governed causal edges between admitted blocks, so the folder opens as an
Obsidian vault. Read-only by construction: nothing here reads the folder
back, so an edit made in the view never reaches the store; changes go
through inline syntax (proposals) or ``propose_update``. Same store, same
bytes: notes are rendered from sorted inputs with fixed formatting, and a
note left from an earlier export whose block is no longer admitted is
removed, so a re-export never keeps a withheld block on disk.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .corpus import admitted_blocks, block_edges, evidence_hash

SURFACE = "markdown_export"
MARKER = ".mind-mem-markdown-view"
_BODY_SKIP = {"Status", "Type", "Maturity", "Supersedes", "SupersededBy"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


class MarkdownExportError(ValueError):
    """The target folder is not one this export may write."""


def _yaml(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def render_note(block: dict[str, Any], links: list[tuple[str, str]]) -> str:
    """The Markdown note for *block*; *links* is ``(edge_type, target id)`` sorted."""
    front = [
        ("id", str(block.get("_id", ""))),
        ("type", _text(block.get("Type", ""))),
        ("status", _text(block.get("Status", ""))),
        ("maturity", _text(block.get("Maturity", ""))),
        ("supersedes", _text(block.get("Supersedes", ""))),
        ("superseded_by", _text(block.get("SupersededBy", ""))),
        ("evidence_hash", evidence_hash(block)),
    ]
    lines = ["---", *(f"{k}: {_yaml(v)}" for k, v in front), "---", "", f"# {block.get('_id', '')}", ""]
    for key in sorted(k for k in block if not str(k).startswith("_") and k not in _BODY_SKIP):
        value = _text(block[key]).strip()
        if value:
            lines.append(f"**{key}:** {value}")
    if links:
        lines += ["", "## Links", ""]
        lines += [f"- {edge_type} [[{target}]]" for edge_type, target in links]
    return "\n".join(lines) + "\n"


def render(workspace: str) -> dict[str, str]:
    """``{file name: note text}`` for every admitted active block of *workspace*."""
    blocks = [b for b in admitted_blocks(workspace, surface=SURFACE) if _SAFE_ID.match(str(b.get("_id", "")))]
    ids = {str(b["_id"]) for b in blocks}
    links: dict[str, list[tuple[str, str]]] = {i: [] for i in ids}
    for source, edge_type, target in block_edges(workspace, ids):
        links[source].append((edge_type, target))
    return {f"{b['_id']}.md": render_note(b, links[str(b["_id"])]) for b in blocks}


def export(workspace: str, out_dir: str) -> dict[str, Any]:
    """Write the view into *out_dir*. Returns ``{"written", "removed", "dir"}``.

    *out_dir* must be empty, missing, or a folder an earlier export made (it
    holds the marker file); any other folder is refused so the export never
    deletes files it did not write. It may not sit inside the workspace.
    """
    out = Path(out_dir).resolve()
    ws = Path(workspace).resolve()
    if out == ws or ws in out.parents:
        raise MarkdownExportError("the view folder may not sit inside the workspace")
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise MarkdownExportError(f"{out} is not empty and is not an earlier Markdown view")
    notes = render(workspace)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("read-only view of a mind-mem store; edits here are never read back\n", encoding="utf-8")
    removed = sorted(p.name for p in out.glob("*.md") if p.name not in notes)
    for name in removed:
        os.unlink(out / name)
    for name, text in sorted(notes.items()):
        path = out / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
    return {"dir": str(out), "written": len(notes), "removed": len(removed)}

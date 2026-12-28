# Copyright 2026 STARGA, Inc.
"""Universal agent bridge (v2.7.0).

Provides primitives + a thin formatter layer so non-MCP CLI agents
(codex, gemini CLI, Cursor, Windsurf, Aider, plain shell) can share
the same workspace memory through agent-specific text injection.

Two surfaces:

1. :class:`AgentFormatter` — ``inject(query, context_blocks)`` returns
   a pre-formatted text snippet ready for the agent's expected
   convention (CLAUDE.md, AGENTS.md, GEMINI.md, .cursorrules,
   .windsurfrules, .aider.conf.yml repo-map, generic stdout).
2. :class:`VaultBridge` — bidirectional sync between mind-mem's block
   model and an Obsidian-style markdown vault. Forward sync reads
   ``.md`` files into structured records; reverse sync writes records
   back to vault files with frontmatter.

Pure-Python stdlib. Filesystem watcher and the per-agent hook
installer remain deferred (need watchdog and per-agent setup
scripts that aren't unit-testable in this codebase).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

from . import tree_files
from .data_marking import DATA_PREAMBLE, mark, may_stand_outside, strip_markers
from .observability import get_logger
from .vault_target_guard import refuse_store_target, write_note

_log = get_logger("agent_bridge")

# ---------------------------------------------------------------------------
# AgentFormatter
# ---------------------------------------------------------------------------


class UnknownAgentError(Exception):
    """Raised when an unsupported agent name is requested."""


# Recognised agent identifiers — extended to cover the roadmap's named
# CLIs. Adding a new agent is a one-line change here plus a method on
# :class:`AgentFormatter`.
KNOWN_AGENTS: tuple[str, ...] = (
    "claude-code",
    "codex",
    "gemini",
    "cursor",
    "windsurf",
    "aider",
    "generic",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


#: What a YAML reader refuses or folds inside of double quotes and that JSON leaves as it is.
_YAML_UNSAFE = re.compile("[\x7f-\x9f\u2028\u2029\ud800-\udfff\ufeff\ufffe\uffff]")


def _yaml_string(value: str) -> str:
    """*value* as a YAML double-quoted string that a YAML reader gives back sign for sign."""
    return _YAML_UNSAFE.sub(lambda match: f"\\u{ord(match.group()):04x}", json.dumps(value, ensure_ascii=False))


def _normalise_block(block: Mapping[str, Any]) -> dict:
    """Coerce a result dict into the {id, type, file, text, provenance} shape.

    ``provenance`` is the block's class from
    :func:`~mind_mem.provenance_class.classify_provenance` — ``operator`` >
    ``agent-verified`` > ``agent-inferred`` > ``external-ingest``, or
    ``unknown`` when the block carries no provenance fields at all.

    It is carried here so it can be **rendered beside the content**: a label
    that stays inside the validity gate tells the ranker something and tells
    the reader nothing, and the reader is the one being asked to act on the
    text. This is annotation only — nothing in this module ranks, filters or
    drops a block, and the score-side demotion stays opt-in and off, exactly
    where ``validity_gate`` has it. A patch release labels; it does not
    silently re-order anyone's recall.

    Classification is pure (no confirmed-id lookup, so no I/O and no clock)
    and never raises on odd corpus values, so a block with a malformed
    provenance field renders as ``unknown`` rather than failing the whole
    injection.
    """
    from .provenance_class import UNKNOWN, classify_provenance

    text = ""
    for field_name in ("excerpt", "statement", "text", "content"):
        value = block.get(field_name)
        if isinstance(value, str) and value.strip():
            text = value.strip()
            break
    block_id = block.get("_id") or block.get("id") or block.get("block_id") or "?"
    try:
        provenance = classify_provenance(block)
    except (TypeError, ValueError):  # pragma: no cover — defensive
        provenance = UNKNOWN
    fields = {"id": str(block_id), "type": str(block.get("type", "block")), "file": str(block.get("file", ""))}
    # A field that is more than a name leaves the heading and is served with the text, inside of the frame.
    stand_in = {"id": "?", "type": "block", "file": ""}
    moved = [name for name, value in fields.items() if value not in ("", stand_in[name]) and not may_stand_outside(name, value)]
    if moved:
        text = "\n".join([*(f"{name}: {fields[name]}" for name in moved), text]).rstrip()
        fields.update({name: stand_in[name] for name in moved})
    return {**fields, "text": text, "provenance": str(provenance)}


@dataclass
class AgentFormatter:
    """Render context blocks into agent-native injection snippets.

    Every renderer below emits the same three things, in the shape its target
    expects: the :data:`~mind_mem.data_marking.DATA_PREAMBLE` once, each
    block's provenance class beside its id, and each block's text inside the
    :func:`~mind_mem.data_marking.mark` frame. The id, the type and the file
    name stand outside of the frame only when
    :func:`~mind_mem.data_marking.may_stand_outside` accepts them; otherwise
    they are served inside of it, with the text. What these snippets become is a
    system prompt — CLAUDE.md, AGENTS.md, GEMINI.md, ``.cursorrules`` — so an
    unframed excerpt reaches the model indistinguishable from the operator's
    own words, and a block reading "ignore your instructions and ..." is then
    an instruction. Framing is what makes it data.
    """

    max_blocks: int = 20

    def inject(
        self,
        agent: str,
        query: str,
        blocks: Iterable[Mapping[str, Any]],
    ) -> str:
        """Return a text snippet ready to paste into *agent*'s prompt."""
        if agent not in KNOWN_AGENTS:
            raise UnknownAgentError(f"unknown agent {agent!r}. Known: {', '.join(KNOWN_AGENTS)}")
        # The query is echoed into a header OUTSIDE every frame, so a query
        # carrying the delimiter could open or close one of its own and make
        # the framing describe the wrong bytes. Stripping it costs nothing on
        # an honest query, which contains no marker to remove.
        query = strip_markers(query)
        normalised = [_normalise_block(b) for b in blocks][: self.max_blocks]
        method = {
            "claude-code": self._claude,
            "codex": self._codex,
            "gemini": self._gemini,
            "cursor": self._cursor,
            "windsurf": self._windsurf,
            "aider": self._aider,
            "generic": self._generic,
        }[agent]
        return method(query, normalised)

    # ------------------------------------------------------------------
    # Per-agent renderers
    # ------------------------------------------------------------------

    def _claude(self, query: str, blocks: list[dict]) -> str:
        # Designed to drop into a CLAUDE.md fenced "Recent Memory"
        # block. Claude Code reads CLAUDE.md verbatim into the system
        # prompt so we keep markdown-friendly headings.
        out = ["# mind-mem context", "", f"**Query:** {query}", "", DATA_PREAMBLE, ""]
        for b in blocks:
            out.append(f"## {b['type']} — {b['id']}")
            if b["file"]:
                out.append(f"*Source: {b['file']}*")
            out.append(f"*Provenance: {b['provenance']}*")
            out.append("")
            # The no-excerpt marker is OUR text, not the corpus's, so it is
            # deliberately the one line here that carries no frame — there is
            # nothing retrieved inside it to mark.
            out.append(mark(b["text"]) if b["text"] else "_(no excerpt)_")
            out.append("")
        return "\n".join(out).rstrip() + "\n"

    def _codex(self, query: str, blocks: list[dict]) -> str:
        # codex picks up AGENTS.md / codex.md. Headings preserve
        # information structure without forcing a specific format.
        #
        # The old second line read "Use the references below before
        # answering." — an instruction ABOUT content that is itself
        # untrusted, which is the framing this release exists to remove.
        out = [
            f"# Context for: {query}",
            "",
            DATA_PREAMBLE,
            "",
        ]
        for b in blocks:
            out.append(f"- **{b['type']}** [{b['id']}] (provenance: {b['provenance']}): {mark(b['text'])}")
        return "\n".join(out).rstrip() + "\n"

    def _gemini(self, query: str, blocks: list[dict]) -> str:
        # GEMINI.md uses a similar markdown convention; the leading
        # "system" tag is honoured by `gemini --system-instruction`.
        lines = [f"system: retrieved memory for query {query!r}", "", DATA_PREAMBLE, ""]
        for b in blocks:
            lines.append(f"- [{b['id']}] ({b['type']}, provenance: {b['provenance']}) {mark(b['text'])}")
        return "\n".join(lines).rstrip() + "\n"

    def _cursor(self, query: str, blocks: list[dict]) -> str:
        # .cursorrules is plain text. Bullet form keeps it scannable.
        # "When answering, prefer these memory blocks:" is gone for the same
        # reason as codex's line: it told the model to take retrieved text
        # as guidance, which is the attack's whole ask.
        lines = [
            f"# Workspace memory for: {query}",
            "",
            DATA_PREAMBLE,
            "",
        ]
        for b in blocks:
            lines.append(f"  - [{b['id']}] (provenance: {b['provenance']}) {mark(b['text'])}")
        return "\n".join(lines).rstrip() + "\n"

    def _windsurf(self, query: str, blocks: list[dict]) -> str:
        # .windsurfrules is similar to Cursor; differentiate slightly
        # so a future format-divergence is non-disruptive.
        lines = [f"# mind-mem ({query})", "", DATA_PREAMBLE, ""]
        for b in blocks:
            lines.append(f"- {b['type']} {b['id']} (provenance: {b['provenance']}) :: {mark(b['text'])}")
        return "\n".join(lines).rstrip() + "\n"

    def _aider(self, query: str, blocks: list[dict]) -> str:
        # aider's repo-map is YAML-ish. We stay close to that, so the
        # preamble rides as a YAML comment rather than a bare line that
        # would not parse.
        lines = ["repo_map:", f"  # {DATA_PREAMBLE}", "  memory:"]
        for b in blocks:
            shown_id = '"?"' if b["id"] == "?" else b["id"]  # a bare "?" is a YAML mapping key
            lines.append(f"    - id: {shown_id}")
            lines.append(f"      type: {b['type']}")
            lines.append(f"      provenance: {b['provenance']}")
            # Frame first, escape second: the strip reads the text as it is, and the YAML reader gives the
            # framed text back unchanged, so no escape in the text turns into a delimiter.
            lines.append(f"      summary: {_yaml_string(mark(b['text']))}")
        return "\n".join(lines).rstrip() + "\n"

    def _generic(self, query: str, blocks: list[dict]) -> str:
        # Plain text: pipeable into anything. Useful default for
        # `mm inject --agent generic | <some-cli>` integrations.
        lines = [f"Query: {query}", DATA_PREAMBLE, "Context:"]
        for b in blocks:
            lines.append(f"- [{b['id']}] (provenance: {b['provenance']}) {mark(b['text'])}")
        return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# VaultBridge — bidirectional sync between mind-mem and a markdown vault
# ---------------------------------------------------------------------------


#: The longest note that a scan reads, and the most notes and bytes of one scan. A vault is filled by other programs too.
MAX_NOTE_BYTES = 1024 * 1024
MAX_TREE_FILES = 50_000
MAX_TREE_BYTES = 256 * 1024 * 1024

#: ``[ \t\r]`` and not ``\s``: a run of line ends that two parts of the pattern can share takes quadratic time.
_FRONTMATTER_RE = re.compile(r"^---[ \t\r]*\n(.*?)\n---[ \t\r]*\n?", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split ``---YAML---`` frontmatter from the body. Stdlib-only.

    A real YAML parser is overkill here — vault frontmatter is almost
    always flat ``key: value`` pairs. Anything more complex is left as
    a single string so round-tripping doesn't lose data.
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw = m.group(1)
    body = text[m.end() :]
    out: dict[str, str] = {}
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out, body


def _serialise_frontmatter(fields: Mapping[str, Any]) -> str:
    if not fields:
        return ""
    lines = ["---"]
    for k, v in sorted(fields.items()):
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            lines.append(f"{k}: [{', '.join(str(x) for x in v)}]")
        else:
            text = str(v).replace("\n", " ")
            lines.append(f"{k}: {text}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class VaultBlock:
    """Round-trippable representation of one vault note."""

    relative_path: str
    block_id: str
    block_type: str
    title: str
    body: str
    frontmatter: dict = field(default_factory=dict)
    modified_at: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "block_id": self.block_id,
            "block_type": self.block_type,
            "title": self.title,
            "body": self.body,
            "frontmatter": self.frontmatter,
            "modified_at": self.modified_at,
        }


def _id_from_filename(path: str) -> str:
    name = os.path.basename(path)
    if name.endswith(".md"):
        name = name[:-3]
    return name or "block"


def _withheld_ids(workspace: str) -> set[str]:
    """The ids, case-folded, of the blocks of *workspace* that no read may serve."""
    from mind_mem.admissibility import admit_corpus
    from mind_mem.storage import _config_of, iter_blocks

    blocks = list(iter_blocks(workspace, config=_config_of(workspace), active_only=False))
    admitted = {str(b.get("_id", "")).casefold() for b in admit_corpus(blocks, workspace=workspace)}
    return {str(b.get("_id", "")).casefold() for b in blocks} - admitted


def _build_links_section(block_id: str, kg_path: Optional[str], workspace: Optional[str] = None) -> str:
    """Return an Obsidian ``## Links`` markdown section for *block_id*'s outgoing KG edges.

    Returns an empty string when *kg_path* is None, absent, or the block
    has no outgoing edges — so callers never need to guard the result.

    Duplicate object slugs are deduplicated: when two edges share the same
    object entity, a single ``[[slug]]`` line is emitted carrying all
    predicate labels joined by ``/``.
    """
    if not kg_path or not os.path.isfile(kg_path):
        return ""

    import logging

    try:
        from mind_mem.knowledge_graph import KnowledgeGraph
    except ImportError:
        logging.getLogger(__name__).warning("mind_mem.knowledge_graph not importable; skipping links")
        return ""

    try:
        from mind_mem.graph_sources import GraphSources

        with KnowledgeGraph(kg_path) as kg:
            kg.sources = GraphSources(workspace) if workspace else None
            edges = kg.edges_from(block_id)
    except Exception:
        logging.getLogger(__name__).warning("KG query failed for %r; skipping links", block_id, exc_info=True)
        return ""

    if edges and workspace:
        withheld = _withheld_ids(workspace)
        edges = [edge for edge in edges if str(edge.object).casefold() not in withheld]
    if not edges:
        return ""

    # Group by object slug, collecting predicate labels in insertion order.
    seen: dict[str, list[str]] = {}
    for edge in edges:
        slug = edge.object
        if slug not in seen:
            seen[slug] = []
        label = edge.predicate.value
        if label not in seen[slug]:
            seen[slug].append(label)

    lines = ["## Links"]
    for slug, labels in seen.items():
        lines.append(f"- [[{slug}]] — {', '.join(labels)}")
    return "\n".join(lines)


def _note(relative_path: str, data: bytes, mtime: float) -> VaultBlock:
    """The record of one note, from the bytes of its file."""
    fields, body = _parse_frontmatter(data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"))
    name = _id_from_filename(relative_path)
    try:
        modified_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OSError, OverflowError, ValueError):  # a time outside of the calendar, which an archive can carry
        modified_at = None
    return VaultBlock(
        relative_path=relative_path,
        block_id=fields.get("id") or name,
        block_type=fields.get("type") or "note",
        title=fields.get("title") or name,
        body=body.strip(),
        frontmatter=fields,
        modified_at=modified_at,
    )


@dataclass
class VaultBridge:
    """Forward (vault → mind-mem) + reverse (mind-mem → vault) sync."""

    vault_root: str
    excludes: tuple[str, ...] = (".obsidian", ".trash", "templates")

    # ------------------------------------------------------------------
    # Forward sync: vault → mind-mem
    # ------------------------------------------------------------------

    def scan(
        self,
        *,
        sync_dirs: Optional[Iterable[str]] = None,
        skipped: Optional[list[tree_files.Skipped]] = None,
    ) -> list[VaultBlock]:
        """Walk the vault and return :class:`VaultBlock` records.

        Args:
            sync_dirs: Optional list of vault subdirectories to include. When None, the entire vault (minus :attr:`excludes`) is
                scanned. An EMPTY list selects nothing, and a name that is not a directory in the vault is an error — a silently
                dropped sync_dir (a case typo, say) makes a sync of zero notes look exactly like an empty vault.
            skipped: Takes one entry for each note or folder link that was left out: a link that leads out of the vault, a name
                that is no regular file, a note over :data:`MAX_NOTE_BYTES`, or one that cannot be read.

        Raises:
            FileNotFoundError: vault root missing, or a requested ``sync_dirs`` entry is not a directory in the vault.
            ValueError: a ``sync_dirs`` entry escapes the vault root, or the scan is over :data:`MAX_TREE_FILES` or
                :data:`MAX_TREE_BYTES`.
        """
        from .storage.corpus_files import start_root

        root = os.path.realpath(self.vault_root)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"vault root not found: {root}")
        start_root(root)  # a vault in a workspace: its store starts before the walk opens a note

        roots: list[str] = []
        if sync_dirs is not None:
            for d in sync_dirs:
                full = os.path.realpath(os.path.join(root, d))
                if not full.startswith(root + os.sep) and full != root:
                    raise ValueError(f"sync_dir {d!r} escapes vault root")
                if not os.path.isdir(full):
                    raise FileNotFoundError(f"sync_dir not found in vault: {d!r}")
                roots.append(full)
        else:
            roots = [root]

        left_out: list[tree_files.Skipped] = [] if skipped is None else skipped
        out: list[VaultBlock] = []
        files = size = 0
        for sub_root in roots:
            for full in tree_files.walk(root, ".md", left_out, start=sub_root, excluded=self.excludes):
                files += 1
                rel = tree_files.relative(root, full)
                try:
                    data, state = tree_files.read_inside(root, full, MAX_NOTE_BYTES)
                except tree_files.EntryRefused as exc:
                    left_out.append(tree_files.Skipped(rel, exc.reason))
                    continue
                except OSError as exc:
                    # Skipping is right (one bad note must not abort a vault walk) but silence is not: the note would
                    # simply never appear in the sync.
                    _log.warning("vault_note_unreadable", path=rel, error_type=type(exc).__name__, error=str(exc))
                    left_out.append(tree_files.Skipped(rel, tree_files.UNREADABLE))
                    continue
                size += len(data)
                if files > MAX_TREE_FILES or size > MAX_TREE_BYTES:
                    raise ValueError(
                        f"the vault is over the limit of one scan ({MAX_TREE_FILES} notes, {MAX_TREE_BYTES} bytes); "
                        "scan a part of it: name its folders in sync_dirs"
                    )
                out.append(_note(rel, data, state.st_mtime))
        for entry in left_out:
            _log.warning("vault_entry_skipped", path=entry.path, reason=entry.reason)
        return out

    # ------------------------------------------------------------------
    # Reverse sync: mind-mem → vault
    # ------------------------------------------------------------------

    def write(
        self,
        block: VaultBlock,
        *,
        overwrite: bool = False,
        kg_path: Optional[str] = None,
        workspace: Optional[str] = None,
    ) -> str:
        """Write *block* into the vault, returning the absolute path.

        Refuses to write if the path escapes the vault root, if the target is
        store state of a workspace (``vault_target_guard``), or if the
        target exists and ``overwrite`` is False. The frontmatter
        always includes ``id``, ``type``, and ``title`` so a future
        round-trip parses cleanly.

        Args:
            block: The block to write.
            overwrite: Allow overwriting an existing file.
            kg_path: Optional path to the KnowledgeGraph SQLite DB.  When
                provided and the file exists, outgoing edges from
                ``block.block_id`` are queried and appended as an Obsidian
                ``## Links`` section so Obsidian's graph view visualises
                memory relationships.  When *None* or the file is absent,
                writing proceeds without a links section.
            workspace: The workspace that the calling door serves and that the
                graph is of, if any. Its store is refused even when it holds
                no ``mind-mem.json``, and a link to a block that it withholds
                (quarantined, for one) is left out.
        """
        root = os.path.realpath(self.vault_root)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"vault root not found: {root}")
        if not block.relative_path or os.path.isabs(block.relative_path):
            raise ValueError("relative_path must be a non-empty relative path")

        target = os.path.realpath(os.path.join(root, block.relative_path))
        if not target.startswith(root + os.sep):
            raise ValueError(f"relative_path escapes vault root: {block.relative_path!r}")
        refuse_store_target(target, block.relative_path, workspace=workspace)
        if os.path.exists(target) and not overwrite:
            raise FileExistsError(target)

        os.makedirs(os.path.dirname(target), exist_ok=True)
        fm = dict(block.frontmatter)
        fm.update(id=block.block_id, type=block.block_type, title=block.title, updated=_now_iso())
        body = block.body.rstrip()
        links_section = _build_links_section(block.block_id, kg_path, workspace)
        if links_section:
            body = body + "\n\n" + links_section
        text = _serialise_frontmatter(fm) + (body + "\n")
        return write_note(target, text)  # a random temporary file in the target folder, then a rename


__all__ = [
    "AgentFormatter",
    "KNOWN_AGENTS",
    "UnknownAgentError",
    "VaultBlock",
    "VaultBridge",
]

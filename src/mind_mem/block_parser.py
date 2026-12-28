#!/usr/bin/env python3
"""Mind Mem Block Parser v1.0 — Self-hosted, zero external dependencies.

Parses Schema v1.0 + v2.0 blocks from markdown files.
Returns JSON array of blocks with fields, lists, and nested structures.

Usage:
    python3 maintenance/block_parser.py <file> [--id-pattern REGEX] [--json] [--active-only]
    python3 maintenance/block_parser.py decisions/DECISIONS.md --json
    python3 maintenance/block_parser.py tasks/TASKS.md --active-only --json

As library:
    from .block_parser import parse_file, parse_blocks, get_active
    blocks = parse_file("decisions/DECISIONS.md")
    active = get_active(blocks)
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, cast

from .file_share import open_text
from .observability import get_logger
from .terminal_text import plain_output
from .value_lines import VALUE_LINE, end_of_value_lines, with_value_lines

_log = get_logger("block_parser")

# DoS guard only — NOT a normal operating limit. A persistent-memory corpus legitimately grows to many MB; the cap
# must be far above real workspace sizes so it never silently drops accumulated memory. Over this bound parse_file()
# emits a LOUD warning and truncates only at a block boundary (it never silently discards blocks within the cap).
MAX_PARSE_SIZE = 64_000_000  # 64 MB


class BlockTextError(RuntimeError):
    """What :func:`parse_blocks` raises on a text that is no block text; any other error of it is a fault of the parser."""


class BlockCorruptedError(ValueError):
    """Raised when a block fails to parse due to malformed content.

    Attributes: ``block_line_number`` (1-based line of the block header), ``file_path`` (of the file being
    parsed, if available), ``context`` (surrounding lines for debugging).
    """

    def __init__(self, message: str, *, block_line_number: int = 0, file_path: str = "", context: str = ""):
        super().__init__(message)
        self.block_line_number = block_line_number
        self.file_path = file_path
        self.context = context


# Entity ID patterns recognized in block content
_ENTITY_ID_RE = re.compile(
    r"\b(D-\d{8}-\d{3}|T-\d{8}-\d{3}|INC-\d{8}-[a-z0-9-]+"
    r"|PRJ-[a-z0-9-]+|PER-[a-z0-9-]+|TOOL-[a-z0-9-]+"
    r"|C-\d{8}-\d{3}|DREF-\d{8}-\d{3}|I-\d{8}-\d{3})\b"
)

#: A block header line, on the raw line (no strip): every reader that finds a block uses this rule.
BLOCK_HEADER_RE = re.compile(r"^\[([A-Z]+-[^\]]+)\]\s*$")
# Date pattern YYYY-MM-DD, both separators: a slash-dated corpus otherwise records no ``_dates`` at all.
_DATE_RE = re.compile(r"\b(\d{4}[-/]\d{2}[-/]\d{2})\b")


#: What may follow a day in a ``Date`` field with no word boundary between them: a time of day, or the sign of UTC.
_TIME_AHEAD = r"(?=[Tt][0-9]{2}(?:[^A-Za-z_]|$)|[Zz](?:[^A-Za-z0-9_]|$))"
_DAY_RE = re.compile(r"\b(\d{4}[-/]\d{2}[-/]\d{2})(?:\b|" + _TIME_AHEAD + ")")
#: The same rule as :data:`_DAY_RE` in the pattern syntax of PostgreSQL.
DAY_SQL_PATTERN = r"\m([0-9]{4}[-/][0-9]{2}[-/][0-9]{2})(?:\M|" + _TIME_AHEAD + ")"


def canonical_day(raw: object) -> str:
    """The leading calendar day of *raw* as ``YYYY-MM-DD``, or "" if there is none.

    THE single place a ``Date:`` field becomes a comparable value. Both the
    Python recall filter and the SQL push-down compare dates LEXICOGRAPHICALLY,
    which is only valid on a canonical form: "/" is 0x2F and "-" is 0x2D, so a
    slash-stamped day sorts as though it were the last instant of its year.
    Measured on the shipped path before this existed, for a block really dated
    2026-05-20 and stamped ``2026/05/20 (Wed) 02:21``: an ``until=2026-12-31``
    bound DROPPED it and a ``since=2026-08-01`` bound SERVED it -- silent loss
    in one direction and silent over-serving in the other, on the same block.

    Only bounds inside the block's own calendar year were affected, because the
    year digits are compared first; that is why the failure survived casual
    testing.

    Returns "" rather than raising: an unparseable date must remain "undated",
    which every caller already handles, and must never become a date that
    happens to sort somewhere convenient.
    """
    if not isinstance(raw, str):
        return ""
    m = _DAY_RE.search(raw)
    if not m:
        return ""
    return m.group(1).replace("/", "-")


# Negation patterns for detecting negated blocks
_NEGATION_RE = re.compile(
    r"\b(not|never|don't|won't|shouldn't|cannot|can't|doesn't|didn't"
    r"|wasn't|isn't|aren't|weren't|hasn't|haven't|wouldn't|couldn't"
    r"|no\s+\w+|none)\b",
    re.IGNORECASE,
)


# Nested dict fields recognized in ConstraintSignature parsing
_DICT_FIELDS = {"scope", "axis", "lifecycle"}


def continues_field(line: str) -> bool:
    """True when the reader appends *line* to the scalar field above it: a 2+ space indent, not a list item."""
    return line.startswith("  ") and not line.lstrip().startswith("-")


def without_mark(text: str) -> str:
    """*text* without a byte order mark at its start, which would hide a block header in the first line."""
    return text.removeprefix("\ufeff")


def parse_blocks(text: str) -> list[dict]:
    """Parse all [ID] blocks from text. Returns list of dicts.

    Each dict has:
      - _id: the block ID (e.g. "D-20260213-001")
      - _line: line number where block starts (1-based)
      - Key: Value fields as strings
      - List fields (Sources, History, etc.) as lists of strings
      - ConstraintSignatures as list of dicts (v2.0)

    Raises :class:`BlockTextError` for a value that is no string, or a list field that the text also gives a scalar.
    """
    if not isinstance(text, str):
        raise BlockTextError(f"block text must be a string, got {type(text).__name__}")
    lines = without_mark(text).split("\n")
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_field: str | None = None
    in_constraint_sigs = False
    current_sig: dict[str, Any] | None = None
    current_sig_field: str | None = None
    in_ops = False
    current_op: dict[str, Any] | None = None
    current_op_field: str | None = None
    range_indent = 0
    in_patch = False
    pending_hash: list[str] = []
    value_end, value_empty = -1, False  # last line of the open value, and whether that value has no text yet

    for i, line in enumerate(lines):
        if i <= value_end:  # a marked line that its run took already
            continue
        lineno = i + 1

        id_match = BLOCK_HEADER_RE.match(line)  # new block header: [ID]
        if id_match:
            pending_hash.clear()
            if current is not None:
                _finalize_ops(current, in_ops, current_op)
                _finalize_block(current, in_constraint_sigs, current_sig)
                _enrich_fact_keys(current)
                blocks.append(current)
            current = {"_id": id_match.group(1), "_line": lineno}
            current_field = None
            in_constraint_sigs = False
            current_sig = None
            current_sig_field = None
            in_ops = False
            current_op = None
            current_op_field = None
            in_patch = False
            continue

        if current is None:
            continue

        # A marked line is text of the value that ends on the line above it, whatever it looks like.
        if current_field and value_end == i - 1 and line.startswith(VALUE_LINE):
            end = end_of_value_lines(lines, i)
            current[current_field] = with_value_lines(current[current_field], lines[i:end], value_empty)
            value_end, value_empty = end - 1, False
            continue

        # A held '#' line belongs to this block once any further block content follows it.
        if pending_hash and line.strip() and not line.lstrip().startswith("#"):
            for held in pending_hash:
                _keep_unparsed(current, held)
            pending_hash.clear()

        # ConstraintSignatures: or ConstraintSignature: section start (accept both)
        if re.match(r"^ConstraintSignatures?:\s*$", line):
            in_constraint_sigs = True
            current["ConstraintSignatures"] = []
            current_field = "ConstraintSignatures"
            current_sig = None
            current_sig_field = None
            continue

        # Inside ConstraintSignatures block
        if in_constraint_sigs:
            # New signature item: - id: CS-...
            sig_start = re.match(r"^- id:(.+)$", line)
            if sig_start:
                if current_sig is not None:
                    _finalize_sig(current_sig)
                    sigs = current["ConstraintSignatures"]
                    if not isinstance(sigs, list):
                        raise BlockTextError("invariant violated: ConstraintSignatures is not a list")
                    sigs.append(current_sig)
                current_sig = {"id": sig_start.group(1).strip()}
                current_sig_field = None
                continue

            # Nested list inside sig (e.g. evidence:, conditions:, exceptions:, tags:)
            if current_sig is not None:
                # Sub-field with inline value
                sig_kv = re.match(r"^  ([a-z_]+):\s(.+)$", line)
                if sig_kv:
                    key, val = sig_kv.group(1), sig_kv.group(2).strip()
                    current_sig_field = key
                    # Parse inline lists [a, b, c]
                    if val.startswith("[") and val.endswith("]"):
                        current_sig[key] = _parse_inline_list(val)
                    # Parse inline dicts { key: val, ... }
                    elif val.startswith("{") and val.endswith("}"):
                        current_sig[key] = _parse_inline_dict(val)
                    else:
                        current_sig[key] = _coerce_value(val)
                    continue

                # Sub-field with no inline value (block list follows)
                sig_key_only = re.match(r"^  ([a-z_]+):\s*$", line)
                if sig_key_only:
                    key = sig_key_only.group(1)
                    current_sig_field = key
                    current_sig[key] = []
                    continue

                # Nested dict sub-fields at 4-space indent (scope, axis, lifecycle)
                nested_kv = re.match(r"^    ([a-z_]+):\s(.+)$", line)
                if nested_kv and current_sig_field in _DICT_FIELDS:
                    parent = current_sig_field
                    if parent is None:
                        raise BlockTextError("invariant violated: current_sig_field is None inside nested_kv branch")
                    if not isinstance(current_sig.get(parent), dict):
                        current_sig[parent] = {}
                    parent_dict = cast(dict[str, Any], current_sig[parent])
                    key, val = nested_kv.group(1), nested_kv.group(2).strip()
                    if val.startswith("[") and val.endswith("]"):
                        parent_dict[key] = _parse_inline_list(val)
                    elif val.startswith("{") and val.endswith("}"):
                        parent_dict[key] = _parse_inline_dict(val)
                    else:
                        parent_dict[key] = _coerce_value(val)
                    continue

                # Nested sub-sub-fields at 6-space indent (e.g. scope.time)
                time_kv = re.match(r"^      ([a-z_]+):\s(.+)$", line)
                if time_kv and current_sig_field in _DICT_FIELDS:
                    parent = current_sig_field
                    if parent is None:
                        raise BlockTextError("invariant violated: current_sig_field is None inside time_kv branch")
                    if not isinstance(current_sig.get(parent), dict):
                        current_sig[parent] = {}
                    parent_dict = cast(dict[str, Any], current_sig[parent])
                    if "time" not in parent_dict:
                        parent_dict["time"] = {}
                    key, val = time_kv.group(1), time_kv.group(2).strip()
                    time_dict = cast(dict[str, Any], parent_dict["time"])
                    time_dict[key] = _coerce_value(val)
                    continue

                # A key-only nested sub-field (e.g. "    time:") opens a mapping whose
                # 6-space entries follow; it is structure, not stray text.
                nested_key_only = re.match(r"^    ([a-z_]+):\s*$", line)
                if nested_key_only and current_sig_field in _DICT_FIELDS:
                    parent = current_sig_field
                    if not isinstance(current_sig.get(parent), dict):
                        current_sig[parent] = {}
                    cast(dict[str, Any], current_sig[parent]).setdefault(nested_key_only.group(1), {})
                    continue

                # List items under sig sub-fields
                sig_list_item = re.match(r"^  - (.+)$", line)
                if sig_list_item and current_sig_field:
                    sig_field_val = current_sig.get(current_sig_field)
                    if isinstance(sig_field_val, list):
                        sig_field_val.append(sig_list_item.group(1).strip())
                    continue

                # End of ConstraintSignatures: blank line or new top-level field
                if line.strip() == "" or re.match(r"^[A-Z][A-Za-z]+:", line):
                    if current_sig is not None:
                        _finalize_sig(current_sig)
                        sigs2 = current["ConstraintSignatures"]
                        if not isinstance(sigs2, list):
                            raise BlockTextError("invariant violated: ConstraintSignatures is not a list (end-of-block)")
                        sigs2.append(current_sig)
                    in_constraint_sigs = False
                    current_sig = None
                    current_sig_field = None
                    # Fall through to normal field parsing if it's a field line
                    if line.strip() == "":
                        continue

            else:
                # Blank line with no current sig = end of ConstraintSignatures
                if line.strip() == "":
                    in_constraint_sigs = False
                    continue

        # Ops: section start
        if re.match(r"^Ops:\s*$", line):
            in_ops = True
            current["Ops"] = []
            current_field = "Ops"
            current_op = None
            current_op_field = None
            in_patch = False
            continue

        # Inside Ops block
        if in_ops:
            # Multiline patch content (4+ space indent while in_patch)
            if in_patch:
                if current_op is None:
                    raise BlockTextError("invariant violated: in_patch is True but current_op is None")
                patch_line = re.match(r"^    (.*)$", line)
                if patch_line:
                    current_op.setdefault("patch", [])
                    patch_val = current_op["patch"]
                    if not isinstance(patch_val, list):
                        raise BlockTextError("invariant violated: patch value is not a list")
                    patch_val.append(patch_line.group(1))
                    continue
                else:
                    # End of patch block
                    in_patch = False
                    # Join patch lines into single string
                    if "patch" in current_op and isinstance(current_op["patch"], list):
                        current_op["patch"] = "\n".join(current_op["patch"])
                    # Fall through to check if this line starts a new op or field

            # New operation: - op: <type>
            op_start = re.match(r"^\s*-\s*op:\s*(\S+)\s*$", line)
            if op_start:
                if current_op is not None:
                    ops_list = current["Ops"]
                    if not isinstance(ops_list, list):
                        raise BlockTextError("invariant violated: Ops is not a list")
                    ops_list.append(current_op)
                current_op = {"op": op_start.group(1)}
                current_op_field = None
                in_patch = False
                continue

            # Op sub-fields at 2-space indent
            if current_op is not None:
                op_kv = re.match(r"^\s{2,}([a-z_]+):\s(.+)$", line)
                held_range = current_op.get("range") if current_op_field == "range" else None
                if op_kv and isinstance(held_range, dict) and _indent(line) > range_indent:
                    # A line that is deeper than ``range:`` is a key of the range, not of the op.
                    held_range[op_kv.group(1)] = op_kv.group(2).strip()
                    continue
                if op_kv:
                    key, val = op_kv.group(1), op_kv.group(2).strip()
                    current_op_field = key
                    if val == "|":
                        # Start multiline patch
                        in_patch = True
                        current_op["patch"] = []
                    else:
                        current_op[key] = _coerce_value(val)
                    continue

                # Op sub-field with no inline value
                op_key_only = re.match(r"^\s{2,}([a-z_]+):\s*$", line)
                if op_key_only:
                    key = op_key_only.group(1)
                    current_op_field = key
                    current_op[key] = {}
                    range_indent = _indent(line)
                    continue

            # End of Ops: blank line or new top-level field
            if line.strip() == "" or re.match(r"^[A-Z][A-Za-z]+:", line):
                if current_op is not None:
                    ops_list2 = current["Ops"]
                    if not isinstance(ops_list2, list):
                        raise BlockTextError("invariant violated: Ops is not a list (end-of-block)")
                    ops_list2.append(current_op)
                in_ops = False
                current_op = None
                current_op_field = None
                in_patch = False
                if line.strip() == "":
                    continue
                # Fall through to normal field parsing

        # Normal field: Key: Value
        field_match = re.match(r"^([A-Z][A-Za-z]+):\s(.+)$", line)
        if field_match:
            key, val = field_match.group(1), field_match.group(2).strip()
            if key in current:
                # A repeated key keeps the last value, as before; the value it
                # replaces is kept verbatim so no consumer can ignore it.
                _keep_unparsed(current, f"{key}: {current[key]}")
            current[key] = val
            current_field = key
            value_end, value_empty = i, not val
            continue

        # Field with no inline value (list follows)
        field_empty = re.match(r"^([A-Z][A-Za-z]+):\s*$", line)
        if field_empty:
            key = field_empty.group(1)
            if key in current:
                # A repeated list key replaces the earlier list, as before; the
                # replaced items are kept verbatim for the merge identity.
                old = current[key]
                for item in old if isinstance(old, list) else [old]:
                    _keep_unparsed(current, f"{key}: {item}")
            current[key] = []
            current_field = key
            value_end, value_empty = i, True
            continue

        # List item under current field
        list_item = re.match(r"^- (.+)$", line)
        if list_item and current_field:
            field_val = current.get(current_field)
            if isinstance(field_val, list):
                field_val.append(list_item.group(1).strip())
            elif isinstance(field_val, str):
                # Convert scalar to list
                current[current_field] = [field_val, list_item.group(1).strip()]
            value_end, value_empty = i, not list_item.group(1).strip()
            continue

        # Indented list item (History entries etc.)
        indented_item = re.match(r"^\s+- (.+)$", line)
        if indented_item and current_field:
            field_val2 = current.get(current_field)
            if isinstance(field_val2, list):
                field_val2.append(indented_item.group(1).strip())
                value_end, value_empty = i, not indented_item.group(1).strip()
            else:
                _keep_unparsed(current, line)  # an item under a single-value field
            continue

        if current_field and continues_field(line):  # indented text appends to the previous scalar field
            continuation = line.strip()
            cont_val = current.get(current_field)
            if continuation and isinstance(cont_val, str):
                current[current_field] = cont_val + "\n" + continuation
                continue

        # Blank line: don't break current block
        if line.strip() == "":
            continue

        # Section separator
        if re.match(r"^-{3,}\s*$", line):
            pending_hash.clear()
            if current is not None:
                _finalize_ops(current, in_ops, current_op)
                _finalize_block(current, in_constraint_sigs, current_sig)
                _enrich_fact_keys(current)
                blocks.append(current)
                current = None
                current_field = None
                in_constraint_sigs = False
                current_sig = None
                in_ops = False
                current_op = None
                in_patch = False
            continue

        # Anything else inside a block (a lowercase key, a nested mapping line,
        # free text) is kept verbatim so no consumer can treat two blocks as
        # identical while ignoring text the fields above never captured.
        # A '#' line is held back: it belongs to the block only if more block
        # content follows it, otherwise it is the next section's heading.
        if current is not None:
            if line.lstrip().startswith("#"):
                pending_hash.append(line.rstrip())
                continue
            _keep_unparsed(current, line)

    # Last block. A '#' line held back at end of file has no next section to
    # belong to, so it stays with the block (fail closed for merge identity).
    if current is not None:
        for held in pending_hash:
            _keep_unparsed(current, held)
        _finalize_ops(current, in_ops, current_op)
        _finalize_block(current, in_constraint_sigs, current_sig)
        _enrich_fact_keys(current)
        blocks.append(current)

    return blocks


def _keep_unparsed(block: dict[str, Any], line: str) -> None:
    unparsed = block.setdefault("_unparsed", [])
    if isinstance(unparsed, list):
        unparsed.append(line.rstrip())


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _strings_in(value: Any) -> list[str]:
    """Each text value inside a constraint signature, at any depth."""
    if isinstance(value, str):
        return [value]
    nested = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [text for item in nested for text in _strings_in(item)]


def _enrich_fact_keys(block: dict) -> None:
    """Extract and attach fact key fields: _entities, _dates, _has_negation."""
    # Collect all text content from the block (non-underscore fields)
    texts = []
    for key, val in block.items():
        if key.startswith("_"):
            continue
        if isinstance(val, str):
            texts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    texts.append(item)
                elif key == "ConstraintSignatures":
                    texts.extend(_strings_in(item))
    full_text = " ".join(texts)

    block["_entities"] = sorted(set(_ENTITY_ID_RE.findall(full_text)))
    block["_dates"] = sorted(set(_DATE_RE.findall(full_text)))
    block["_has_negation"] = bool(_NEGATION_RE.search(full_text))


def _finalize_ops(block: dict[str, Any], in_ops: bool, current_op: dict[str, Any] | None) -> None:
    """Finalize Ops section, closing any open operation."""
    if in_ops and current_op is not None:
        if "Ops" not in block:
            block["Ops"] = []
        # Join patch lines if still a list
        if "patch" in current_op and isinstance(current_op["patch"], list):
            current_op["patch"] = "\n".join(current_op["patch"])
        ops = block["Ops"]
        if not isinstance(ops, list):
            raise BlockTextError("invariant violated: Ops is not a list in _finalize_ops")
        ops.append(current_op)


def _finalize_block(block: dict[str, Any], in_sigs: bool, current_sig: dict[str, Any] | None) -> None:
    """Finalize a block, closing any open ConstraintSignatures."""
    if in_sigs and current_sig is not None:
        _finalize_sig(current_sig)
        if "ConstraintSignatures" not in block:
            block["ConstraintSignatures"] = []
        sigs = block["ConstraintSignatures"]
        if not isinstance(sigs, list):
            raise BlockTextError("invariant violated: ConstraintSignatures is not a list in _finalize_block")
        sigs.append(current_sig)


def _finalize_sig(sig: dict[str, Any]) -> None:
    """Ensure sig has all expected fields with defaults."""
    defaults = {
        "domain": "other",
        "subject": "",
        "predicate": "",
        "object": "",
        "modality": "may",
        "priority": 1,
        "scope": {"projects": [], "channels": [], "users": [], "time": {"start": None, "end": None}},
        "conditions": [],
        "exceptions": [],
        "evidence": [],
        "tags": [],
    }
    for k, v in defaults.items():
        if k not in sig:
            sig[k] = v


def _parse_inline_list(s: str) -> list[Any]:
    """Parse [a, b, c] -> ['a', 'b', 'c']. Supports quoted strings for values with commas."""
    inner = s[1:-1].strip()
    if not inner:
        return []
    if '"' in inner:
        items: list[str] = []
        current: list[str] = []
        in_quotes = False
        for ch in inner:
            if ch == '"':
                in_quotes = not in_quotes
            elif ch == "," and not in_quotes:
                items.append("".join(current).strip().strip('"'))
                current = []
            else:
                current.append(ch)
        if current:
            items.append("".join(current).strip().strip('"'))
        return [_coerce_value(x) for x in items if x]
    return [_coerce_value(x.strip()) for x in inner.split(",") if x.strip()]


def _parse_inline_dict(s: str) -> dict[str, Any]:
    """Parse { key: val, key2: val2 } -> dict. Quote-aware comma splitting (as :func:`_parse_inline_list`)."""
    inner = s[1:-1].strip()
    if not inner:
        return {}
    if '"' in inner:
        pairs: list[str] = []
        current: list[str] = []
        in_quotes = False
        for ch in inner:
            if ch == '"':
                in_quotes = not in_quotes
            elif ch == "," and not in_quotes:
                pairs.append("".join(current).strip())
                current = []
            else:
                current.append(ch)
        if current:
            pairs.append("".join(current).strip())
    else:
        pairs = [p.strip() for p in inner.split(",")]
    result = {}
    for pair in pairs:
        if ":" in pair:
            k, v = pair.split(":", 1)
            result[k.strip()] = _coerce_value(v.strip().strip('"'))
    return result


def _coerce_value(s: str) -> Any:
    """Coerce string to int/float/bool/None if appropriate."""
    if s in ("null", "none", "None"):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    try:
        return int(s)
    except (ValueError, TypeError):
        pass
    try:
        return float(s)
    except (ValueError, TypeError):
        pass
    return s


def parse_file(filepath: str, *, strict: bool = False) -> list[dict]:
    """Parse blocks from a file path.

    The whole file is read. Only a file over the ``MAX_PARSE_SIZE`` DoS
    guard (64 MB) is truncated, and then only at a block boundary and with
    a loud warning naming the dropped bytes — parsing never silently
    discards blocks inside the cap.

    Args:
        filepath: Path to the markdown file.
        strict: If True, raise BlockCorruptedError on any per-block
            parse failure instead of skipping the block.

    Returns:
        List of parsed block dicts.
    """
    # errors="replace" tolerates non-UTF-8 bytes — on Windows, files written
    # through `open(p, "w")` without encoding= default to the locale codepage
    # (cp1252 on en-US). Production callers should always write UTF-8; the
    # tolerant read is here so a malformed byte does not shadow the whole block from the index.
    # Read the ENTIRE file. A persistent-memory corpus (DECISIONS.md,
    # TASKS.md, ingested haystacks) grows without bound; reading only the
    # first MAX_PARSE_SIZE bytes silently drops every block past the cap
    # — catastrophic, invisible recall loss for any mature workspace.
    with open_text(filepath, errors="replace") as f:
        content = f.read()
    return parse_text(content, filepath, strict=strict)


def parse_text(content: str, filepath: str, *, strict: bool = False) -> list[dict]:
    """The blocks of *content*, the text that a caller read or opened from *filepath*: the body of :func:`parse_file`."""
    if len(content) > MAX_PARSE_SIZE:
        # Over the (generous) DoS guard: truncate ONLY at a real block boundary, LOUD — never silently lose memory.
        original_len = len(content)
        cut = content[:MAX_PARSE_SIZE]
        last_boundary = cut.rfind("\n[")
        while last_boundary > 0 and not cut[last_boundary + 2 : last_boundary + 3].isupper():
            last_boundary = cut.rfind("\n[", 0, last_boundary)
        # No boundary: the one block that is there is cut, and a cut block can lack the line that withholds it.
        content = cut[: max(last_boundary, 0)]
        _log.warning(
            "block_parser_input_over_max_parse_size",
            file=filepath,
            bytes=original_len,
            max_parse_size=MAX_PARSE_SIZE,
            msg=("Corpus file exceeds MAX_PARSE_SIZE; blocks beyond the cap were NOT indexed. Split the file or raise MAX_PARSE_SIZE."),
        )

    blocks = parse_blocks(content)
    valid: list[dict] = []
    for block in blocks:
        try:
            _validate_block(block)
            valid.append(block)
        except (ValueError, TypeError, KeyError) as exc:
            line = block.get("_line", 0)
            bid = block.get("_id", "<unknown>")
            lines = content.split("\n")
            start = max(0, line - 3)
            end = min(len(lines), line + 3)
            ctx = "\n".join(lines[start:end])
            _log.warning(
                "block_corrupted",
                block_id=bid,
                line=line,
                file=filepath,
                error=str(exc),
                context=ctx,
            )
            if strict:
                raise BlockCorruptedError(
                    f"Corrupted block {bid} at line {line} in {filepath}: {exc}",
                    block_line_number=line,
                    file_path=filepath,
                    context=ctx,
                ) from exc
    return valid


def _validate_block(block: dict) -> None:
    """Basic validation of a parsed block. Raises ValueError on problems."""
    if not block.get("_id"):
        raise ValueError("Block missing required _id field")


def chunk_block(
    block: dict,
    max_tokens: int = 400,
    overlap: int = 50,
) -> list[dict]:
    """Split a long block into overlapping chunks for improved recall.

    Each chunk preserves all metadata from the parent block. The chunk's _id
    gets a ".N" suffix (e.g., "D-20260129-001.0", "D-20260129-001.1").
    The Statement/Description field is split into overlapping windows.

    Short blocks (under max_tokens words) are returned as-is in a single-item list.

    Args:
        block: Parsed block dict.
        max_tokens: Maximum words per chunk before splitting.
        overlap: Number of words to overlap between adjacent chunks.

    Returns:
        List of chunk dicts (1 item if block is short enough).
    """
    # Find the primary text field to chunk
    text_field = None
    text_value = ""
    for field in ("Statement", "Description", "Summary", "Title"):
        val = block.get(field, "")
        if isinstance(val, str) and len(val) > len(text_value):
            text_field = field
            text_value = val

    if not text_field or not text_value:
        return [block]

    words = text_value.split()
    if len(words) <= max_tokens:
        return [block]

    # Split into overlapping windows
    chunks = []
    base_id = block.get("_id", "?")
    step = max(1, max_tokens - overlap)
    idx = 0

    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk_text = " ".join(words[start:end])

        chunk = dict(block)  # shallow copy
        chunk["_id"] = f"{base_id}.{idx}"
        chunk["_chunk_index"] = idx
        chunk["_chunk_parent"] = base_id
        chunk[text_field] = chunk_text
        chunks.append(chunk)

        idx += 1
        if end >= len(words):
            break
        start += step

    return chunks


def deduplicate_chunks(results: list[dict]) -> list[dict]:
    """Deduplicate chunked results by base block _id, keeping highest score."""
    best: dict[str, dict] = {}
    for r in results:
        rid = r.get("_id", "")
        # Extract base ID (strip .N suffix)
        base = rid.rsplit(".", 1)[0] if "." in rid and rid.rsplit(".", 1)[1].isdigit() else rid
        if base not in best or r.get("score", 0) > best[base].get("score", 0):
            best[base] = r
    # Preserve original order for equal-score items
    seen = set()
    deduped = []
    for r in results:
        rid = r.get("_id", "")
        base = rid.rsplit(".", 1)[0] if "." in rid and rid.rsplit(".", 1)[1].isdigit() else rid
        if base not in seen and best.get(base) is r:
            seen.add(base)
            deduped.append(r)
    return deduped


def get_active(blocks: list[dict], status_field: str = "Status", active_value: str = "active") -> list[dict]:
    """Filter blocks to only active ones.

    Status spelling is normalised on both sides — surrounding whitespace
    stripped, case folded — because a real corpus holds ``Active`` beside
    ``active`` and they are one state. This is the same normalisation the
    servability check (``enums.is_servable``) and the admissibility gate
    (``admissibility.is_admissible_status``) already apply; an exact-case
    comparison here would withhold from ``active_only`` recall a block
    those layers would happily serve.
    """
    want = active_value.strip().lower() if isinstance(active_value, str) else active_value

    def _matches(value: object) -> bool:
        if isinstance(value, str) and isinstance(want, str):
            return value.strip().lower() == want
        return bool(value == want)

    return [b for b in blocks if _matches(b.get(status_field))]


def get_by_id(blocks: list[dict], block_id: str) -> dict | None:
    """Find a block by its _id."""
    for b in blocks:
        if b.get("_id") == block_id:
            return b
    return None


# CLI interface
@plain_output()
def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Mind Mem Block Parser v1.0")
    parser.add_argument("file", help="Path to markdown file to parse")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--active-only", action="store_true", help="Only show active blocks")
    parser.add_argument("--id-pattern", help="Filter by ID regex pattern")
    parser.add_argument("--field", help="Extract specific field from all blocks")
    args = parser.parse_args()

    blocks = parse_file(args.file)

    if args.active_only:
        blocks = get_active(blocks)

    if args.id_pattern:
        pat = re.compile(args.id_pattern)
        blocks = [b for b in blocks if pat.search(b.get("_id", ""))]

    if args.field:
        for b in blocks:
            val = b.get(args.field)
            if val is not None:
                if args.json:
                    print(json.dumps({"_id": b["_id"], args.field: val}))
                else:
                    print(f"{b['_id']}: {val}")
        sys.exit(0)

    if args.json:
        print(json.dumps(blocks, indent=2, default=str))
    else:
        for b in blocks:
            print(f"\n[{b['_id']}] (line {b.get('_line', '?')})")
            for k, v in b.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, list):
                    print(f"  {k}:")
                    for item in v:
                        if isinstance(item, dict):
                            print(f"    - {json.dumps(item, default=str)}")
                        else:
                            print(f"    - {item}")
                else:
                    print(f"  {k}: {v}")


if __name__ == "__main__":
    _main()

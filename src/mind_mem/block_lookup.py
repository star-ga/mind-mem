# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Fast lookups of one block by id in a corpus file's text.

Split out of block_parser and block_store so neither file grows: every header
the parser accepts holds ``[<id>]`` verbatim, so text without it holds no
such block and needs no parse or scan.
"""

from __future__ import annotations

from typing import Optional

from .block_parser import _ENTITY_ID_RE, BLOCK_HEADER_RE, _parse_content, get_by_id
from .corpus_open import open_corpus


def get_by_id_in_file(filepath: str, block_id: str) -> dict | None:
    """``get_by_id(parse_file(filepath), block_id)``, with no parse when the file text holds no ``[block_id]``.

    Every header the parser accepts contains ``[<id>]`` verbatim, so a file
    without that text holds no such block. A write door calls this for every
    corpus file on every create; a full parse there made seeding quadratic.
    """
    with open_corpus(filepath, errors="replace") as f:  # a replace by another process is waited through on Windows
        content = f.read()
    if f"[{block_id}]" not in content:
        return None
    return get_by_id(_parse_content(content, filepath), block_id)


def _locate_block_in_text(text: str, block_id: str) -> Optional[tuple[int, int, str]]:
    """Return ``(start_line, end_line_exclusive, deleted_content)`` or ``None``.

    Mirrors the scan logic in ``mcp.tools.memory_ops.delete_memory_item``
    so both implementations see the same boundary rules:
    * A block starts at a header line of ``<id>``, and ends at the next
      header line, a ``---`` separator (preceded by a blank line), or EOF.
      A header line is the parser's rule on the raw line
      (:data:`~mind_mem.block_parser.BLOCK_HEADER_RE`): an indented
      ``  [<id>]`` inside a value is text to the parser, so it is text here.

    The separator rule is ``line.startswith("---")``, which is
    ``block_parser``'s rule verbatim. It used to be ``line.strip() ==
    "---"``, which is a *different* rule: it treats an INDENTED ``---`` as
    a boundary where the parser does not. That divergence became load-
    bearing once :func:`_neutralise_value` started escaping a value's
    ``---`` line by indenting it — under the old rule a rewrite of such a
    block would have ended at the escaped line and orphaned the block's
    real tail (Status included) in the file.
    """
    header = f"[{block_id}]"
    if header not in text:  # a header line holds this text verbatim: no scan of a file that cannot hold the block
        return None
    lines = text.split("\n")
    block_start: Optional[int] = None
    block_end: Optional[int] = None
    for i, line in enumerate(lines):
        found = BLOCK_HEADER_RE.match(line) if line.startswith("[") else None
        if found and found.group(1) == block_id:
            block_start = i
        elif block_start is not None and block_end is None:
            if found:
                block_end = i
            elif line.startswith("---"):
                preceding_blank = (i == 0) or (lines[i - 1].strip() == "")
                if preceding_blank:
                    block_end = i + 1
    if block_start is None:
        return None
    if block_end is None:
        block_end = len(lines)
    content = "\n".join(lines[block_start:block_end])
    return block_start, block_end, content


def extract_refs(blocks: list[dict]) -> set[str]:
    """Extract all cross-reference IDs from block fields."""
    refs = set()
    for block in blocks:
        for key, val in block.items():
            if key.startswith("_"):
                continue
            if isinstance(val, str):
                refs.update(_ENTITY_ID_RE.findall(val))
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        refs.update(_ENTITY_ID_RE.findall(item))
    return refs

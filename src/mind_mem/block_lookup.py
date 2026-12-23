# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""The reads of the plain store: a corpus file's blocks, and fast lookups of one block by id in its text.

Split out of block_parser and block_store so neither file grows: every header
the parser accepts holds ``[<id>]`` verbatim, so text without it holds no
such block and needs no parse or scan. A sealed file goes to the caller's
reader of sealed files, or refuses: it never reads as a file with no block.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, TypeVar

from .block_parser import _ENTITY_ID_RE, BLOCK_HEADER_RE, _parse_content, get_by_id
from .file_share import open_text

Reader = Callable[[str], list[dict[str, Any]]]
Finder = Callable[[str, str], "dict[str, Any] | None"]
_Store = TypeVar("_Store")
_T = TypeVar("_T")
#: The first characters of a sealed file (:data:`mind_mem.encryption._MAGICS`) as a tolerant text read gives them.
_SEALED_MARKS = ("MMENC1", "MMKMS1")


def _content(filepath: str) -> tuple[str, bool]:
    """The text of *filepath* as ``parse_file`` reads it, from one open, and whether it is sealed."""
    with open_text(filepath, errors="replace") as f:
        content = f.read()
    return content, content.startswith(_SEALED_MARKS)


def _of_sealed(sealed_door: Callable[..., _T] | None, filepath: str, *args: str) -> _T:
    """What *sealed_door* gives for the sealed file *filepath*; with none it refuses (``passphrase_missing``)."""
    if sealed_door is None:
        from .storage.refusal import refuse_sealed

        refuse_sealed(filepath)
    return sealed_door(filepath, *args)


class CorpusFileReads:
    """The per-file reads of the plain store."""

    #: Reads a sealed file: the decrypt path of the encrypted store that wraps this one. With none, a sealed file refuses.
    read_sealed: Reader | None = None
    #: Looks one id up in a sealed file, by the same store.
    find_sealed: Finder | None = None

    def _blocks_of(self, fpath: str) -> list[dict[str, Any]]:
        content, sealed = _content(fpath)
        return _of_sealed(self.read_sealed, fpath) if sealed else _parse_content(content, fpath)

    def _block_in(self, fpath: str, block_id: str) -> dict[str, Any] | None:
        return get_by_id_in_file(fpath, block_id, self.find_sealed)


def with_sealed_reader(store: _Store, owner: Any) -> _Store:
    """*store* with the reads of *owner*, the encrypted store, for the sealed files; a store of another kind as it is."""
    if isinstance(store, CorpusFileReads):
        store.read_sealed, store.find_sealed = owner._parse_maybe_encrypted, owner._block_in
    return store


def get_by_id_in_file(filepath: str, block_id: str, find_sealed: Finder | None = None) -> dict[str, Any] | None:
    """``get_by_id(parse_file(filepath), block_id)``, with no parse when the file text holds no ``[block_id]``.

    Every header the parser accepts contains ``[<id>]`` verbatim, so a file
    without that text holds no such block. A write door calls this for every
    corpus file on every create; a full parse there made seeding quadratic.
    A sealed file is searched by *find_sealed*, and refuses (``StoreRefused``) with none.
    """
    content, sealed = _content(filepath)
    if sealed:
        return _of_sealed(find_sealed, filepath, block_id)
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

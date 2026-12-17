# Copyright 2026 STARGA, Inc.
"""The provenance an import run writes, held in one place.

An imported block carries four of the five provenance fields (an import has
no session). The same mapping is stamped on every block and handed to the
write gate when the batch opens, so a ``required`` policy that names those
four lets an import through and stores them, and one that names a field the
importer cannot supply refuses the whole batch before anything persists.

The refusal surfaces as an :class:`ImportProvenanceRefused` (an
:class:`~mind_mem.importers.records.ImporterError`), so ``mm import`` exits
with its importer-failure code and one line instead of a traceback.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from .records import ImporterError

__all__ = ["ImportProvenanceRefused", "import_provenance", "refusal_as_import_error"]


class ImportProvenanceRefused(ImporterError):
    """The workspace provenance policy refused an import batch; nothing was written."""


def import_provenance(system: str, token: str) -> dict[str, str]:
    """The provenance parameters of a block imported from *system* (``token`` is its ``imported:<system>`` marker)."""
    return {"actor_id": system, "actor_role": "importer", "tool_id": token, "purpose": "migration-import"}


@contextmanager
def refusal_as_import_error() -> Iterator[None]:
    """Re-raise a provenance-policy refusal as an :class:`ImportProvenanceRefused`."""
    from ..compliance.provenance_policy import ProvenanceRequired

    try:
        yield
    except ProvenanceRequired as exc:
        raise ImportProvenanceRefused(f"import refused: {exc}") from exc

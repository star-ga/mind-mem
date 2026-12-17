"""The client-count claim is caught in the house spelling (SI), not only in the older AI spelling."""

from __future__ import annotations

import pytest

from scripts import check_docs_alignment as cda
from tests.test_docs_alignment import make_authorities


def _claims(line: str) -> list[tuple[str, str, str]]:
    return [(f.kind, f.claimed, f.actual) for f in cda.scan_line("docs/example.md", 1, line, make_authorities())]


@pytest.mark.parametrize(
    "line",
    [
        "MIND-Mem works with **16 Super Intelligence (SI) coding clients** out of the box.",
        "MIND-Mem works with **16 SI coding clients** out of the box.",
        "MIND-Mem works with **16 AI coding clients** out of the box.",
        "MIND-Mem works with 16 clients out of the box.",
    ],
)
def test_a_stale_client_count_is_caught_in_every_spelling(line: str) -> None:
    assert _claims(line) == [("clients", "16", "19")]


def test_a_true_client_count_is_clean() -> None:
    assert _claims("MIND-Mem works with **19 SI coding clients** out of the box.") == []

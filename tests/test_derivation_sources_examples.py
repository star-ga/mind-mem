# Copyright 2026 STARGA, Inc.
"""The excerpt and admitted-line readers of a producer, checked on many generated corpus files.

Each case is a small Markdown file of block headers, fields and free prose. The expected
result is worked out here from the file's own lines, without the block parser, so a reader
that names one block too few or blanks one line too many fails on a named case.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from mind_mem.derivation_sources import admitted_text_lines, excerpt_sources
from mind_mem.init_workspace import init

WORDS = ("alpha", "beta", "gamma", "delta", "shared", "term", "x", "")
STATUSES = ("active", "tombstoned")


def _case(rng: random.Random, *, prose_first: bool) -> tuple[str, list[tuple[str, int, str]]]:
    """A file text and its blocks as ``(id, header line, status)``. Ids may repeat; a file may end with a newline."""
    lines: list[str] = []
    blocks: list[tuple[str, int, str]] = []
    if prose_first:
        lines += [" ".join(rng.choices(WORDS, k=rng.randint(0, 3))) for _ in range(rng.randint(1, 2))]
    for _ in range(rng.randint(0, 4)):
        bid = f"D-20260101-{rng.randint(1, 5):03d}"
        status = rng.choice(STATUSES)
        lines.append(f"[{bid}]")
        blocks.append((bid, len(lines), status))
        lines.append(f"Status: {status}")
        lines += [f"Statement: {' '.join(rng.choices(WORDS[:-1], k=rng.randint(1, 3)))}" for _ in range(rng.randint(0, 2))]
        if rng.random() < 0.5:
            lines.append("")
    text = "\n".join(lines) + ("\n" if rng.random() < 0.3 else "")
    return text, blocks


def _extents(text: str, blocks: list[tuple[str, int, str]]) -> list[tuple[int, int]]:
    last_line = text.count("\n") + 1
    starts = [line for _, line, _ in blocks]
    return [(start, starts[i + 1] - 1 if i + 1 < len(starts) else last_line) for i, start in enumerate(starts)]


def _expected_sources(text: str, blocks: list[tuple[str, int, str]], excerpt: str) -> tuple[str, ...]:
    if not excerpt or not blocks:
        return ()
    line_of = []
    line = 1
    for char in text:
        line_of.append(line)
        line += char == "\n"
    names: dict[str, None] = {}
    for at in range(len(text) - len(excerpt) + 1):
        if text[at : at + len(excerpt)] != excerpt:
            continue
        first, last = line_of[at], line_of[at + len(excerpt) - 1]
        for (bid, _, _), (lo, hi) in zip(blocks, _extents(text, blocks)):
            if lo <= last and first <= hi:
                names.setdefault(bid, None)
    return tuple(names)


def _excerpts(rng: random.Random, text: str) -> list[str]:
    picks = ["shared", "Statement: alpha", "not in any file", "\n", "]\nStatus"]
    for _ in range(4):
        if text:
            lo = rng.randrange(len(text))
            picks.append(text[lo : lo + rng.randint(1, 30)])
    return picks


@pytest.mark.parametrize("seed", range(60))
def test_an_excerpt_names_exactly_the_blocks_its_occurrences_overlap(seed: int) -> None:
    rng = random.Random(seed)
    text, blocks = _case(rng, prose_first=seed % 2 == 0)
    for excerpt in _excerpts(rng, text):
        assert excerpt_sources(text, excerpt) == _expected_sources(text, blocks, excerpt), (seed, excerpt)


def test_an_excerpt_that_ends_on_a_newline_counts_the_line_of_that_newline() -> None:
    text = "[D-20260101-001]\nStatement: alpha\n[D-20260101-002]\nStatement: beta"
    assert excerpt_sources(text, "alpha\n") == ("D-20260101-001",)
    assert excerpt_sources(text, "alpha\n[") == ("D-20260101-001", "D-20260101-002")
    assert excerpt_sources(text, "beta") == ("D-20260101-002",)
    assert excerpt_sources(text, "D-20260101-00") == ("D-20260101-001", "D-20260101-002")


def test_overlapping_occurrences_of_an_excerpt_each_count() -> None:
    text = "[D-20260101-001]\nStatement: aa\n[D-20260101-002]\nStatement: a\na"
    assert excerpt_sources(text, "a\na") == ("D-20260101-002",)
    assert excerpt_sources(text, "aa") == ("D-20260101-001",)
    assert excerpt_sources(text + "a", "aa") == ("D-20260101-001", "D-20260101-002")


@pytest.fixture(scope="module")
def ws(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("sources_ws")
    init(str(root))
    return str(root)


def _expected_lines(text: str, blocks: list[tuple[str, int, str]]) -> list[str]:
    lines = text.split("\n")
    if not blocks:
        return lines
    masked = list(lines)
    for (_, _, status), (lo, hi) in zip(blocks, _extents(text, blocks)):
        if status != "active":
            for line in range(lo, min(hi, len(lines)) + 1):
                masked[line - 1] = ""
    return masked


@pytest.mark.parametrize("seed", range(40))
def test_the_admitted_lines_blank_each_withheld_block_from_its_header_to_the_next(ws: str, seed: int) -> None:
    rng = random.Random(1000 + seed)
    text, blocks = _case(rng, prose_first=seed % 3 == 0)
    rel = rng.choice(("memory/2026-01-01.md", "decisions/DECISIONS.md", ""))
    got = admitted_text_lines(ws, rel, text)
    assert got == _expected_lines(text, blocks), (seed, text)
    assert len(got) == len(text.split("\n")), "a blanked line keeps its place"


def test_a_text_with_no_block_comes_back_line_for_line(ws: str) -> None:
    for text in ("", "free prose only", "a\nb\n", "[not a header\nStatus: tombstoned"):
        assert admitted_text_lines(ws, "memory/x.md", text) == text.split("\n")


def test_the_last_withheld_block_is_blanked_to_the_end_of_the_file(ws: str, tmp_path: Path) -> None:
    text = "lead prose\n[D-20260101-001]\nStatus: active\nStatement: kept\n[D-20260101-002]\nStatus: tombstoned\nStatement: gone\ntail"
    assert admitted_text_lines(ws, "memory/x.md", text) == [
        "lead prose",
        "[D-20260101-001]",
        "Status: active",
        "Statement: kept",
        "",
        "",
        "",
        "",
    ]
    first_withheld = text.replace("Status: active", "Status: tombstoned", 1).replace(
        "Status: tombstoned\nStatement: gone", "Status: active\nStatement: gone"
    )
    assert admitted_text_lines(ws, "memory/x.md", first_withheld) == [
        "lead prose",
        "",
        "",
        "",
        "[D-20260101-002]",
        "Status: active",
        "Statement: gone",
        "tail",
    ]


def test_an_empty_workspace_name_is_the_current_directory(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "[D-20260101-001]\nStatus: active\nStatement: kept\n[D-20260101-002]\nStatus: tombstoned\nStatement: gone"
    text += "\n[D-20260101-003]\nStatus: active"
    monkeypatch.chdir(ws)
    assert admitted_text_lines("", "memory/x.md", text) == admitted_text_lines(ws, "memory/x.md", text)
    expected = ["[D-20260101-001]", "Status: active", "Statement: kept", "", "", "", "[D-20260101-003]", "Status: active"]
    assert admitted_text_lines("", "memory/x.md", text) == expected


def test_each_block_is_admitted_against_the_file_it_was_read_from(tmp_path: Path) -> None:
    import json

    root = tmp_path / "policy_ws"
    init(str(root))
    config_path = root / "mind-mem.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gate = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 30}}}
    config.setdefault("recall", {})["validity_gate"] = gate
    config_path.write_text(json.dumps(config), encoding="utf-8")
    text = "lead\n[D-20260101-001]\nStatus: active\nStatement: one\n[D-20260101-002]\nStatus: active\nStatement: two"
    text += "\n[D-20260101-003]\nStatus: active"
    (root / "memory" / "day.md").write_text(text, encoding="utf-8")
    assert admitted_text_lines(str(root), "memory/day.md", text) == text.split("\n"), "every block is bound to its own file"
    assert admitted_text_lines(str(root), "memory/absent.md", text) == ["lead"] + [""] * 8, (
        "a block claimed from an unreadable file is withheld"
    )


def test_the_field_names_each_source_as_text_whatever_its_type() -> None:
    from mind_mem.derivation_sources import derived_from_field

    assert derived_from_field([7, " A-1 ", None, 7]) == {"DerivedFrom": "7, A-1, None"}
    assert derived_from_field(item for item in ("B-2", "A-1", "B-2")) == {"DerivedFrom": "B-2, A-1"}
    assert derived_from_field(iter(())) == {}


def test_a_file_that_opens_with_a_blank_line_keeps_its_line_numbers() -> None:
    text = "\n[D-20260101-001]\n[D-20260101-002]\nStatement: x"
    assert excerpt_sources(text, "[D-20260101-002]") == ("D-20260101-002",)
    assert excerpt_sources(text, "\n[D-20260101-001]") == ("D-20260101-001",)
    assert excerpt_sources(text, "x") == ("D-20260101-002",)


class _FalsySources:
    """An iterable whose truth value is false: the field reads its items, never its truth."""

    def __bool__(self) -> bool:
        return False

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(("A-1", "B-2"))


def test_the_field_reads_the_items_of_any_iterable() -> None:
    from mind_mem.derivation_sources import derived_from_field

    assert derived_from_field(_FalsySources()) == {"DerivedFrom": "A-1, B-2"}

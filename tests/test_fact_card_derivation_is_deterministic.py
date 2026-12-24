"""Fact cards: the indexer's derivation is a pure function of its inputs.

The index stores fact cards that ``extract_facts`` derives from a parent
block. A later check compares a stored card with the card the same call
derives now, which is sound only if the call gives the same output in every
process: across hash seeds, with no clock and no model read. These tests
measure that precondition on a varied input set before any code relies on it.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem import extractor, observability

SRC = Path(extractor.__file__).resolve().parents[1]

INPUTS: list[tuple[str, str, str, str]] = [
    ("Caroline moved to Lisbon in March 2023 and works as a nurse.", "", "2023-05-08", "DIA-D1-3"),
    ("[Melanie] I adopted a dog named Biscuit last week. My sister Ana loves him.", "", "2023-06-01", "DIA-D2-1"),
    ("We decided to use PostgreSQL for the billing service because of row locks.", "Ops", "2026-12-01", "D-20261201-001"),
    ("I like hiking, jazz and Thai food. I don't like crowds.", "Sam", "", "DIA-D3-7"),
    ("Jon's birthday is on 14 February. He turned 30 in 2024 and lives in Oslo.", "", "2024-02-14", "DIA-D4-2"),
    ("Zoë said: the café on Rua Augusta closes at 22:00 on Sundays.", "Zoë", "2025-01-05", "DIA-D5-9"),
    ("", "", "", "EMPTY"),
    ("I love sailing and chess. I hate waking up early. My favorite city is Kyoto.", "Lee", "2024-09-09", "DIA-D6-4"),
    (" ".join(f"I like topic{i}. I adopted a cat named Cat{i} last week." for i in range(160)), "Lee", "", "LONG"),
]

_CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from mind_mem.extractor import extract_facts
inputs = json.loads(sys.stdin.read())
print(json.dumps([extract_facts(t, speaker=s, date=d, source_id=i) for t, s, d, i in inputs], sort_keys=True))
"""


_PLANTED = _CHILD.replace(
    "print(json.dumps([extract_facts(t, speaker=s, date=d, source_id=i) for t, s, d, i in inputs], sort_keys=True))",
    "print(json.dumps([list({c['content'] for c in extract_facts(t, speaker=s, date=d, source_id=i)}) for t, s, d, i in inputs]))",
)


def _derive(seed: str, child: str = _CHILD) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    run = subprocess.run(
        [sys.executable, "-I", "-c", child, str(SRC)],
        input=json.dumps(INPUTS),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=True,
    )
    return run.stdout


def test_two_hash_seeds_derive_the_same_cards() -> None:
    first, second = _derive("1"), _derive("4242")
    assert first == second
    cards = json.loads(first)
    assert sum(len(c) for c in cards) >= 10  # the input set derives real cards, not an empty list
    assert len(cards[-1]) > 0  # the long input runs the windowed scan


def test_control_a_derivation_in_set_order_differs_across_seeds() -> None:
    assert _PLANTED != _CHILD
    assert _derive("1", _PLANTED) != _derive("4242", _PLANTED)


def test_the_set_order_of_a_single_process_does_not_show(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        _derive("0")
        == json.dumps([extractor.extract_facts(t, speaker=s, date=d, source_id=i) for t, s, d, i in INPUTS], sort_keys=True) + "\n"
    )


def test_the_extractor_imports_no_clock_randomness_or_model() -> None:
    tree = ast.parse(Path(extractor.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").lstrip(".").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported <= {"__future__", "re", "_recall_constants", "observability"}, imported
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"hash", "id", "time", "datetime", "random", "uuid", "os"}


def test_a_derivation_reads_no_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    def _no_clock(*_a: object, **_k: object) -> float:
        raise AssertionError("the derivation read a clock")

    class _NoClock:
        @classmethod
        def now(cls, *_a: object, **_k: object) -> None:
            raise AssertionError("the derivation read a clock")

    for name in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns"):
        monkeypatch.setattr(time, name, _no_clock)
    monkeypatch.setattr(observability, "datetime", _NoClock)
    for text, speaker, date, source in INPUTS:
        extractor.extract_facts(text, speaker=speaker, date=date, source_id=source)

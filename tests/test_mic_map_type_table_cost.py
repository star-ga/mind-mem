"""The mic@2 type table is read in linear time and has the limit of the binary form.

The control is a graph text with the same number of lines that declares values
in place of types, so a slow machine slows both sides alike.
"""

from __future__ import annotations

import time

import pytest

from mind_mem.mic_map import MAX_VALUE_COUNT, Arg, Graph, Mic2ParseError, Type, emit_mic2, emit_micb, parse_mic2

_COUNT = 16_000


def _types(count: int, *, distinct: bool) -> str:
    lines = "".join(f"T{i} f32 {f'd{i}' if distinct else 'd'}\n" for i in range(count))
    return f"mic@2\n{lines}a x T0\nO 0"


def _values(count: int) -> str:
    lines = "".join(f"a v{i} T0\n" for i in range(count))
    return f"mic@2\nT0 f32 d\n{lines}O 0"


def _parse_seconds(text: str, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        parse_mic2(text)
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("distinct", [True, False], ids=["distinct", "equal"])
def test_many_types_parse_as_fast_as_many_values(distinct: bool) -> None:
    control = _parse_seconds(_values(_COUNT), repeats=3)
    assert _parse_seconds(_types(_COUNT, distinct=distinct), repeats=3) < 10 * control


def test_the_text_parser_refuses_a_type_table_past_the_limit() -> None:
    assert len(parse_mic2(_types(MAX_VALUE_COUNT, distinct=False)).types) == MAX_VALUE_COUNT
    with pytest.raises(Mic2ParseError, match=f"type count {MAX_VALUE_COUNT + 1} exceeds {MAX_VALUE_COUNT}"):
        parse_mic2(_types(MAX_VALUE_COUNT + 1, distinct=False))


@pytest.mark.parametrize("emit", [emit_mic2, emit_micb], ids=["text", "binary"])
def test_no_writer_emits_a_type_table_the_readers_refuse(emit) -> None:
    graph = Graph(types=[Type("f32")] * (MAX_VALUE_COUNT + 1), values=[Arg("x", 0)], output=0)
    with pytest.raises(ValueError, match="type count"):
        emit(graph)

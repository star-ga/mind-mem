# Copyright 2026 STARGA, Inc.
"""The header check of ``mm audit-model`` reads every name of a ``.safetensors`` header and every place in its data."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mind_mem.model_audit import check_safetensors_header

F32 = '{"dtype":"F32","shape":[2],"data_offsets":[%d,%d]}'
GOOD = '{"__metadata__":{"format":"pt"},"a":' + F32 % (0, 8) + ',"b":' + F32 % (8, 16) + "}"


def _check(folder: Path, head: str, data: int = 16) -> tuple[bool, str]:
    raw = head.encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * data)
    result = check_safetensors_header(folder)
    return result.passed, " ".join(result.evidence)


@pytest.mark.parametrize(
    ("head", "data"),
    [
        (GOOD, 16),
        (GOOD + "   ", 16),
        ("{}", 0),
        ('{"b":' + F32 % (8, 16) + ',"a":' + F32 % (0, 8) + "}", 16),
        ('{"a":' + F32 % (0, 8) + ',"none":{"dtype":"F32","shape":[0],"data_offsets":[8,8]},"b":' + F32 % (8, 16) + "}", 16),
    ],
)
def test_a_well_formed_header_passes(tmp_path: Path, head: str, data: int) -> None:
    assert _check(tmp_path, head, data) == (True, "")


def test_a_repeated_metadata_does_not_hide_the_first_one(tmp_path: Path) -> None:
    twice = GOOD.replace('{"__metadata__"', '{"__metadata__":{"code":"x"},"__metadata__"', 1)
    assert "code" not in json.loads(twice)["__metadata__"], "positive control: a plain reader sees only the last one"
    passed, said = _check(tmp_path, twice)
    assert not passed and "'__metadata__' stands two times" in said


@pytest.mark.parametrize(
    ("old", "new", "name"),
    [
        ('"b":', '"a":', "a"),
        ('{"format":"pt"}', '{"format":"pt","format":"np"}', "format"),
        ('{"dtype":"F32","shape"', '{"dtype":"I8","dtype":"F32","shape"', "dtype"),
    ],
)
def test_a_name_that_stands_two_times_is_refused_at_every_level(tmp_path: Path, old: str, new: str, name: str) -> None:
    passed, said = _check(tmp_path, GOOD.replace(old, new, 1))
    assert not passed and f"repeated name in the header: the name '{name}'" in said


@pytest.mark.parametrize(
    ("head", "data", "reason"),
    [
        (GOOD, 24, "cover 16 bytes, the file holds 24"),
        (GOOD, 8, "cover 16 bytes, the file holds 8"),
        (GOOD.replace("[8,16]", "[4,12]"), 12, "'b' starts at byte 4 of the data, not at 8"),
        (GOOD.replace("[8,16]", "[12,20]"), 20, "'b' starts at byte 12 of the data, not at 8"),
        (GOOD.replace("[8,16]", "[16,8]"), 16, "'b' has no valid data_offsets"),
        (GOOD.replace("[8,16]", "[8.0,16]"), 16, "'b' has no valid data_offsets"),
        (GOOD.replace("[0,8]", "[-8,8]"), 16, "'a' has no valid data_offsets"),
        ('{"a":7}', 0, "'a' has no valid data_offsets"),
        ('{"__metadata__":["code"]}', 0, "__metadata__ is no JSON object"),
        ("[]", 0, "the header is no JSON object"),
    ],
)
def test_a_wrong_place_or_form_is_refused(tmp_path: Path, head: str, data: int, reason: str) -> None:
    passed, said = _check(tmp_path, head, data)
    assert not passed and reason in said


def test_a_header_that_the_file_does_not_hold_whole_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", 500) + GOOD.encode())
    result = check_safetensors_header(tmp_path)
    assert not result.passed and "truncated header" in result.evidence[0]

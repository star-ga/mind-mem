"""A number setting with a wrong value is named by its key, and the value stays on the server."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mind_mem.dedup import DedupConfig
from mind_mem.path_redact import config_number

SECRET = "postgresql://someone:pass-word@host/db"


@pytest.mark.parametrize("value", [SECRET, None, [1], float("inf")], ids=["a DSN", "null", "a list", "infinity"])
def test_a_wrong_value_names_the_key_only(value: object) -> None:
    with pytest.raises(ValueError, match="the setting 'type_cap' must be a number") as caught:
        config_number({"type_cap": value}, "type_cap", 3, int)
    assert "pass-word" not in str(caught.value) and caught.value.__cause__ is None


def test_numbers_and_defaults_read_as_before() -> None:
    assert config_number({}, "x", 0.5) == 0.5 and config_number({"x": "7"}, "x", 1, int) == 7
    assert DedupConfig({"type_cap": "4"}).type_cap == 4


def test_no_setting_is_read_by_a_bare_float_or_int() -> None:
    bare = re.compile(r"\b(?:float|int)\((?:\w*cfg|config|section)\.get\(")
    assert bare.search('float(cfg.get("a", 1))')
    root = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
    found = [
        f"{path.relative_to(root)}:{number}"
        for path in sorted(root.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if bare.search(line)
    ]
    assert found == []

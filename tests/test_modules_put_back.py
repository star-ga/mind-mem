"""A test that replaces a module of the package puts it back: a later import would make a second copy of it."""

from __future__ import annotations

import re
from pathlib import Path

_BARE = re.compile(r"""sys\.modules\[["']mind_mem[^\]]*\]\s*=|sys\.modules\.pop\(["']mind_mem\._""")


def test_no_test_replaces_a_package_module_by_hand() -> None:
    assert _BARE.search('sys.modules["mind_mem._recall_core"] = fake') and _BARE.search("sys.modules.pop('mind_mem._x', None)")
    here = Path(__file__)
    found = [
        f"{path.name}:{number}"
        for path in sorted(here.parent.rglob("*.py"))
        if path != here
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _BARE.search(line)
    ]
    assert found == [], "use monkeypatch.setitem(sys.modules, ...), which puts the module back"

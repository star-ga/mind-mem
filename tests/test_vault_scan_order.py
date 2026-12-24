# Copyright 2026 STARGA, Inc.
"""A vault scan lists its notes by name, whatever order the disk gives."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.agent_bridge import VaultBridge


@pytest.mark.parametrize("backwards", [False, True])
def test_the_order_of_a_vault_scan_is_the_one_of_the_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backwards: bool) -> None:
    names = ["b/2.md", "b/1.md", "a/9.md", "z.md", "c.md", "a/deep/0.md"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(f"---\nid: {name}\n---\ntext\n", encoding="utf-8")
    real = os.scandir

    class Listing(list):  # the entries of a folder in a fixed order, as another disk may give them
        def __enter__(self) -> Listing:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def __next__(self):  # os.walk reads it with next()
            if not self:
                raise StopIteration
            return self.pop(0)

        def __iter__(self):
            return self

        def close(self) -> None:
            return None

    monkeypatch.setattr(os, "scandir", lambda path=".": Listing(sorted(real(path), key=lambda entry: entry.name, reverse=backwards)))
    found = [block.relative_path for block in VaultBridge(str(tmp_path)).scan()]
    assert found == ["c.md", "z.md", "a/9.md", "a/deep/0.md", "b/1.md", "b/2.md"]

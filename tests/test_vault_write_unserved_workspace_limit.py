"""The limit of the vault door: a store folder of another workspace that a link takes into the vault.

The door sees the workspaces above the target and the workspace that it
serves, and no other. A second workspace (``ws2``, configured, not served)
whose ``decisions`` folder is a link to ``data/dec2`` puts that folder inside
a vault rooted at ``data``. The vault path is a plain folder and file with no
link in it and no ``mind-mem.json`` above it, so the door has no input that
tells it from a vault that only mirrors the layout, and it writes. When ws2 is
the served workspace, its linked folder is seen and the write is refused.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, _tree, _ws


def _layout(tmp_path: Path, with_ws2: bool = True) -> tuple[Path, Path, Path]:
    served = _ws(tmp_path / "one")
    data = tmp_path / "data"
    data.mkdir()
    ws2 = tmp_path / "two" / "ws"
    if with_ws2:
        ws2 = _ws(tmp_path / "two")
        shutil.move(str(ws2 / "decisions"), str(data / "dec2"))
        os.symlink(data / "dec2", ws2 / "decisions")
    else:
        (data / "dec2").mkdir()
        shutil.copy(served / "decisions" / "DECISIONS.md", data / "dec2" / "DECISIONS.md")
    return served, data, ws2


def _changed(before: tuple[list[str], dict[str, str]], after: tuple[list[str], dict[str, str]]) -> list[str]:
    return sorted({*before[1], *after[1]} - {k for k in before[1] if before[1].get(k) == after[1].get(k)})


@pytest.mark.parametrize(("rel", "overwrite"), [("dec2/DECISIONS.md", True), ("dec2/NEW.md", False)])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_limit_a_linked_store_folder_of_a_workspace_that_is_not_served_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str, overwrite: bool
) -> None:
    served, data, ws2 = _layout(tmp_path)
    link = os.readlink(ws2 / "decisions")
    before_served, before_data = _tree(served), _tree(data)
    target = data / rel
    rc, out = DOORS[door](monkeypatch, served, data, rel, overwrite)
    assert rc == 0, out
    assert _changed(before_data, _tree(data)) == [rel]
    assert _tree(served) == before_served and os.readlink(ws2 / "decisions") == link
    # Why the door writes: the target's real path is its vault path, and no folder above it holds a configuration.
    assert os.path.realpath(target) == str(target)
    assert not any((parent / "mind-mem.json").is_file() for parent in target.parents)


@pytest.mark.parametrize(("rel", "overwrite"), [("dec2/DECISIONS.md", True), ("dec2/NEW.md", False)])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_same_vault_with_no_second_workspace_gets_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str, overwrite: bool
) -> None:
    from test_vault_write_store_target import STAMP

    from mind_mem import agent_bridge

    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    served, data, _ws2 = _layout(tmp_path, with_ws2=True)
    assert DOORS[door](monkeypatch, served, data, rel, overwrite)[0] == 0
    linked = (data / rel).read_bytes()
    plain_served, plain_data, _ = _layout(tmp_path / "plain", with_ws2=False)
    assert DOORS[door](monkeypatch, plain_served, plain_data, rel, overwrite)[0] == 0
    assert (plain_data / rel).read_bytes() == linked


@pytest.mark.parametrize(("rel", "overwrite"), [("dec2/DECISIONS.md", True), ("dec2/NEW.md", False)])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_served_twin_the_linked_store_folder_of_the_served_workspace_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str, overwrite: bool
) -> None:
    _served, data, ws2 = _layout(tmp_path)
    before = _tree(data)
    rc, out = DOORS[door](monkeypatch, ws2, data, rel, overwrite)
    assert rc != 0 and "(reached through a link)" in out, out
    assert _tree(data) == before

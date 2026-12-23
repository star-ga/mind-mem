# Copyright 2026 STARGA, Inc.
"""No compiled code in the repository or in a package: the rule by name and by first bytes, and its two gates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))  # shortcut: the gate modules import each other by bare name
import public_text_gates as gates  # noqa: E402
from native_code import is_native  # noqa: E402

PE = b"MZ" + b"\0" * 0x3A + (0x40).to_bytes(4, "little") + b"PE\0\0"


@pytest.mark.parametrize(
    "name", ["libx.so", "lib/libx.so.1.2", "X.DLL", "a.dylib", "a.pyd", "a.a", "a.o", "a.lib", "a.obj", "a.exe", "a.wasm"]
)
def test_a_library_object_or_program_is_named_by_its_suffix(name: str) -> None:
    assert is_native(name, b"")


@pytest.mark.parametrize(
    "head",
    [b"\x7fELF\x02", b"!<arch>\n", b"\0asm\1", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", PE],
    ids=["elf", "ar", "wasm", "macho", "fat", "pe"],
)
def test_a_plain_name_does_not_hide_the_first_bytes(head: bytes) -> None:
    assert is_native("docs/notes.txt", head)


@pytest.mark.parametrize(
    ("name", "head"),
    [
        ("src/a.py", b"import os\n"),
        ("docs/so.md", b"MZ is a text\n"),
        ("a.sol", b""),
        ("data.json", b"{}"),
        ("logo.png", b"\x89PNG\r\n"),
        ("empty", b""),
    ],
)
def test_source_text_and_pictures_are_not_compiled_code(name: str, head: bytes) -> None:
    assert not is_native(name, head)


def _repo(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for args in (["init", "-q"], ["add", "-A", "-f"]):
        subprocess.run(["git", *args], cwd=root, check=True, timeout=60)  # noqa: S603, S607
    return root


def test_the_gate_reports_a_tracked_binary_under_any_name(tmp_path: Path) -> None:
    root = _repo(tmp_path / "r", {"docs/a.md": b"Plain text.\n", "assets/table.dat": b"\x7fELF\x02\x01", "lib/x.dll": b""})
    rows, _ = gates.run(root, pins=False)
    assert sorted((r[0], r[2]) for r in rows) == [("assets/table.dat", gates.NATIVE), ("lib/x.dll", gates.NATIVE)]


def test_no_pin_can_allow_compiled_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gates, "ALLOW_TRACKED", {("lib/x.dll", gates.NATIVE): (1, "a reason that is long enough")})
    with pytest.raises(AssertionError, match="compiled code has no pin"):
        gates.apply_allow([("lib/x.dll", 0, gates.NATIVE, "x", "x")])

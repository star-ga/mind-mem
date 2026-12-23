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
from native_code import HEAD, is_native  # noqa: E402

LIBRARIES = ["libx.so", "lib/libx.so.1.2", "X.DLL", "a.dylib", "a.pyd", "a.a", "a.o", "a.lib", "a.obj", "a.exe", "a.wasm", "a.node"]
OTHERS = ["a.pyc", "A.class", "a.bc", "a.zip", "a.tar.gz", "libx.so.gz", "a.whl"]


def _pe(at: int) -> bytes:
    return (b"MZ" + b"\0" * 0x3A + at.to_bytes(4, "little")).ljust(at, b"\0") + b"PE\0\0"


HEADS = {
    "elf": b"\x7fELF\x02",
    "ar": b"!<arch>\n",
    "thin": b"!<thin>\n",
    "wasm": b"\0asm\1",
    "macho": b"\xcf\xfa\xed\xfe",
    "fat": b"\xca\xfe\xba\xbe",
    "fat64": b"\xca\xfe\xba\xbf",
    "bitcode": b"BC\xc0\xde",
    "coff": b"\x64\x86\x03\0",
    "spirv": b"\x03\x02\x23\x07",
    "cuda": b"\x50\xed\x55\xba",
    "metal": b"MTLB",
    "pe": _pe(0x80),
    "pe-edge": _pe(4093),
    "pe-far": _pe(8192),
    "pyc": b"\xcb\r\r\n" + b"\0" * 12,
    "zip": b"PK\x03\x04",
    "gzip": b"\x1f\x8b\x08",
    "bzip2": b"BZh91AY&SY",
    "xz": b"\xfd7zXZ\0",
    "zstd": b"\x28\xb5\x2f\xfd",
    "tar": b"a.txt".ljust(257, b"\0") + b"ustar\0",
}
SOURCES = {
    "src/a.py": b"import os\n",
    "a.sol": b"",
    "data.json": b"{}",
    "logo.png": b"\x89PNG\r\n",
    "empty": b"",
    "cr.txt": b"a\r\r\nb",
    "bz.md": b"BZh is a name",
    "pk.md": b"PK is a name",
    "mz.txt": b"MZ" + b"x" * 200,
}


@pytest.mark.parametrize("name", LIBRARIES + OTHERS)
def test_compiled_code_and_archives_are_named_by_their_suffix(name: str) -> None:
    assert is_native(name, b"")


@pytest.mark.parametrize("head", HEADS.values(), ids=HEADS.keys())
def test_a_plain_name_does_not_hide_the_first_bytes(head: bytes) -> None:
    assert is_native("docs/notes.txt", head[:HEAD])


@pytest.mark.parametrize("name", SOURCES)
def test_source_text_and_pictures_are_not_compiled_code(name: str) -> None:
    assert not is_native(name, SOURCES[name])


def _repo(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for args in (["init", "-q"], ["add", "-A", "-f"]):
        subprocess.run(["git", *args], cwd=root, check=True, timeout=60)  # noqa: S603, S607
    return root


def test_the_gate_reports_a_tracked_binary_under_any_name_and_folder(tmp_path: Path) -> None:
    bad = {"assets/table.dat": b"\x7fELF\x02\x01", "lib/x.dll": b"", "tests/fixtures/a.txt": b"PK\x03\x04"}
    rows, _ = gates.run(_repo(tmp_path / "r", {"docs/a.md": b"Plain text.\n", **bad}), pins=False)
    assert sorted((r[0], r[2]) for r in rows) == [(name, gates.NATIVE) for name in sorted(bad)]


def test_a_file_that_can_not_be_read_is_reported(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()  # a submodule entry is a folder in the work tree
    assert [(r[0], r[2]) for r in gates.native_findings(tmp_path, ["sub", "gone.txt"])] == [("sub", gates.NATIVE)]


@pytest.mark.skipif(sys.platform == "win32", reason="a link needs a right that a Windows user does not have")
def test_a_link_is_judged_by_its_name(tmp_path: Path) -> None:
    for name in ("x.so", "x.md"):
        (tmp_path / name).symlink_to("missing")
    assert [r[0] for r in gates.native_findings(tmp_path, ["x.so", "x.md"])] == ["x.so"]


def test_no_pin_can_allow_compiled_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gates, "ALLOW_TRACKED", {("lib/x.dll", gates.NATIVE): (1, "a reason that is long enough")})
    with pytest.raises(ValueError, match="compiled code has no pin"):
        gates.apply_allow([("lib/x.dll", 0, gates.NATIVE, "x", "x")])

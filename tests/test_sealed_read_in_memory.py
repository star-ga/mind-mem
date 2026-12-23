"""A sealed read parses the decrypted bytes in memory and writes no plaintext
file to the temp directory, also when the process dies inside the parse."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, SEALED_SECRET, make_workspace, seal

from mind_mem import block_parser
from mind_mem.block_parser import parse_file
from mind_mem.block_store_encrypted import EncryptedBlockStore


@pytest.fixture
def sealed_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    return make_workspace(tmp_path)


def _listing_hook(monkeypatch: pytest.MonkeyPatch, tmp_dir: Path, seen: list[list[str]]) -> None:
    real = block_parser._parse_content

    def hook(content: str, filepath: str, **kw: object) -> list[dict]:
        seen.append(sorted(os.listdir(tmp_dir)))
        return real(content, filepath, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(block_parser, "_parse_content", hook)


@pytest.mark.parametrize("body", ["lf", "crlf-and-a-bad-byte"])
def test_a_sealed_read_leaves_the_temp_directory_empty(sealed_ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    corpus = sealed_ws / "tasks" / "TASKS.md"
    if body != "lf":
        corpus.write_bytes(corpus.read_bytes().replace(b"\n", b"\r\n") + b"Note: caf\xff\r\n")
    expected = parse_file(str(corpus))
    seal(sealed_ws)
    tmp_dir = tmp_path / "tmpdir"
    tmp_dir.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_dir))
    seen: list[list[str]] = []
    _listing_hook(monkeypatch, tmp_dir, seen)

    blocks = EncryptedBlockStore(str(sealed_ws), passphrase=PASSPHRASE)._parse_maybe_encrypted(str(corpus))

    assert seen and all(listing == [] for listing in seen), seen
    assert os.listdir(tmp_dir) == []
    assert blocks == expected


def test_a_plain_file_gives_the_parse_file_blocks_from_its_one_read(sealed_ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mind_mem.block_store_encrypted as bse
    from mind_mem.block_parser import parse_file

    plain = str(sealed_ws / "decisions" / "DECISIONS.md")
    expected = parse_file(plain)
    from mind_mem import block_parser

    for module in (bse, block_parser):  # wherever a parse of the path itself would come from
        monkeypatch.setattr(module, "parse_file", lambda *a, **k: pytest.fail("a second open of the file to parse it"), raising=False)
    assert EncryptedBlockStore(str(sealed_ws), passphrase=PASSPHRASE)._parse_maybe_encrypted(plain) == expected


_CRASH = textwrap.dedent(
    """
    import os, sys, tempfile
    tempfile.tempdir = sys.argv[2]
    from mind_mem import block_parser
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    def die(*a, **k):
        os._exit(7)
    block_parser._parse_content = die
    EncryptedBlockStore(sys.argv[1], passphrase=os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"])._parse_maybe_encrypted(
        os.path.join(sys.argv[1], "tasks", "TASKS.md"))
    """
)


def test_a_crash_inside_the_parse_leaves_no_file(sealed_ws: Path, tmp_path: Path) -> None:
    seal(sealed_ws)
    tmp_dir = tmp_path / "tmpdir"
    tmp_dir.mkdir()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, "-c", _CRASH, str(sealed_ws), str(tmp_dir)], env=env, capture_output=True, timeout=120)
    assert proc.returncode == 7, proc.stderr.decode()
    leftovers = list(tmp_dir.iterdir())
    assert leftovers == [], [(p.name, SEALED_SECRET.encode() in p.read_bytes()) for p in leftovers]


def test_the_module_holds_no_tempfile_call() -> None:
    import mind_mem.block_store_encrypted as bse

    assert "tempfile" not in Path(bse.__file__).read_text(encoding="utf-8")

"""Stage trace: a trace file is read in bounded chunks, and its stat size is checked before any read.

The reader asks for at most 1 MiB at a time and stops one byte past the cap,
so it reserves no memory for the cap: a valid pair compares in a small
address space, and a stream that never ends is refused after the cap. A file
whose stat size is past the cap is refused before it is opened. A trace that
a writer sends through a pipe in parts is read whole, a file longer than one
chunk is read whole even where a character spans two chunks, and a read that
runs out of memory is unverified (exit 2), never a difference.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from _stage_trace_fixture import diff, make, trace

from mind_mem import stage_trace_schema

pytestmark = pytest.mark.timeout(240)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("fx")
    ws, queries = make(root / "fx")
    doc = trace(ws, queries, root / "a.json")
    b = root / "b.json"
    b.write_text(json.dumps(doc), encoding="utf-8")
    return root / "a.json", b


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the address-space limit is a Linux feature")
@pytest.mark.parametrize("mib", [100, 300])
def test_a_valid_pair_compares_in_a_small_address_space(pair: tuple[Path, Path], mib: int) -> None:
    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (mib * 1024 * 1024, mib * 1024 * 1024))

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run(
        [sys.executable, "-m", "mind_mem.mm_cli", "trace-diff", str(pair[0]), str(pair[1])],
        preexec_fn=limit,  # noqa: PLW1509 - the child sets its own limit before it runs
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=200,
    )
    assert done.returncode == 0, done.stdout + done.stderr


class _Endless:
    """A file that never ends; it records the size of each read and refuses a read with no size."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __enter__(self) -> _Endless:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            raise AssertionError("a read with no size")
        self.sizes.append(size)
        return b" " * size


def test_a_stream_that_never_ends_is_read_in_bounded_chunks_and_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endless = _Endless()
    empty = tmp_path / "stream.json"
    empty.write_bytes(b"")
    monkeypatch.setattr(stage_trace_schema, "MAX_FILE_BYTES", 5 * 1024 * 1024)
    monkeypatch.setattr(stage_trace_schema, "open", lambda *_a, **_k: endless, raising=False)
    with pytest.raises(stage_trace_schema.FileProblem, match="more were read"):
        stage_trace_schema.read_document(str(empty))
    assert sum(endless.sizes) == 5 * 1024 * 1024 + 1
    assert endless.sizes == [1024 * 1024] * 5 + [1]  # whole chunks of 1 MiB, then the one byte past the cap


@pytest.mark.parametrize("size", [10 * 1024**3, 1001], ids=["sparse 10 GiB", "one byte past a cap of 1000"])
def test_a_file_past_the_cap_by_its_stat_size_is_refused_before_it_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    path = tmp_path / "big.json"
    with open(path, "wb") as fh:
        fh.truncate(size)
    if size == 1001:
        monkeypatch.setattr(stage_trace_schema, "MAX_FILE_BYTES", 1000)
    opened: list[str] = []
    monkeypatch.setattr(stage_trace_schema, "open", lambda *a, **_k: opened.append(str(a[0])) or _Endless(), raising=False)
    with pytest.raises(stage_trace_schema.FileProblem, match=rf"larger than \d+ bytes \({size}\)"):
        stage_trace_schema.read_document(str(path))
    assert opened == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are a POSIX feature")
def test_a_trace_sent_through_a_pipe_in_two_parts_is_read_whole(pair: tuple[Path, Path], tmp_path: Path) -> None:
    data = pair[1].read_bytes()
    pipe = tmp_path / "pipe.json"
    os.mkfifo(pipe)

    def feed() -> None:
        with open(pipe, "wb", buffering=0) as fh:
            fh.write(data[: len(data) // 2])
            time.sleep(0.5)
            fh.write(data[len(data) // 2 :])

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    try:
        code, lines = diff(pair[0], pipe)
    finally:
        writer.join(timeout=30)
    assert code == 0, lines


def test_a_file_longer_than_one_chunk_is_read_whole_across_a_split_character(tmp_path: Path) -> None:
    chunk = stage_trace_schema._CHUNK
    head = b'{"k": "'
    data = b" " * (chunk - 1 - len(head)) + head + "\u00e9".encode() + b'"}' + b" " * (chunk + chunk // 2)
    assert data[chunk - 1 : chunk + 1] == "\u00e9".encode() and len(data) > 2 * chunk  # the character spans the first chunk edge
    path = tmp_path / "long.json"
    path.write_bytes(data)
    assert stage_trace_schema.read_document(str(path)) == {"k": "\u00e9"}


def test_a_valid_trace_longer_than_two_chunks_compares_equal(pair: tuple[Path, Path], tmp_path: Path) -> None:
    padded = tmp_path / "padded.json"
    padded.write_bytes(b" " * (2 * stage_trace_schema._CHUNK) + pair[1].read_bytes())
    code, lines = diff(pair[0], padded)
    assert code == 0, lines


@pytest.mark.skipif(not os.path.exists("/dev/zero") or not sys.platform.startswith("linux"), reason="a Linux endless device")
@pytest.mark.parametrize("mib", [100, 300])
def test_running_out_of_memory_while_reading_is_unverified_never_a_difference(pair: tuple[Path, Path], mib: int) -> None:
    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (mib * 1024 * 1024, mib * 1024 * 1024))

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run(
        [sys.executable, "-m", "mind_mem.mm_cli", "trace-diff", str(pair[0]), "/dev/zero"],
        preexec_fn=limit,  # noqa: PLW1509 - the child sets its own limit before it runs
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=200,
    )
    lines = done.stdout.strip().splitlines()
    assert done.returncode == 2, done.stdout + done.stderr
    assert len(lines) == 1 and lines[0].startswith("unverified: B "), lines


def test_running_out_of_memory_while_comparing_is_unverified(pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import stage_trace_diff

    def no_memory(*_a: object, **_k: object) -> None:
        raise MemoryError

    monkeypatch.setattr(stage_trace_diff, "_check_pair", no_memory)
    code, lines = stage_trace_diff.compare(str(pair[0]), str(pair[1]))
    assert code == 2 and lines == ["unverified: the pair is too large for the memory of this process (MemoryError)"]

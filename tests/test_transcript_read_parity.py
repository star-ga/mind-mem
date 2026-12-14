# Copyright 2026 STARGA, Inc.
"""Every reader of a transcript sees the same messages, from one read.

``read_transcript`` and ``parse_transcript`` share one decoding: the decoding
of ``open(path, "r", encoding="utf-8")``, which the reference below uses. The
differential test runs all three on a generated corpus: lines over 64 KB with
messages after 64 KB, LF, CRLF, lone CR, U+2028, invalid UTF-8, a UTF-8 BOM, a multibyte
character across a read-chunk edge, an empty file and no final newline. The
messages, or the raised exception, must be equal, and the digest must be the
64 KB-prefix digest of the file bytes. The read streams: it equals a whole-file
read across byte 65,536 (CRLF, lone CR, multibyte characters), raises on invalid
UTF-8 anywhere, keeps the 64 KB digest limit, and its peak memory stays far
below the size of a 16 MB file.

The corpus bootstrap opens each transcript once, and a dry run of a summarised
transcript is a dedup skip that prints nothing to write.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import random
import sys
from typing import Any

import pytest
from _transcript_reference import reference_read

from mind_mem import bootstrap_corpus, session_summarizer
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import _parse_lines, parse_transcript, read_transcript

_ENDS = (b"\n", b"\r\n", b"\r")


def _line(text: str, role: str = "user") -> bytes:
    return json.dumps({"role": role, "content": text}, ensure_ascii=False).encode()


def _random_file(rng: random.Random) -> bytes:
    parts: list[bytes] = []
    for n in range(rng.randint(1, 8)):
        kind = rng.choice(["short", "long", "sep", "bad", "nested", "junk", "blank"])
        if kind == "short":
            parts.append(_line(f"message {n} " + "é" * rng.randint(0, 3000)))
        elif kind == "long":
            parts.append(_line("x" * rng.randint(60_000, 140_000) + f" end {n}"))
        elif kind == "sep":
            parts.append(_line(f"one line {n}") + " ".encode() + _line(f"same line {n}"))
        elif kind == "bad":
            parts.append(b'{"role":"user","content":"bad \xff byte"}')
        elif kind == "nested":
            parts.append(json.dumps({"message": {"role": "assistant", "content": [{"type": "text", "text": f"nested {n}"}]}}).encode())
        elif kind == "junk":
            parts.append(b"not json")
        parts.append(rng.choice(_ENDS))
    data = b"".join(parts)
    return data[:-1] if rng.random() < 0.3 and data.endswith(b"\n") else data


def _corpus() -> list[tuple[str, bytes]]:
    edge = b'{"role":"user","content":"' + b"a" * (8192 - 26 - 1) + "€ crosses a chunk edge".encode() + b'"}\n'
    fixed = [
        ("empty", b""),
        ("no-final-newline", _line("first") + b"\n" + _line("last")),
        ("late-message", _line("a" * 70_000) + b"\n" + _line("the message after 64 KB") + b"\n"),
        ("crlf", _line("one") + b"\r\n" + _line("two") + b"\r\n"),
        ("lone-cr", _line("first") + b"\r" + _line("second") + b"\r"),
        ("u2028", _line("a b") + " ".encode() + _line("c") + b"\n"),
        ("invalid-utf8", _line("ok") + b"\n" + b'{"role":"user","content":"bad \xff byte"}\n'),
        ("invalid-after-64k", _line("b" * 70_000) + b"\n" + b"\xfe\xff\n"),
        ("chunk-edge", edge + _line("after the edge") + b"\n"),
        ("utf8-bom", b"\xef\xbb\xbf" + _line("first") + b"\n" + _line("second") + b"\n"),
    ]
    rng = random.Random(20261212)
    return fixed + [(f"random-{k}", _random_file(rng)) for k in range(40)]


def _outcome(read: Any) -> tuple[Any, ...]:
    try:
        return ("messages", read())
    except Exception as exc:  # noqa: BLE001 - every exception must match, type and text
        return ("raises", type(exc), str(exc))


def _reference(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return _parse_lines(f, path)


@pytest.mark.parametrize(("name", "data"), _corpus(), ids=[n for n, _ in _corpus()])
def test_read_and_parse_give_the_messages_of_a_text_mode_read(name, data, tmp_path) -> None:
    path = str(tmp_path / f"{name}.jsonl")
    with open(path, "wb") as handle:
        handle.write(data)
    want = _outcome(lambda: _reference(path))
    assert _outcome(lambda: read_transcript(path)[0]) == want, name
    assert _outcome(lambda: parse_transcript(path)) == want, name
    if want[0] == "messages":
        assert read_transcript(path)[1] == hashlib.sha256(data[:65536]).hexdigest()[:16]


def test_the_corpus_holds_every_required_case(tmp_path) -> None:
    """The positive control: the fixed cases really have the property each name claims."""
    cases = dict(_corpus())
    late = str(tmp_path / "late.jsonl")
    with open(late, "wb") as handle:
        handle.write(cases["late-message"])
    assert [m["content"] for m in read_transcript(late)[0]][-1] == "the message after 64 KB"
    assert len(cases["late-message"]) > 65536
    assert [len(_reference_bytes(tmp_path, cases[k])) for k in ("lone-cr", "crlf", "utf8-bom")] == [2, 2, 1]
    with pytest.raises(UnicodeDecodeError):
        _reference_bytes(tmp_path, cases["invalid-utf8"])


def _reference_bytes(tmp_path, data: bytes) -> list[dict]:
    path = str(tmp_path / "ref.jsonl")
    with open(path, "wb") as handle:
        handle.write(data)
    return _reference(path)


def _transcript(folder, name: str, version: int = 0) -> str:
    path = str(folder / name)
    with open(path, "wb") as handle:
        handle.write(b"".join(_line(f"We decided to ship V{version}-{i} on friday.") + b"\n" for i in range(4)))
    return path


@pytest.mark.parametrize("dry_run", [False, True])
def test_the_bootstrap_opens_each_transcript_once(dry_run, tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    transcripts = [_transcript(tmp_path, f"t{k}.jsonl", k) for k in range(2)]
    opens: dict[str, int] = dict.fromkeys(transcripts, 0)
    real_open, real_os_open = builtins.open, os.open

    def count(file: Any) -> None:
        if not isinstance(file, int) and os.path.abspath(os.fsdecode(file)) in opens:
            opens[os.path.abspath(os.fsdecode(file))] += 1

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        count(file)
        return real_open(file, *args, **kwargs)

    def spy_os_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        count(file)
        return real_os_open(file, *args, **kwargs)

    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: list(transcripts))
    entity_text: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", spy_open)
        patch.setattr(io, "open", spy_open)
        patch.setattr(os, "open", spy_os_open)
        found, detected, _, summaries = bootstrap_corpus._phase_transcripts(
            workspace, dry_run=dry_run, max_transcripts=0, today="2026-01-01", entity_text=entity_text, out=io.StringIO()
        )
    assert opens == dict.fromkeys(transcripts, 1), opens
    assert (found, summaries) == (2, 2) and detected == 8
    assert [("V0-0" in t, "V1-0" in t) for t in entity_text] == [(True, False), (False, True)]


def test_a_dry_run_of_a_summarised_transcript_is_a_dedup_skip(tmp_path, monkeypatch, capsys) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    transcript = _transcript(tmp_path, "t.jsonl")
    messages, digest = read_transcript(transcript)
    assert session_summarizer.write_summary(workspace, transcript, messages, transcript_hash=digest)
    capsys.readouterr()
    assert session_summarizer.write_summary(workspace, transcript, messages, dry_run=True, transcript_hash=digest) is None
    monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", transcript, "--dry-run"])
    session_summarizer.main()
    printed = capsys.readouterr().out
    assert "Would write" not in printed, printed


def _whole_read(data: bytes, path: str) -> tuple[list[dict], str]:
    """The whole-file form that the streamed read must equal: decode all bytes, hash their 64 KB prefix."""
    lines = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="strict", newline=None)
    return _parse_lines(lines, path), hashlib.sha256(data[:65536]).hexdigest()[:16]


def _at_edge(tail: bytes) -> bytes:
    """A line that ends so that the first byte of *tail* sits at byte 65,535 of the file."""
    head = b'{"role":"user","content":"'
    return head + b"p" * (65535 - len(head)) + tail


_EDGE_CASES = {
    "crlf-across-64k": _at_edge(b'"}\r\n') + _line("after a CRLF") + b"\r\n",
    "cr-at-64k": _at_edge(b'"}\r') + _line("after a lone CR") + b"\r",
    "multibyte-across-64k": _at_edge(b"\xe2\x82\xac" + b' crosses byte 65,536"}\n') + _line("after the euro") + b"\n",
    "four-byte-across-64k": _at_edge("\U0001f600".encode() + b'"}\n') + _line("after the emoji") + b"\n",
}


@pytest.mark.parametrize("name", sorted(_EDGE_CASES))
def test_the_streamed_read_equals_the_whole_read_across_the_digest_edge(name, tmp_path) -> None:
    data = _EDGE_CASES[name]
    assert len(data) > 65536 and data[65535:65536] in (b'"', b"\xe2", b"\xf0"), "the case must cross byte 65,536"
    path = str(tmp_path / f"{name}.jsonl")
    with open(path, "wb") as handle:
        handle.write(data)
    messages, digest = read_transcript(path)
    assert (messages, digest) == _whole_read(data, path)
    assert len(messages) == 2 and messages[1]["content"].startswith("after")


@pytest.mark.parametrize("bad_at", [10, 65535, 65536, 200_000])
def test_invalid_utf8_raises_wherever_it_sits(bad_at, tmp_path) -> None:
    data = bytearray(b"\n" * (bad_at + 10))
    data[bad_at] = 0xFF
    path = str(tmp_path / "bad.jsonl")
    with open(path, "wb") as handle:
        handle.write(bytes(data))
    with pytest.raises(UnicodeDecodeError):
        read_transcript(path)


def test_the_digest_covers_only_the_first_64_kb(tmp_path) -> None:
    """The kept format: transcripts that differ only after 64 KB share one digest; a change inside it does not."""
    base = _line("a" * 70_000) + b"\n"
    variants = {"base": base + _line("one") + b"\n", "late": base + _line("two") + b"\n", "early": b"\n" + base}
    digests = {}
    for name, data in variants.items():
        path = str(tmp_path / f"{name}.jsonl")
        with open(path, "wb") as handle:
            handle.write(data)
        digests[name] = read_transcript(path)[1]
    assert digests["base"] == digests["late"] != digests["early"]


def _row(k: int) -> bytes:
    return json.dumps({"role": "user", "content": f"We decided to use Late{k} for the build"}).encode() + b"\n"


def test_the_read_streams_and_never_holds_the_file_whole(tmp_path) -> None:
    """Peak memory stays far below the file size, and the read reaches the messages after 8 MiB, 16 MiB and at the end."""
    import tracemalloc

    path = str(tmp_path / "big.jsonl")
    with open(path, "wb") as handle:
        handle.write(_row(0))
        for k in (1, 2):
            for _ in range(8 * 1024):
                handle.write(b" " * 1023 + b"\n")
            handle.write(_row(k))  # right after 8 MiB, then right after 16 MiB
        handle.write(_row(3).rstrip(b"\n"))  # the very last bytes of the file
    tracemalloc.start()
    try:
        messages, digest = read_transcript(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    want = reference_read(path)
    assert [m["line"] for m in want.messages] == [1, 8194, 16387, 16388], "the reference reads every message"
    assert (messages, digest) == (list(want.messages), want.digest)
    assert peak < 2 * 1024 * 1024, f"peak {peak} bytes: the file was read whole"

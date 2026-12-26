# Copyright 2026 STARGA, Inc.
"""A damaged bundle or dump gives the normal error of its door, never a raw exception."""

from __future__ import annotations

import gzip
import io
import json
import logging
import tarfile
from pathlib import Path

import pytest

from mind_mem import mm_cli
from mind_mem.context_core import CoreLoadError, build_core, load_core

# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------


def _good(tmp_path: Path) -> bytes:
    path = tmp_path / "good.mmcore"
    build_core(str(path), namespace="ns", version="1", blocks=[{"_id": f"B-{n}", "text": "x" * 200} for n in range(200)])
    return path.read_bytes()


def _archive(entries: dict[str, bytes]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for name, body in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return raw.getvalue()


def _manifest(**changes: object) -> bytes:
    fields: dict[str, object] = {
        "namespace": "ns",
        "version": "1",
        "format_version": "1.0",
        "built_at": "2026-01-01T00:00:00Z",
        "block_count": 0,
        "edge_count": 0,
        "has_retrieval_policies": False,
        "has_ontology": False,
        "content_hash": "0" * 64,
    }
    fields.update(changes)
    return json.dumps(fields).encode()


def _raw_manifest(key: str, literal: str) -> bytes:
    return _manifest(**{key: "@@"}).replace(b'"@@"', literal.encode())


def _truncated(tmp_path: Path, part: float) -> bytes:
    good = _good(tmp_path)
    return good[: int(len(good) * part)]


def _bad_member(tmp_path: Path) -> bytes:
    """A good archive whose tar stream ends inside a member."""
    return gzip.compress(gzip.decompress(_good(tmp_path))[:700])


def _bad_stream(tmp_path: Path) -> bytes:
    good = _good(tmp_path)
    return good[:20] + b"\xff" * 40 + good[60:]


def _bad_checksum(tmp_path: Path) -> bytes:
    good = _good(tmp_path)
    return good[:-8] + b"\x00" * 8


DEEP = b"[" * 200000
BUNDLES = {
    "half": lambda p: _truncated(p, 0.5),
    "no_trailer": lambda p: _truncated(p, 0.97),
    "three_bytes": lambda p: _good(p)[:3],
    "empty": lambda p: b"",
    "bad_member": _bad_member,
    "bad_stream": _bad_stream,
    "bad_checksum": _bad_checksum,
    "not_gzip": lambda p: b"no archive",
    "manifest_deep": lambda p: _archive({"manifest.json": DEEP}),
    "manifest_is_a_list": lambda p: _archive({"manifest.json": b"[1]"}),
    "manifest_is_a_number": lambda p: _archive({"manifest.json": b"7"}),
    "count_is_a_word": lambda p: _archive({"manifest.json": _manifest(block_count="many")}),
    "count_is_a_list": lambda p: _archive({"manifest.json": _manifest(block_count=[1])}),
    "count_is_1e999": lambda p: _archive({"manifest.json": _raw_manifest("block_count", "1e999")}),
    "count_has_6000_digits": lambda p: _archive({"manifest.json": _raw_manifest("block_count", "9" * 6000)}),
    "metadata_is_a_number": lambda p: _archive({"manifest.json": _manifest(metadata=7)}),
    "blocks_deep": lambda p: _archive({"manifest.json": _manifest(), "blocks.jsonl": DEEP}),
    "blocks_huge_number": lambda p: _archive({"manifest.json": _manifest(), "blocks.jsonl": b'{"a":' + b"9" * 6000 + b"}"}),
    "policies_deep": lambda p: _archive({"manifest.json": _manifest(), "retrieval_policies.json": DEEP}),
    "ontology_huge_number": lambda p: _archive({"manifest.json": _manifest(), "ontology.json": b"9" * 6000}),
}


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_a_damaged_bundle_is_refused_with_the_load_error(name: str, tmp_path: Path) -> None:
    path = tmp_path / f"{name}.mmcore"
    path.write_bytes(BUNDLES[name](tmp_path))

    with pytest.raises(CoreLoadError):
        load_core(str(path), verify=False)


def test_the_good_bundle_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "ok.mmcore"
    path.write_bytes(_good(tmp_path))

    assert load_core(str(path)).block_count() == 200


def test_the_load_tool_answers_a_truncated_bundle_with_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import core

    ws = tmp_path / "ws"
    (ws / "memory" / "cores").mkdir(parents=True)
    (ws / "memory" / "cores" / "half.mmcore").write_bytes(_truncated(tmp_path, 0.5))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")

    assert "error" in json.loads(core.load_core("half.mmcore"))


# ---------------------------------------------------------------------------
# Dumps
# ---------------------------------------------------------------------------


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    ws = tmp_path / "ws"
    for sub in ("memory", "decisions", "tasks", "entities", "intelligence"):
        (ws / sub).mkdir(parents=True)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setattr(logging, "raiseExceptions", False)  # a log handler can hold the closed stream of an earlier test
    return str(ws)


HUGE = "9" * 6000
NESTED_ID = "[" * 3000 + "1" + "]" * 3000

#: One shape of each dump format, with ``@`` where the hostile value goes.
FORMATS = {
    "mem0": '[{"id": "1", "memory": "invented", "metadata": {"k": @}}]',
    "chroma": '{"ids": [@], "documents": ["invented"]}',
    "letta": '{"core_memory": {"human": "invented"}, "created_at": @}',
    "chatjson": '{"messages": [{"role": "user", "content": "invented", "id": @}]}',
}
HOSTILE = {
    "deep": "[" * 200000,
    "deep_but_closed": NESTED_ID,
    "huge_integer": HUGE,
    "infinity": "1e999",
    "lone_surrogate": '"\\udcff"',
    "object": "{}",
}


def _import(system: str, text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    dump = tmp_path / "dump.json"
    dump.write_text(text, encoding="utf-8")
    code = mm_cli.main(["import", "--from", system, str(dump)])
    return code, capsys.readouterr().err


@pytest.mark.parametrize("value", sorted(HOSTILE))
@pytest.mark.parametrize("system", sorted(FORMATS))
def test_a_hostile_value_in_a_dump_gives_the_normal_answer(
    system: str, value: str, tmp_path: Path, workspace: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 0 (the value is harmless there) or exit 3 with the command's own message. No other exception leaves ``main``."""
    code, err = _import(system, FORMATS[system].replace("@", HOSTILE[value]), tmp_path, capsys)

    assert code in (0, mm_cli.IMPORT_EXIT_BAD_DUMP), err
    assert "Traceback" not in err
    if value in ("deep", "huge_integer"):
        assert code == mm_cli.IMPORT_EXIT_BAD_DUMP
        assert "mm import: " in err


@pytest.mark.parametrize("system", sorted(FORMATS))
@pytest.mark.parametrize("text", ['{"documents": "no list"}', "7", '"text"', "null", "[[[]]]", '{"messages": 7}', '{"results": {}}'])
def test_wrong_types_in_a_dump_give_the_normal_answer(
    system: str, text: str, tmp_path: Path, workspace: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, err = _import(system, text, tmp_path, capsys)

    assert code in (0, mm_cli.IMPORT_EXIT_BAD_DUMP), err
    assert "Traceback" not in err


@pytest.mark.parametrize("front", ["a: " + HUGE, "a: 1e999", "tags: " + "[" * 3000, "title: \udcff"])
def test_a_hostile_note_header_gives_the_normal_answer(
    front: str, tmp_path: Path, workspace: str, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "n.md").write_bytes(f"---\n{front}\n---\nbody\n".encode("utf-8", "surrogatepass"))

    code = mm_cli.main(["import", "--from", "markdown", str(tree)])

    assert code in (0, mm_cli.IMPORT_EXIT_BAD_DUMP), capsys.readouterr().err

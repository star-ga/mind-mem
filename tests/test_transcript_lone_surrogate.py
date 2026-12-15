# Copyright 2026 STARGA, Inc.
"""A lone surrogate in a transcript is written as its escape by every entry; no entry raises.

A transcript line can hold a JSON-escaped lone surrogate (``\\ud800``) in its
content or its role, and a transcript file name an undecodable byte (``\\udcff``
after the file system decoding). UTF-8 cannot encode either, and every writer
raised ``UnicodeEncodeError`` on it. The rule: the text is written with each
lone surrogate as its six-character escape, the characters the transcript
itself holds. The entries are the summary CLI and the corpus bootstrap, each as
a dry run and as a real run, and the capture CLI. Every file they write, all
they print and every value they give the governance gate must be strict UTF-8
and hold the escape.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import sys
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, governance_gate, session_summarizer, transcript_capture
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import parse_transcript

_ENTRIES = ("summary_cli", "summary_cli_dry", "capture_cli", "bootstrap", "bootstrap_dry")
_KINDS = ("content", "role", "path")


def _transcript(kind: str, folder: str) -> tuple[str, str]:
    """A transcript with a lone surrogate in *kind*, and the escape its written text must hold."""
    role, tail, name = "user", "end", b"t.jsonl"
    if kind == "content":
        tail = "\ud800 end"
    elif kind == "role":
        role = "us\udc00er"
    else:
        name = b"t\xff.jsonl"
    rows = [json.dumps({"role": role, "content": f"We decided to use Alpha{k} for the build {tail}"}) for k in range(4)]
    path = os.fsdecode(os.path.join(os.fsencode(folder), name))
    with open(path, "wb") as handle:
        handle.write(("\n".join(rows) + "\n").encode("ascii"))
    return path, {"content": "\\ud800", "role": "\\udc00", "path": "\\udcff"}[kind]


def _run(entry: str, workspace: str, path: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run *entry* on *path* with a strict UTF-8 standard output; what it printed."""
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", out)
    for module in (session_summarizer, transcript_capture, bootstrap_corpus):
        monkeypatch.setattr(module, "find_recent_transcripts", lambda days=3: [path])
    dry = entry.endswith("_dry")
    if entry.startswith("summary_cli"):
        monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", path] + (["--dry-run"] if dry else []))
        session_summarizer.main()
    elif entry == "capture_cli":
        monkeypatch.setattr(sys, "argv", ["transcript_capture", workspace, "--transcript", path])
        transcript_capture.main()
    else:
        bootstrap_corpus.run_bootstrap(workspace, dry_run=dry, out=out)
    return out.buffer.getvalue().decode("utf-8")


def _admissions(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The arguments of every ``admit_block`` call, as the gate records them."""
    seen: list[dict[str, Any]] = []
    real = governance_gate.GovernanceGate.admit_block

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = inspect.signature(real).bind(self, *args, **kwargs).arguments
        seen.append({k: v for k, v in bound.items() if k != "self"})
        return real(self, *args, **kwargs)

    monkeypatch.setattr(governance_gate.GovernanceGate, "admit_block", spy)
    return seen


def _written(workspace: str) -> str:
    """Every Markdown file of *workspace*, read as strict UTF-8."""
    texts = []
    for root, _, names in sorted(os.walk(workspace)):
        for name in sorted(names):
            if name.endswith(".md"):
                with open(os.path.join(root, name), encoding="utf-8", errors="strict") as handle:
                    texts.append(handle.read())
    return "".join(texts)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_lone_surrogate_is_written_as_its_escape(entry, kind, tmp_path, monkeypatch) -> None:
    if kind == "path" and not sys.platform.startswith("linux"):
        pytest.skip("only Linux keeps a file name with an undecodable byte")
    workspace = str(tmp_path / "ws")
    init(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    before = _written(workspace)
    path, escape = _transcript(kind, str(tmp_path))
    admitted = _admissions(monkeypatch)
    printed = _run(entry, workspace, path, monkeypatch)
    recorded = json.dumps(admitted, ensure_ascii=False, default=str).encode("utf-8")  # raises on a lone surrogate
    written = _written(workspace)
    if entry.endswith("_dry"):
        assert written == before, "a dry run writes nothing"
        assert escape in printed and "Would write" in printed
    elif entry == "capture_cli":  # it writes the signal text; it prints the role and the path
        assert escape in (written if kind == "content" else printed) and escape not in before
    else:
        assert "[SESS-" in written and escape in written.rsplit("[SESS-", 1)[-1], "the summary block holds the escape"
        assert escape.encode() in recorded, "the gate records the escape"


def test_the_escape_names_each_lone_surrogate_and_keeps_other_text() -> None:
    from mind_mem.transcript_capture import encodable_text  # inside: the main tree has no such name, and the other tests run there

    assert encodable_text("a\ud800b\udfffc") == "a\\ud800b\\udfffc"
    kept = "café \U0001f600 日本語   plain \\ud800 already"
    assert encodable_text(kept) == kept


def test_the_parse_gives_the_escape_and_a_pair_stays_one_character(tmp_path) -> None:
    path = tmp_path / "t.jsonl"
    rows = [{"role": "user", "content": "lone \ud800 here"}, {"role": "x\udfff", "content": "pair 😀 here"}]
    path.write_bytes(("\n".join(json.dumps(row) for row in rows) + "\n").encode("ascii"))
    messages = parse_transcript(str(path))
    assert [(m["role"], m["content"]) for m in messages] == [("user", "lone \\ud800 here"), ("x\\udfff", "pair \U0001f600 here")]

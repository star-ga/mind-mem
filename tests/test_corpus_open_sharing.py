"""A store door reads and replaces a corpus file through the short refusal Windows gives during a replace.

On Windows, an open of a file while another process replaces it is refused
with a sharing violation (``[Errno 13] Permission denied``), and so is a
replace while a reader has it open. No Windows host runs these cells, so each
one injects that refusal at the open or the replace and makes the wait apply,
as it does on Windows. What only CI on Windows shows is that the real refusal
has this form and lasts no longer than the bound.
"""

from __future__ import annotations

import builtins
import errno
import os
import time
from pathlib import Path

import pytest

DECISIONS = (
    "[D-20260301-001]\nStatement: Use JWT for authentication\nStatus: active\n\n---\n\n"
    "[D-20260301-002]\nStatement: Prefer PostgreSQL\nStatus: active\n"
)


@pytest.fixture()
def ws(tmp_path: Path) -> str:
    root = tmp_path / "workspace"
    (root / "decisions").mkdir(parents=True)
    (root / "decisions" / "DECISIONS.md").write_text(DECISIONS, encoding="utf-8")
    return str(root)


def _denied(path: str) -> PermissionError:
    return PermissionError(errno.EACCES, "Permission denied", path)


@pytest.fixture()
def windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wait applies, as on Windows."""
    from mind_mem import corpus_open

    monkeypatch.setattr(corpus_open, "_waits", lambda: True)


class Refusals:
    """Refuse the next *n* opens (or replaces) of the files whose name ends with *name*.

    With ``alternate``, an open is refused once and its retry is let through,
    so each open site on the path meets one refusal.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str, alternate: bool = False) -> None:
        self.opens, self.replaces, self.tries, self.sites = 0, 0, 0, 0
        real_open, real_replace = builtins.open, os.replace
        passed = [False]

        def opener(file, *args, **kwargs):  # type: ignore[no-untyped-def]
            if isinstance(file, str) and file.endswith(name) and self.opens and not (alternate and passed[0]):
                self.opens -= 1
                self.tries += 1
                passed[0] = True
                raise _denied(file)
            if isinstance(file, str) and file.endswith(name):
                self.sites += 1
                passed[0] = False
            return real_open(file, *args, **kwargs)

        def replacer(src, dst):  # type: ignore[no-untyped-def]
            if str(dst).endswith(name) and self.replaces:
                self.replaces -= 1
                self.tries += 1
                raise _denied(str(dst))
            return real_replace(src, dst)

        monkeypatch.setattr(builtins, "open", opener)
        monkeypatch.setattr(os, "replace", replacer)


def test_the_lookup_of_one_block_reads_through_a_sharing_violation(ws: str, windows: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_lookup import get_by_id_in_file

    refusals = Refusals(monkeypatch, "DECISIONS.md")
    refusals.opens = 2
    block = get_by_id_in_file(os.path.join(ws, "decisions", "DECISIONS.md"), "D-20260301-002")
    assert block is not None and block["Statement"] == "Prefer PostgreSQL" and refusals.tries == 2


def test_the_parse_of_a_corpus_file_reads_through_a_sharing_violation(ws: str, windows: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_parser import parse_file

    refusals = Refusals(monkeypatch, "DECISIONS.md")
    refusals.opens = 2
    assert [b["_id"] for b in parse_file(os.path.join(ws, "decisions", "DECISIONS.md"))] == ["D-20260301-001", "D-20260301-002"]


def test_a_compare_and_write_door_reads_and_replaces_through_sharing_violations(
    ws: str, windows: None, admitted: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The door of the failing CI run: write_unchanged reads the block again under its create lock, then replaces the file."""
    from mind_mem.block_cas import read_for_write, write_unchanged
    from mind_mem.block_store import MarkdownBlockStore

    store = MarkdownBlockStore(ws, corpus_dirs=("decisions",))
    block, seen = read_for_write(store, "D-20260301-002")
    assert block is not None
    refusals = Refusals(monkeypatch, "DECISIONS.md", alternate=True)
    refusals.opens, refusals.replaces = 10**6, 2
    write_unchanged(store, {**block, "Statement": "Prefer SQLite"}, seen)
    monkeypatch.undo()
    assert refusals.sites >= 3, refusals.sites  # the read under the create lock, the edit read and the read-back each met one
    assert MarkdownBlockStore(ws, corpus_dirs=("decisions",)).get_by_id("D-20260301-002")["Statement"] == "Prefer SQLite"
    assert refusals.replaces == 0


def test_a_real_denial_raises_its_own_error_after_the_bound(ws: str, windows: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import corpus_open
    from mind_mem.block_lookup import get_by_id_in_file

    monkeypatch.setattr(corpus_open, "WAIT_BOUND", 0.05)
    refusals = Refusals(monkeypatch, "DECISIONS.md")
    refusals.opens = 10**6
    started = time.monotonic()
    with pytest.raises(PermissionError) as raised:
        get_by_id_in_file(os.path.join(ws, "decisions", "DECISIONS.md"), "D-20260301-002")
    assert raised.value.errno == errno.EACCES and raised.value.filename.endswith("DECISIONS.md")
    assert refusals.tries > 1 and time.monotonic() - started < 1.0, refusals.tries  # it waited, and the bound ended the wait


def test_a_replace_that_stays_refused_raises_its_own_error_after_the_bound(ws: str, windows: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import corpus_open

    monkeypatch.setattr(corpus_open, "WAIT_BOUND", 0.05)
    target = os.path.join(ws, "decisions", "DECISIONS.md")
    src = target + ".tmp"
    Path(src).write_text("x", encoding="utf-8")
    refusals = Refusals(monkeypatch, "DECISIONS.md")
    refusals.replaces = 10**6
    with pytest.raises(PermissionError):
        corpus_open.replace_corpus(src, target)
    assert refusals.tries > 1 and Path(target).read_text(encoding="utf-8") == DECISIONS


def test_on_posix_the_first_denial_raises_at_once(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import corpus_open
    from mind_mem.block_lookup import get_by_id_in_file

    monkeypatch.setattr(corpus_open, "_waits", lambda: False)
    refusals = Refusals(monkeypatch, "DECISIONS.md")
    refusals.opens = 1
    with pytest.raises(PermissionError):
        get_by_id_in_file(os.path.join(ws, "decisions", "DECISIONS.md"), "D-20260301-002")
    assert refusals.tries == 1


@pytest.mark.parametrize("code", [errno.ENOENT, errno.EIO])
def test_an_error_that_is_not_a_sharing_violation_is_not_waited_on(
    code: int, ws: str, windows: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem import corpus_open

    calls = []

    def fail() -> None:
        calls.append(1)
        raise OSError(code, os.strerror(code))

    with pytest.raises(OSError) as raised:
        corpus_open._through_sharing(fail)
    assert raised.value.errno == code and calls == [1]


@pytest.mark.parametrize(("platform", "waits"), [("win32", True), ("linux", False), ("darwin", False)])
def test_the_wait_applies_on_windows_only(platform: str, waits: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from mind_mem import corpus_open

    monkeypatch.setattr(sys, "platform", platform)
    assert corpus_open._waits() is waits

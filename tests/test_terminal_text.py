# Copyright 2026 STARGA, Inc.
"""What a command prints: stored control characters are shown as text, in every command, and a pipe gets the exact text."""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem.init_workspace import init

SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
#: Colour, clear screen, window title, one-byte CSI, backspace, a turned reading direction.
STORED = "red \x1b[31m\x1b[2J \x1b]0;TITLE\x07 \x9b31m x\x08\x08 \u202eabc"
ACTS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
BLOCK_ID = "D-20261201-001"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "ws"
    init(str(root))
    with open(root / "decisions" / "DECISIONS.md", "a", encoding="utf-8", newline="") as handle:
        handle.write(f"\n[{BLOCK_ID}]\nType: decision\nDate: 2026-12-01\nStatus: active\nStatement: the windmill is {STORED} and tall\n")
    (root / "frames").mkdir(exist_ok=True)
    frame = f"[TF-20261201-001]\nType: TaskFrame\nGoal: Paint the windmill {STORED}\nStatus: active\nSteps:\n- todo: buy paint\n"
    (root / "frames" / "FRAMES.md").write_text(frame, encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return str(root)


COMMANDS = {
    "inject": ["mind_mem.mm_cli", "inject", "--agent", "claude-code", "windmill"],
    "inspect": ["mind_mem.mm_cli", "inspect", BLOCK_ID],
    "resume": ["mind_mem.mm_cli", "resume"],
    "resume-on-start": ["mind_mem.mm_cli", "resume-on-start"],
    "recall": ["mind_mem.recall", "--query", "windmill", "--workspace", "{ws}"],
    "chat": ["mind_mem.chat_cli", "-w", "{ws}", "windmill"],
    "block-parser": ["mind_mem.block_parser", "{ws}/decisions/DECISIONS.md"],
}


@pytest.mark.parametrize("command", COMMANDS.values(), ids=COMMANDS.keys())
def test_no_stored_control_character_reaches_the_output(ws: str, command: list[str]) -> None:
    args = [part.format(ws=ws) for part in command]
    done = subprocess.run([sys.executable, "-m", *args], capture_output=True, timeout=120, check=False)
    text = done.stdout.decode("utf-8").replace("\r\n", "\n")
    assert "windmill" in text, done.stderr.decode("utf-8", "replace")
    assert ACTS.findall(text) == []
    assert "\\u001b[31m" in text and "\\u0007" in text  # shown, not dropped


def test_a_json_answer_keeps_its_value(capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem.terminal_text import plain_output

    value = {"text": STORED + "\x7f"}
    with plain_output():
        print(json.dumps(value, ensure_ascii=False))
    printed = capsys.readouterr().out
    assert ACTS.findall(printed.rstrip("\n")) == [] and json.loads(printed) == value


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("terminal", [True, False])
def test_a_text_asked_for_as_stored_is_exact_in_a_pipe_only(monkeypatch: pytest.MonkeyPatch, terminal: bool) -> None:
    from mind_mem.terminal_text import plain_output, write_exact

    out = _Terminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    with plain_output():
        write_exact(STORED)
    assert (out.getvalue() == STORED) is not terminal
    assert bool(ACTS.search(out.getvalue())) is not terminal


def test_the_colours_of_the_command_stay_and_stored_ones_do_not(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import mm_cli
    from mind_mem.terminal_text import plain_output

    out = _Terminal()
    monkeypatch.setattr(sys, "stdout", out)
    with plain_output(), plain_output():  # an entry may stand inside of another one
        print(mm_cli._c("Block \x1b[8m", mm_cli._C_BOLD, mm_cli._C_CYAN))
    assert out.getvalue() == "\x1b[1m\x1b[36mBlock \\u001b[8m\x1b[0m\n"
    assert sys.stdout is out


def test_plain_text_and_line_ends_stay(capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem.terminal_text import plain_output

    print_over = "stored\rshown"
    with plain_output():
        print(print_over)
    assert capsys.readouterr().out == "stored\\u000dshown\n"
    text = "a\tb\r\nc \u00e9 \u6f22 \U0001f469\u200d\U0001f4bb"
    with plain_output():
        print(text)
    assert capsys.readouterr().out == text + "\n"


#: These print no stored text: a program for the MCP client that speaks the protocol on stdout, the version check, a new
#: key, the refresh of the version file, a benchmark table.
NO_STORED_TEXT = {"mcp_entry.py", "check_version.py", "api/issue_key.py", "self_update.py", "bench/longmemeval_suite.py"}


def test_every_program_that_prints_has_the_filter() -> None:
    bare = set()
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if '__name__ == "__main__"' not in text:
            continue
        names = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ast.walk(ast.parse(text))
            if isinstance(node, (ast.Name, ast.Attribute))
        }
        if names & {"print", "stdout"} and not names & {"cli_door", "plain_output"}:
            bare.add(path.relative_to(SRC).as_posix())
    assert bare == NO_STORED_TEXT

# Copyright 2026 STARGA, Inc.
"""A program that this package starts does not read the input of this process: on stdio that input holds the messages of the client."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import mind_mem

PACKAGE = Path(mind_mem.__file__).parent
STARTERS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
OTHERS = {("os", "system"), ("os", "popen"), ("asyncio", "create_subprocess_exec"), ("asyncio", "create_subprocess_shell")}

#: Starts that name their input in another way, and why.
REVIEWED = {
    ("self_update.py", "_spawn_refresh_worker"): "its options come from one dict, which sets stdin to DEVNULL",
    ("mm_cli.py", "_cmd_tool_run"): "`cat file | mm tool-run -- grep word`: the command of a person reads the input of that person",
}


def _starts(tree: ast.AST) -> list[tuple[str, ast.Call]]:
    """``(function, call)`` of each call that starts a program."""
    found: list[tuple[str, ast.Call]] = []

    def visit(node: ast.AST, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else where
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and isinstance(child.func.value, ast.Name):
                owner, name = child.func.value.id, child.func.attr
                if owner in ("subprocess", "_subprocess", "sp") and name in STARTERS or (owner, name) in OTHERS:
                    found.append((where, child))
            visit(child, inner)

    visit(tree, "<module>")
    return found


def _names_its_input(call: ast.Call) -> bool:
    given = {word.arg: word.value for word in call.keywords}
    if "input" in given:
        return not (isinstance(given["input"], ast.Constant) and given["input"].value is None)
    stdin = given.get("stdin")
    return isinstance(stdin, ast.Attribute) and stdin.attr in ("DEVNULL", "PIPE")


def _open(tree: ast.AST) -> list[str]:
    return [where for where, call in _starts(tree) if not _names_its_input(call)]


def test_every_start_of_a_program_names_its_input() -> None:
    seen, left = 0, set()
    for file in PACKAGE.rglob("*.py"):
        text = file.read_text(encoding="utf-8")
        assert "from subprocess import" not in text, f"{file}: the walk reads `subprocess.run`, so import the module"
        tree = ast.parse(text)
        seen += len(_starts(tree))
        left |= {(file.relative_to(PACKAGE).as_posix(), where) for where in _open(tree)}
    assert seen >= 17  # the walk reads the starts
    assert left == set(REVIEWED)


@pytest.mark.parametrize(
    "call", ["subprocess.run(['x'])", "subprocess.Popen(['x'], stdin=None)", "subprocess.run(['x'], input=None)", "os.system('x')"]
)
def test_the_walk_finds_a_start_with_the_input_of_this_process(call: str) -> None:
    assert _open(ast.parse(f"def door():\n    {call}\n")) == ["door"]


@pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a script with a first line that names its interpreter")
def test_the_arch_tool_leaves_the_input_of_the_server_alone(tmp_path: Path) -> None:
    tool = tmp_path / "arch-mind"
    tool.write_text(f"#!{sys.executable}\nimport sys\nprint('READ', repr(sys.stdin.read()))\n", encoding="utf-8")
    tool.chmod(0o755)
    body = (
        "import sys; from mind_mem.mcp.tools import arch_mind as a; print(a._run(['history'])['stdout']); print('LEFT', sys.stdin.read())"
    )
    env = {**os.environ, "ARCH_MIND_BIN": str(tool), "PYTHONPATH": str(PACKAGE.parent)}
    done = subprocess.run(
        [sys.executable, "-c", body],
        input="a message of the client",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
    )
    assert "READ ''" in done.stdout and "LEFT a message of the client" in done.stdout, done.stdout + done.stderr

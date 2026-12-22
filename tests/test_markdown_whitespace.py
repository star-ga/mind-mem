"""The docs check fails on trailing white space, and links inside the repository block.

The step ran ``find docs/ ... -exec grep -ln ' $' {} \\; | head -20 || echo``:
the pipe's status was head's, so it found lines and passed. The link check
ran with ``continue-on-error: true`` for every link. Now
``scripts/check_markdown_whitespace.py`` fails on a trailing space or tab
other than a two-space Markdown line break, links inside the repository are
checked by a step that blocks, and only external links stay advisory.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_markdown_whitespace.py"
WORKFLOW = ROOT / ".github" / "workflows" / "docs.yml"


def _check(tmp_path: Path, text: str) -> tuple[int, str]:
    (tmp_path / "page.md").write_text(text, encoding="utf-8")
    done = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], capture_output=True, text=True, encoding="utf-8", check=False)
    return done.returncode, done.stdout


def test_a_two_space_line_break_is_allowed(tmp_path: Path) -> None:
    assert _check(tmp_path, "first line  \nsecond line\n")[0] == 0


@pytest.mark.parametrize("line", ["one space ", "three spaces   ", "a tab\t", "two spaces and a tab \t", "   ", "\t"])
def test_other_trailing_white_space_fails_and_is_named(tmp_path: Path, line: str) -> None:
    code, out = _check(tmp_path, f"# title\n\n{line}\nlast\n")
    assert code == 1 and "page.md:3" in out


def test_the_docs_folder_has_no_trailing_white_space() -> None:
    done = subprocess.run([sys.executable, str(SCRIPT), str(ROOT / "docs")], capture_output=True, text=True, encoding="utf-8", check=False)
    assert done.returncode == 0, done.stdout


def test_a_bad_call_fails() -> None:
    assert subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, check=False).returncode == 2


def _step(text: str, name: str) -> str:
    start = text.index(f"- name: {name}")
    end = text.find("- name:", start + 1)
    return text[start : end if end > 0 else len(text)]


def test_links_inside_the_repository_block_and_external_links_are_advisory() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    inside = _step(text, "Check markdown links inside the repository")
    outside = _step(text, "Check external markdown links (advisory, another site can be down)")
    assert "continue-on-error" not in inside and ".github/mlc_internal.json" in inside
    assert "continue-on-error: true" in outside and ".github/mlc_config.json" in outside
    internal = json.loads((ROOT / ".github" / "mlc_internal.json").read_text(encoding="utf-8"))
    skipped = [re.compile(p["pattern"]) for p in internal["ignorePatterns"]]
    assert any(p.search("https://example.com/x") for p in skipped) and not any(p.search("docs/setup.md") for p in skipped)
    external = json.loads((ROOT / ".github" / "mlc_config.json").read_text(encoding="utf-8"))
    assert any(re.compile(p["pattern"]).search("docs/setup.md") for p in external["ignorePatterns"])


def test_the_formatting_step_runs_the_check() -> None:
    step = _step(WORKFLOW.read_text(encoding="utf-8"), "Validate markdown formatting")
    assert "python3 scripts/check_markdown_whitespace.py docs/" in step and "|| echo" not in step and "| head" not in step

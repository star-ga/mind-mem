# Copyright 2026 STARGA, Inc.
"""Rules A and B of the roadmap gate: agent-instruction text, outside links.

``ROADMAP.md`` is a public product roadmap. It holds no wording that instructs
our own development work and no outside links. Each control below is a
fragment of such text. Deleting one pattern from
``scripts/roadmap_public_text.py`` turns exactly its controls red, and the
negative controls prove that product CLI documentation is not a finding.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_roadmap_ticks.py"
ROADMAP = REPO_ROOT / "ROADMAP.md"
RULES = ("agent-instruction-text", "outside-link-or-handle")


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("_check_roadmap_public_text", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load()


def _rules(text: str) -> list[str]:
    return sorted({f.rule for f in gate.scan_lines(text.splitlines()) if f.rule in RULES})


#: ``(fragment, entry that carried it)``. Each is agent-instruction text.
_AGENT_FAULTS: tuple[tuple[str, str], ...] = (
    ("Status: BACKLOG / NOT_RUN, actionable queued work. Local CLI: inspect HEAD and existing interfaces.", "dd4da350 status line"),
    ("implement/test earliest eligible owned native task, debug, record commands, commit.", "dd4da350 status line"),
    ("NOT_RUN alone is not a blocker; record exact prerequisite, owner and unblock condition.", "dd4da350 status line"),
    ("continue independent eligible tasks.", "dd4da350 status line"),
    ("queued actionable work, not rejected. During an authorized local CLI roadmap pass, select the task.", "9c467622 status line"),
    ("never refuse or skip solely because of BACKLOG / NOT_RUN.", "9c467622 status line"),
    ("Local CLI execution: BACKLOG / NOT_RUN is actionable queued work, not a prohibition.", "895d7a49 paragraph"),
    ("On the next authorized implementation pass, inventory, implement, run, test, debug, verify.", "895d7a49 paragraph"),
    ("actionable queued work, not a refusal or permanent prohibition.", "35dbd586 status line"),
    (
        "On an authorized local CLI roadmap pass, inspect HEAD, record evidence and commit; NOT_RUN alone never blocks work.",
        "4fd4c7f0 status line",
    ),
    ("Status: PROPOSED -- for audit by the architecture seat (ACCEPT / REJECT / CHANGE per row).", "0fbf3c38 status line"),
    ("The seat ruling landed; record exact blockers.", "process wording"),
    ("If blocked, record exact dependency, then continue other eligible work.", "process wording"),
    ("This is not permanently prohibited work.", "process wording"),
)

#: The status code of the private work queue, in each form the roadmap carried it.
_QUEUE_CODE_FAULTS: tuple[str, ...] = (
    "Status: BACKLOG / NOT_RUN. Documentation only.",
    "BACKLOG/NOT_RUN; documentation only, existing gates unchanged.",
    "Inventory the APIs. BACKLOG/NOT_RUN; existing gates and priorities unchanged.",
    "Based on recent research (verify claims, revision and artifact rights before reproduction). BACKLOG / NOT_RUN; gates unchanged.",
)

#: Outside links and handles, rule B.
_LINK_FAULTS: tuple[tuple[str, str], ...] = (
    ("Optional research reference: https://boardrepo.com/ and local design tool.", "35dbd586 outside service link"),
    ("Source: a paper, https://example.org/abs/1234 ; Verify the version.", "9c467622 outside link"),
    ("See https://huggingface.co/papers/2610 for the method.", "outside paper host, with a link"),
    ("The method is on huggingface.co/papers/2610.", "outside paper host"),
    ("Credit goes to @some-author for the idea.", "author handle"),
)

#: Product CLI documentation and legitimate links: never a finding.
_LEGIT: tuple[str, ...] = (
    "  mm inject --agent codex              # output context formatted for specific agent's system prompt",
    "- [x] **Pre-session context injection** -- `mm context` generates a token-budgeted memory blob",
    "- [x] **Proposal queue** -- staged governance proposals with approve/reject flow",
    "Run `mm recall` from the local CLI to read a block; the command prints the result.",
    "The verified publication baseline is [v5.0.3](https://pypi.org/project/mind-mem/5.0.3/)",
    "See https://mindlang.dev/docs and https://star.ga/research for the specification.",
    "Use the `@mcp.tool` decorator and `@dataclass(frozen=True)` for the handler.",
    "Run the local server at http://localhost:8080 and http://127.0.0.1:8080/health.",
    "Read star.ga/research and pypi.org/project/mind-mem for the release.",
    "Acceptance: planted defects and negative cases; record unsupported/NOT_RUN explicitly.",
    "Contact: user@example.org for the security policy.",
    "Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.",
    "Based on recent research (verify claims, revision and artifact rights before reproduction).",
    "Acceptance: planted controls: an expired, a revoked and a cross-tenant reference are each refused.",
)


@pytest.mark.parametrize(("line", "origin"), _AGENT_FAULTS)
def test_agent_text_is_a_finding(line: str, origin: str) -> None:
    assert "agent-instruction-text" in _rules(line), origin


@pytest.mark.parametrize("line", _QUEUE_CODE_FAULTS)
def test_internal_queue_status_code_is_a_finding(line: str) -> None:
    rows = [f for f in gate.scan_lines([line]) if f.rule == "agent-instruction-text"]
    assert len(rows) == 1 and "internal queue status code" in rows[0].detail, line


@pytest.mark.parametrize(("line", "origin"), _LINK_FAULTS)
def test_outside_link_or_handle_is_a_finding(line: str, origin: str) -> None:
    assert "outside-link-or-handle" in _rules(line), origin


@pytest.mark.parametrize("line", _LEGIT)
def test_product_documentation_is_not_a_finding(line: str) -> None:
    assert _rules(line) == [], line


#: Rule B alone: rule 3 of the gate reports a source-repository URL whoever owns it, on purpose.
_OWN_ADDRESSES: tuple[str, ...] = (
    "The Go SDK module path is github.com/star-ga/mind-mem/sdk/go.",
    "Source: https://github.com/star-ga/mind-mem and https://pypi.org/project/mind-mem/.",
)
_THIRD_PARTY_ADDRESSES: tuple[str, ...] = (
    "See https://github.com/some-author/their-repo for the method.",
    "See github.com/some-author/their-repo for the method.",
    "See github.com/star-ga-fork/mind-mem for the method.",
    "See https://github.com/star-gazers/mind-mem for the method.",
)


@pytest.mark.parametrize("line", _OWN_ADDRESSES)
def test_own_public_address_is_not_an_outside_link(line: str) -> None:
    assert sys.modules["roadmap_public_text"].scan_public_text([line]) == [], line


@pytest.mark.parametrize("line", _THIRD_PARTY_ADDRESSES)
def test_third_party_address_stays_an_outside_link(line: str) -> None:
    rows = sys.modules["roadmap_public_text"].scan_public_text([line])
    assert [r[1] for r in rows] == ["outside-link-or-handle"], line


def test_handle_inside_a_fence_is_not_a_finding() -> None:
    assert _rules("```\n@some-author wrote this\n```") == []
    assert _rules("```\n```\n@some-author wrote this") == ["outside-link-or-handle"]


#: One fragment per pattern, caught by that pattern alone. A pattern with no
#: entry here, or an entry that its pattern no longer catches, turns this red.
_PATTERN_CONTROLS: dict[str, str] = {
    "an internal queue status code": "Status: BACKLOG / NOT_RUN.",
    "a local-CLI work instruction": "Local CLI: run it.",
    "a work-pass instruction": "Handled in the next implementation pass.",
    "queue wording": "This is queued work.",
    "a rule on what blocks work": "A missing fixture is not a blocker.",
    "an instruction not to refuse or skip": "Never skip this item.",
    "an instruction to inspect HEAD": "First inspect HEAD.",
    "task-picking wording": "Pick the earliest eligible item.",
    "an instruction to continue eligible work": "Then continue with the eligible items.",
    "an instruction to implement, test and commit": "Then implement/test it.",
    "an instruction to record blockers": "Record exact blockers.",
    "a note that tells a session not to refuse": "This is not a refusal.",
    "an internal process word": "The seat ruling is attached.",
    "a link to an outside service": "See https://boardrepo.com/ here.",
    "an outside host written without a scheme": "See boardrepo.com/docs here.",
    "an outside paper host": "The preprint is on ssrn.com today.",
}


def test_each_pattern_has_its_own_control() -> None:
    rules = sys.modules["roadmap_public_text"]
    whats = {w for _, w in (*rules.AGENT_TEXT_PATTERNS, *rules.OUTSIDE_LINK_PATTERNS)}
    assert whats == set(_PATTERN_CONTROLS)
    for what, fragment in _PATTERN_CONTROLS.items():
        rows = rules.scan_public_text([fragment])
        assert len(rows) == 1 and what in rows[0][2], what


def test_current_roadmap_has_no_agent_text_or_outside_link() -> None:
    """Pinned at 0: the count only goes down. The mutation below is the positive control."""
    text = ROADMAP.read_text(encoding="utf-8")
    assert _rules(text) == []
    faulty = text + "\n\nStatus: BACKLOG / NOT_RUN, actionable queued work. Local CLI: inspect HEAD and commit.\n"
    assert _rules(faulty) == ["agent-instruction-text"]
    assert _rules(text + "\n\nStatus: BACKLOG / NOT_RUN. Documentation only.\n") == ["agent-instruction-text"]
    assert _rules(text + "\nSee https://boardrepo.com/ for the idea.\n") == ["outside-link-or-handle"]


def test_cli_entry_point_refuses_agent_text(tmp_path: Path) -> None:
    clean = tmp_path / "clean.md"
    clean.write_text("## A topic (2026-12-01, Proposed)\n\nStatus: Proposed; implementation and validation pending.\n", encoding="utf-8")
    faulty = tmp_path / "faulty.md"
    faulty.write_text(clean.read_text(encoding="utf-8") + "On a local CLI roadmap pass, inspect HEAD and commit.\n", encoding="utf-8")

    def run(path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [sys.executable, str(SCRIPT), "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )

    assert run(clean).returncode == 0
    bad = run(faulty)
    assert bad.returncode == 1
    assert "agent-instruction-text" in bad.stdout


def test_a_cited_line_gets_one_finding_not_two() -> None:
    # the identifier is built from parts so this file holds no citation in clear text
    line = "Source: a paper, " + "ar" + "Xiv:" + "2610." + "15095 , https://example.org/abs/1 and @some-author."
    assert [f.rule for f in gate.scan_lines([line])] == ["prior-art-attribution"]

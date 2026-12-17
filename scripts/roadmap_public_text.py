# Copyright 2026 STARGA, Inc.
"""Public-text rules A and B of the roadmap gate (``check_roadmap_ticks.py``).

This repository is PUBLIC, and ``ROADMAP.md`` is a public product roadmap. It
holds the objectives, specifications, milestones and acceptance criteria of
the product. It does not hold instructions for our own development work, and
it does not link to outside sources.

* **Rule A, agent-instruction text.** Wording that tells a development agent
  or a work session what to do (inspect, implement, run, commit, continue),
  and internal process words (a ruling by a named review role, queue wording, the status code of
  our private work queue). A public status line states the product state: for
  example "Proposed; implementation and validation pending".
* **Rule B, outside links and handles.** A link to an outside service or an
  outside paper host, and an author handle. (An arXiv or DOI id, a paper
  repository URL, a source-repository URL and an author credit are rule 3 of
  ``check_roadmap_ticks.py``.)

Documentation of the product CLI for its users is not a finding: every phrase
below is anchored on instruction wording, never on a bare topic word such as
"CLI", "session", "prompt" or "queue", which the product documents.

Inline code spans and fenced code blocks are not scanned for rule B handles,
so a decorator such as ``@mcp.tool`` is not an author handle.
"""

from __future__ import annotations

import re

#: Rule A. ``(pattern, what it is)``. Observed verbatim in the faulty entries.
AGENT_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bBACK" r"LOG\s*/\s*NOT_" r"RUN\b", "an internal queue status code"),
    (r"\blocal\s+cli\s*(?::|roadmap|pass|execution|session)", "a local-CLI work instruction"),
    (r"\b(?:roadmap|implementation|work)\s+pass\b", "a work-pass instruction"),
    (r"\bactionable\s+(?:queued\s+)?work\b|\bqueued\s+(?:actionable\s+)?work\b", "queue wording"),
    (r"\bNOT_RUN\s+alone\b|\bnot\s+a\s+blocker\b|\bnever\s+blocks?\s+work\b", "a rule on what blocks work"),
    (r"\bnever\s+(?:refuse|skip)\b", "an instruction not to refuse or skip"),
    (r"\binspect\s+HEAD\b", "an instruction to inspect HEAD"),
    (r"\bearliest\s+eligible\b|\beligible\s+(?:independent\s+|owned\s+)?(?:native\s+)?tasks?\b", "task-picking wording"),
    (r"\bcontinue\b[^.;]{0,30}\beligible\b", "an instruction to continue eligible work"),
    (
        r"\bimplement/test\b|\bimplement,\s+run,\s+test\b|\brecord\s+evidence\s+and\s+commit\b",
        "an instruction to implement, test and commit",
    ),
    (r"\brecord\s+exact\s+(?:prerequisite|dependency|blockers?)\b", "an instruction to record blockers"),
    (r"\bnot\s+a\s+(?:refusal|prohibition)\b|\bpermanently\s+prohibited\b", "a note that tells a session not to refuse"),
    (
        r"\bseat\s+(?:ruling|check|verdict|review)\b|\b(?:architecture|architect|audit)\s+seat\b"
        r"|\bACCEPT\s*/\s*REJECT\s*/\s*CHANGE\b|\bfor\s+audit\s+by\b",
        "an internal process word",
    ),
)

#: Hosts that may be linked: our own, the package index and the local machine.
ALLOWED_HOST = r"(?:(?:[a-z0-9-]+\.)*(?:pypi\.org|star\.ga|mindlang\.dev)|localhost|127\.0\.0\.1)"

#: Our own public repositories (the organisation path only: another account on the same host stays a finding).
OWN_REPO = r"github\.com/star-ga(?:[/?#]|$)"

#: Rule B. ``(pattern, what it is)``.
OUTSIDE_LINK_PATTERNS: tuple[tuple[str, str], ...] = (
    (rf"https?://(?!{ALLOWED_HOST}(?:[/:?#]|$)|{OWN_REPO})[^\s)>\]\"'`]+", "a link to an outside service"),
    (
        rf"\b(?!{ALLOWED_HOST}\b|{OWN_REPO})[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|io|ai|dev|org|net|app|co)/[\w./-]+",
        "an outside host written without a scheme",
    ),
    (
        r"\b(?:ssrn\.com|biorxiv\.org|medrxiv\.org|paperswithcode\.com|alphaxiv\.org|huggingface\.co/papers|hf\.co/papers)\b",
        "an outside paper host",
    ),
)

_HANDLE = re.compile(r"(?<![\w`/.@-])@[A-Za-z][\w-]{2,38}\b")
_CODE_SPAN = re.compile(r"`[^`]*`")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_AGENT_RES = tuple((re.compile(p, re.IGNORECASE), w) for p, w in AGENT_TEXT_PATTERNS)
_LINK_RES = tuple((re.compile(p, re.IGNORECASE), w) for p, w in OUTSIDE_LINK_PATTERNS)

_ADVICE_A = "this repository is public: keep the requirement and acceptance, and drop the wording that instructs our own development work"
_ADVICE_B = 'say "Based on recent research (verify claims, revision and artifact rights before reproduction)."'


def scan_public_text(lines: list[str], cited: frozenset[int] | set[int] = frozenset()) -> list[tuple[int, str, str, str]]:
    """Apply rules A and B. Pure. Returns ``(line, rule, detail, text)`` rows.

    *cited* holds the line numbers that rule 3 already reported as a citation:
    rule B skips them, so a cited line gets one finding, not two.
    """
    rows: list[tuple[int, str, str, str]] = []
    fenced = False
    for offset, raw in enumerate(lines):
        if _FENCE.match(raw):
            fenced = not fenced
            continue
        for rule, patterns, advice in (
            ("agent-instruction-text", _AGENT_RES, _ADVICE_A),
            ("outside-link-or-handle", _LINK_RES, _ADVICE_B),
        ):
            hit = next((m for m in (p.search(raw) for p, _ in patterns) if m), None)
            if hit is None or (rule == "outside-link-or-handle" and offset + 1 in cited):
                continue
            what = next(w for p, w in patterns if p.search(raw))
            rows.append((offset + 1, rule, f'carries {what} ("{hit.group(0)}") -- {advice}', raw))
        handle = None if fenced or offset + 1 in cited else _HANDLE.search(_CODE_SPAN.sub("", raw))
        if handle is not None:
            rows.append((offset + 1, "outside-link-or-handle", f'carries an author handle ("{handle.group(0)}") -- {_ADVICE_B}', raw))
    return rows

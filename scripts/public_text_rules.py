# Copyright 2026 STARGA, Inc.
"""Line rules of the public-text gates (``scripts/public_text_gates.py``).

This repository is PUBLIC. Every tracked text file is public text. Each rule
below catches one class of fault that was found and corrected by hand, so the
class cannot come back: queue status codes, citation shapes that name an
outside source, wording about how our own work is organised, machine paths,
how a machine is obtained, and review-tool wording.

Each rule is anchored on a fault *phrase*, never on a bare topic word, so the
product documentation (the CLI, sessions, subscriptions of the product, the
word "lane" for a retrieval lane) is not a finding. A phrase that the rule
itself must spell is split inside the regex (``BACK[ _-]?LOG``,
``inspired\\s+by``), so this file never matches its own rules.

Rules that need a list of private names (gate G-2) and rules that need the
set of tracked files (gate G-3) live in ``public_text_gates.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: ``scope`` values: ``all`` = every scanned file, ``roadmap`` = ROADMAP.md and
#: the files whose name holds "roadmap", ``prose`` = markdown files only.
SCOPES = ("all", "roadmap", "prose")


@dataclass(frozen=True)
class Rule:
    rule_id: str
    gate: str
    pattern: re.Pattern[str]
    what: str
    scope: str = "all"


def _r(rule_id: str, gate: str, pattern: str, what: str, scope: str = "all", flags: int = re.IGNORECASE) -> Rule:
    assert scope in SCOPES, scope
    return Rule(rule_id, gate, re.compile(pattern, flags), what, scope)


#: Tokens that a synthetic fixture may use, so a gate test can hold a
#: citation-shaped string without naming a real source.
SYNTH_ARXIV = r"\d{4}\.0000\d"
SYNTH_ARXIV_OLD = r"0000\d{3}"
SYNTH_DOI = r"10\.0000/"
SYNTH_OWNERS = r"example-org|example-lab|org|acme|user|some-author|some-lab|star-gazers"
SYNTH_SURNAMES = r"Example|Sample|Placeholder"
SYNTH_PRODUCTS = r"SomeProduct|AnotherSystem|ExampleProduct"

_SANCTIONED_OBJECT = r"(?![^.\n]{0,60}?\b(?:recent\s+(?:research|work)|prior\s+work|the\s+literature)\b)"
_MODEL_FAMILY = r"(?:Claude|GPT|ChatGPT|Gemini|Grok|Mistral|DeepSeek|Qwen|Llama|Fable|Opus|Sonnet|Haiku|Codex|Copilot)"

RULES: tuple[Rule, ...] = (
    # G-1: the status code of a private work queue, in any spelling.
    _r("queue-code", "G-1", r"\bBACK[ _-]?LOG\b", "an internal queue status code", flags=0),
    _r(
        "queue-status-line",
        "G-1",
        r"^\s*(?:\*\*)?Status(?::\*\*|\*\*:|:)[^\n]*\bNOT[ _-]?RUN\b",
        "an internal queue status code in a Status line",
    ),
    # G-4: citation shapes. The synthetic forms are exempt; a real id is not.
    _r("citation-arxiv-id", "G-4", rf"arxiv\s*:?\s*(?!{SYNTH_ARXIV}\b)\d{{4}}\.\d{{4,5}}", "a non-synthetic arXiv identifier"),
    _r(
        "citation-arxiv-id-old",
        "G-4",
        rf"arxiv\s*:\s*[a-z-]+(?:\.[A-Z]{{2}})?/(?!{SYNTH_ARXIV_OLD}\b)\d{{7}}",
        "a non-synthetic pre-2007 arXiv identifier",
    ),
    _r("citation-arxiv-url", "G-4", rf"\barxiv\.org/(?!(?:abs|pdf|html)/{SYNTH_ARXIV}(?:v\d+)?\b)\S+", "a non-synthetic arXiv URL"),
    _r("citation-doi", "G-4", rf"\bdoi(?:\.org/|\s*:\s*)(?!{SYNTH_DOI})10\.\d{{4,}}", "a non-synthetic DOI"),
    _r(
        "citation-repo-url",
        "G-4",
        rf"(?<![\w.-])(?:github|gitlab|bitbucket)\.(?:com|org)/(?!star-ga\b|{SYNTH_OWNERS}\b)[\w.-]+/[\w.-]+",
        "an outside source-repository URL",
    ),
    _r(
        "citation-author-credit",
        "G-4",
        rf"\b(?!(?:{SYNTH_SURNAMES})\b)[A-Z][a-z]{{2,}}\s+et\s+al\.",
        "an author credit for an outside source",
        flags=0,
    ),
    _r(
        "attribution-phrase",
        "G-4",
        r"\b(?:inspired\s+by|adapted\s+from|ported\s+from)\b" + _SANCTIONED_OBJECT + rf"(?![^.\n]{{0,40}}\b(?:{SYNTH_PRODUCTS})\b)",
        "attribution of an idea to an outside source",
    ),
    _r("attribution-worth", "G-4", r"\bworth\s+(?:adopting|borrowing|stealing)\b", "wording that credits an outside design"),
    # G-5: provenance sentences and descriptions of a source by its role.
    _r(
        "provenance-sentence",
        "G-5",
        r"provenance\s+(?:lives\s+in\s+(?:governed|private|the\s+private)|recorded|is\s+kept\s+in\s+the\s+private)|recorded\s+privately|kept\s+privately|citation\s+is\s+recorded"
        r"|citation\s+recorded\s+privately|full\s+citation\s+is\s+recorded|no-public-attrib[u]tion|no-attribution\s+rule"
        r"|nothing\s+named\s+in\s+any\s+public|not\s+named\s+in\s+(?:this|any)\s+public|never\s+name\s+the\s+source"
        r"|source\s+is\s+never\s+named",
        "a sentence that says provenance is held privately",
    ),
    _r("prior-art-heading", "G-5", r"^#{1,6}\s.*\bprior\s+art\b", 'a heading that says "prior art"'),
    _r(
        "source-by-role",
        "G-5",
        r"\b(?:their\s+design|that\s+research|the\s+external\s+(?:tutorial|write-?up|article)|the\s+paper)\b",
        "a result or design given to an outside party by description",
    ),
    # G-6: wording about how our own work is organised.
    _r(
        "process-word",
        "G-6",
        r"\b(?:this|that|each|every|the\s+same)\s+lane\b|\blane\s+(?:brief|report|head|branch|tree)\b|\bplan\s+folder\b"
        r"|\bblind\s+(?:verifier|reviewer)s?\b|\bhand-?off\s+(?:note|file|brief|ticket)s?\b|\bscratchpad\s+(?:file|folder|note)s?\b"
        r"|\b(?:architecture|architect|audit)\s+seats?\b|\bseat\s+(?:ruling|check|verdict|review)\b"
        r"|\b(?:three|two|four|five|several|different|other)\s+(?:different\s+)?seats\b|\b\d+\s+agents?\s+(?:completed|finished|reported|reviewed)\b"
        r"|\b(?:fixed|found|landed|closed|measured)\s+(?:in|during)\s+this\s+session\b",
        "wording about how our own work is organised",
    ),
    _r(
        "status-token-line",
        "G-6",
        r"^\s*(?:DONE|DONE_WITH_CONCERNS|NEEDS_CONTEXT|BLOCKED|PASS_WITH_NOTES)\s*$",
        "a line that is only a work status token",
        flags=0,
    ),
    # G-7: machine paths and how a machine is obtained.
    _r(
        "machine-path-home",
        "G-7",
        r"(?<![\w.}$-])/home/(?!(?:user|you|username|name|alice|bob|runner|example|x)\b)[a-z][\w-]*/",
        "a path under a home directory of a real account",
    ),
    _r("machine-path-root", "G-7", r"(?<![\w.}$-])/ro" r"ot/[A-Za-z0-9_][\w.-]*", "a path under the root account"),
    _r(
        "machine-path-users",
        "G-7",
        r"(?<![\w.}$-])/Users/(?!(?:user|you|username|name|example)\b)[A-Za-z][\w-]*/",
        "a path under a user folder",
    ),
    _r("machine-path-data", "G-7", r"(?<![\w.}$-])/data/[a-z][\w-]*/", "a path on a data volume of a machine"),
    _r("machine-path-tmp", "G-7", r"(?<![\w.}$-])/tmp/[\w.-]+", "a temporary path in a roadmap", scope="roadmap"),
    _r(
        "machine-rental",
        "G-7",
        r"\b(?:rented|rental)\s+(?:GPU|machine|host|node|pod|instance)s?\b|\bGPU\s+rental\b|\brent(?:ed|ing)?\b[^.\n]{0,40}\b(?:GPU|H100|H200|A100)\b"
        r"|\boperator\s+approval\s+(?:before|to\s+(?:rent|spend|provision))\b|\$\s?\d[\d,.]*\s*(?:/|per\s+)(?:hr|hour)\b",
        "how a machine is obtained, or what it costs",
        scope="roadmap",
    ),
    # G-8: review tools and models named as helpers.
    _r(
        "helper-audited-by",
        "G-8",
        rf"\b(?:audited|reviewed|verified|written)\s+by\s+{_MODEL_FAMILY}\b",
        "a model family named as author or auditor",
    ),
    _r("helper-n-llm", "G-8", r"\b\d+-LLM\b", "a count of language models used as auditors"),
    _r("helper-generated-with", "G-8", r"\bgenerated\s+(?:with|by)\s+(?:\[?Claude|an?\s+LLM|AI\b)", "a generated-with line"),
    _r("helper-co-author", "G-8", r"^\s*Co-Authored" r"-By:", "a co-author trailer"),
)

#: Names that mark a tracked file name as assistant-specific (gate G-8).
ASSISTANT_NAME = re.compile(r"claude|codex|copilot|gemini|cursor|chatgpt|anthropic", re.IGNORECASE)


def in_scope(rule: Rule, path: str) -> bool:
    if rule.scope == "all":
        return True
    if rule.scope == "prose":
        return path.endswith(".md")
    return "roadmap" in path.lower()


def scan_lines(path: str, lines: list[str]) -> list[tuple[int, str, str, str]]:
    """Apply every in-scope rule. Pure. Returns ``(line, rule_id, what, text)`` rows."""
    rules = [r for r in RULES if in_scope(r, path)]
    return [(n, r.rule_id, r.what, line) for n, line in enumerate(lines, 1) for r in rules if r.pattern.search(line)]

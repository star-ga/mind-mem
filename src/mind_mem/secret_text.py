# Copyright 2026 STARGA, Inc.
"""The credential filter of captured text. Pure: no I/O, no clock, no configuration.

:func:`mind_mem.capture.append_signals` runs it on every signal, so no reader of a log or a transcript has to remember it.
The readers also run it on a whole message, before they cut a line or an excerpt out of it: half of a key has no shape.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

__all__ = ["privacy_filter", "scrubbed"]

_MARK = "[REDACTED]"
#: Where a key with a short prefix begins: behind no letter or digit ("task-..." is a word), or behind a written escape of a line end.
_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))"

#: Each pattern runs in linear time. One whose end can be far from its start also matches without that end: the group ``need``
#: is unset then and the text stays, so no later start reads the same characters again.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<private>[\s\S]*?(?:(?P<need></private>)|\Z)"),
    re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|\Z)"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),  # Anthropic API keys
    re.compile(r"xai-[A-Za-z0-9]{20,}"),  # xAI API keys
    re.compile(_START + r"sk-(?:proj-)?[A-Za-z0-9]{20,}"),  # generic secret-key prefix
    re.compile(_START + r"sk-[A-Za-z]+-(?=[A-Za-z_\-]*(?P<need>\d)?)[A-Za-z0-9_\-]{20,}"),  # the same with a named scope
    re.compile(r"pypi-[A-Za-z0-9_\-]{20,}"),  # PyPI macaroons
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),  # Google API key
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36,255}"),  # GitHub tokens
    re.compile(_START + r"github_pat_[A-Za-z0-9_]{36,255}"),  # GitHub fine-grained token
    re.compile(_START + r"hf_[A-Za-z0-9]{30,}"),  # model hub token
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),  # Slack tokens
    re.compile(_START + r"eyJ[A-Za-z0-9_\-]{10,}(?P<need>\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})?"),  # signed web token
    re.compile(r"(?<=://)[^\s:/@]{0,255}:[^\s/@]{1,255}(?=@)"),  # user and password of a URL
    # a password after its name: 8 or more signs with a letter and a digit, so that prose about passwords stays
    re.compile(r"(?i)(?P<keep>\b(?:password|passwd|pwd)[\"']?\s{0,4}[=:]\s{0,4})(?=\S{0,64}\d)(?=\S{0,64}[a-z])\S{8,}"),
)


def _marked(found: re.Match[str]) -> str:
    """The mark, and the line ends of what it replaces: the numbers of the lines after it stay."""
    groups = found.groupdict()
    if groups.get("need", "") is None:
        return found.group(0)
    return groups.get("keep", "") + _MARK + "\n" * found.group(0).count("\n")


def privacy_filter(text: str) -> str:
    """Redact common credentials + ``<private>`` blocks before persistence."""
    for pattern in _SECRET_PATTERNS if text else ():
        text = pattern.sub(_marked, text)
    return text


def scrubbed(value: Any) -> Any:
    """*value* with :func:`privacy_filter` on each string in it. Containers are new; the caller's stay as they are."""
    if isinstance(value, str):
        return privacy_filter(value)
    if isinstance(value, Mapping):
        return {key: scrubbed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrubbed(item) for item in value)
    return value

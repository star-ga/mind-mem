# Copyright 2026 STARGA, Inc.
"""The shapes of the credentials that this package looks for: one list for every filter.

:mod:`mind_mem.secret_text` marks them in captured text, and
:mod:`mind_mem.compliance.detectors` makes one detector of each, so a shape
that one of them knows is never unknown to the other. Pure data.

Each pattern runs in linear time. One whose end can be far from its start also
matches without that end: the group ``need`` is unset then and the text is no
credential, so no later start reads the same characters again. The group
``keep`` is the name in front of a value: it says what was there and stays.
"""

from __future__ import annotations

import re

#: Where a name or a key with a short prefix begins: behind no letter or digit ("task-..." is a word), or behind a character that
#: a program wrote as letters or digits: ``\n``, ``\x0a``, ``\u000a``, ``\012``, ``%0A`` and a colour of a terminal (``[1;32m``).
_START = (
    r"(?:(?<![A-Za-z0-9])|(?<=\\[abefnrtv])|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\u00[0-9A-Fa-f]{2})|(?<=\\[01][0-7]{2})"
    r"|(?<=%[0-9A-Fa-f]{2})|(?<=\[m)|(?<=[\[;]\dm)|(?<=[\[;]\d\dm))"
)
#: A quote and a space, plain or as JSON, a web address or a web page write them.
_QUOTE = r"(?:\\{0,3}[\"'`]|\\u00(?:22|27|60)|\\x2[27]|%(?:25)?2[27]|&quot;|&apos;|&#0?3[49];|&#x2[27];)"
_SPACE = r"(?:\s|\\[nrt]|\\u0020|%20|&nbsp;)"
#: What stands between a name and its value: ``NAME=``, ``name: ``, ``"name": "``, ``name => ``, ``name%3D``.
_IS = rf"{_QUOTE}?{_SPACE}{{0,4}}(?:[=:]{{1,2}}>?|\\u003[ADad]|\\x3[ADad]|%(?:25)?3[ADad]|&#(?:58|61);|&#x3[ADad];){_SPACE}{{0,4}}"
#: A token without a known prefix: 16 signs or more with a digit and a run of 12 letters and digits, so that a path, a
#: date and words joined by hyphens are none.
_RUN = r"[A-Za-z0-9_\-./+=~]"
_TOKEN = rf"(?![/~.])(?={_RUN}{{0,64}}\d)(?={_RUN}{{0,64}}[A-Za-z0-9+/]{{12}}){_RUN}{{16,}}"

SECRET_SHAPES: dict[str, re.Pattern[str]] = {
    "private_key_block": re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|\Z)"),
    "anthropic_api_key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "xai_api_key": re.compile(r"xai-[A-Za-z0-9]{20,}"),
    "plain_secret_key": re.compile(_START + r"sk-(?:proj-)?[A-Za-z0-9]{20,}"),
    "scoped_secret_key": re.compile(_START + r"sk-[A-Za-z]+-(?=[A-Za-z_\-]*(?P<need>\d)?)[A-Za-z0-9_\-]{20,}"),
    "pypi_token": re.compile(r"pypi-[A-Za-z0-9_\-]{20,}"),
    "aws_access_key_id": re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,255}"),
    "github_fine_grained_token": re.compile(_START + r"github_pat_[A-Za-z0-9_]{36,255}"),
    "gitlab_token": re.compile(_START + r"gl(?:pat|ptt|dt|rt|soat|agent)-[A-Za-z0-9_\-.]{20,}"),
    "npm_token": re.compile(_START + r"npm_[A-Za-z0-9]{36,}"),
    "model_hub_token": re.compile(_START + r"hf_[A-Za-z0-9]{30,}"),
    "slack_token": re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    "stripe_key": re.compile(_START + r"(?:[sr]k_(?:live|test)|whsec)_[A-Za-z0-9]{16,}"),
    "sendgrid_key": re.compile(_START + r"SG\.[A-Za-z0-9_\-]{16,64}\.[A-Za-z0-9_\-]{16,}"),
    "age_secret_key": re.compile(r"AGE-SECRET-KEY-1[0-9A-Z]{40,}"),
    "mind_mem_api_key": re.compile(_START + r"mmk_(?:live|test)_[0-9a-f]{32,}"),
    "signed_web_token": re.compile(_START + r"eyJ[A-Za-z0-9_\-]{10,}(?P<need>\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})?"),
    "url_credentials": re.compile(r"(?<=://)[^\s:/@]{0,255}:[^\s/@]{1,255}(?=@)"),
    "bearer_token": re.compile(r"(?i)(?P<keep>" + _START + rf"bearer(?:{_SPACE}|\+){{1,4}})" + _TOKEN),
    # a password after its name, also DB_PASSWORD: 8 signs or more with a letter and a digit, so that prose about passwords stays
    "password_value": re.compile(
        rf"(?i)(?P<keep>{_START}(?:password|passwd|passphrase|pwd){_IS})(?=\S{{0,64}}\d)(?=\S{{0,64}}[a-z])\S{{8,}}"
    ),
    "secret_value": re.compile(
        rf"(?i)(?P<keep>{_START}(?:secret|tokens?|api[_\-]?key|(?:secret[_\-]?)?access[_\-]?key|private[_\-]?key){_IS}{_QUOTE}?)"
        + _TOKEN
        + r"(?:[,|][^\s\"']*)?"  # a list of tokens is masked to its end
    ),
}

__all__ = ["SECRET_SHAPES"]

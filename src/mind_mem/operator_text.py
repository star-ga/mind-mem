# Copyright 2026 STARGA, Inc.
"""Text the CLI shows an operator: connection secrets removed, paths quoted for the running shell.

:func:`redact_dsn` is the one redactor of store connection strings. Each
report or receipt that can hold one (the ``mm doctor`` report, the
``mm migrate-store`` receipt) passes its text through it. It masks each
password value the way libpq reads it (``password`` and ``sslpassword``):

* a keyword value, in any case, with spaces around ``=``: quoted with
  backslash escapes (``'a\\'b c'``), or unquoted with backslash escapes
  (``a\\ b``). A space is an ASCII space, as in libpq;
* in a ``postgres://`` or ``postgresql://`` URL, the password of the user info
  and each query value whose percent-decoded key is a password key.

Each rule reads the original text and gives the spans to mask, and the union
of the spans is masked. So no rule can cut a value that another rule would
have masked whole. Where the end of a value is not certain (a URL password
that holds a space, a slash or an ``@``) the longer span is masked.

:func:`shell_quote` quotes an argument of a repair command for the shell of
the running platform: POSIX quoting, or the quoting of
``subprocess.list2cmdline`` on Windows. :func:`index_build_hint` is the
command line that rebuilds a recall index.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess  # nosec B404 — only list2cmdline (quoting of one string); no process is started
from collections.abc import Iterator
from urllib.parse import unquote

from .module_spawn import module_command

MASK = "***"
KNOWN_DSN = "<dsn>"
_PASSWORD_KEYS = frozenset({"password", "sslpassword"})
_FLAGS = re.IGNORECASE | re.ASCII | re.DOTALL
# libpq: a quoted value ends at an unescaped quote, an unquoted one at an unescaped space. An unclosed quote runs to the end.
_QUOTED = r"'(?:[^'\\]|\\.)*'?"
# The value is in a lookahead, so a key inside another key's value is found too.
_KEY_VALUE = re.compile(rf"\b(?:ssl)?password\s*=\s*(?=({_QUOTED}|(?:[^\s\\]|\\.)+))", _FLAGS)
_SCHEME = r"\bpostgres(?:ql)?://"
_USER_INFO = re.compile(rf"{_SCHEME}[^:@/]*:(?=([^/]*)@)", _FLAGS)
# A raw slash in the password: the part before the slash has no ``@`` and does not end in a port.
_USER_INFO_SLASH = re.compile(rf"{_SCHEME}(?![^/\s]*(?:@|:\d*/))[^:@/\s]*:(?=(\S*)@)", _FLAGS)
# libpq drops the spaces around a query value and refuses one inside it, but not a tab or a newline.
_QUERY_VALUE = re.compile(rf"[?&]([^=&?]*)= *(?=((?:{_QUOTED})?[^& ]*))", _FLAGS)
_WHOLE_URL_QUERY_VALUE = re.compile(r"[?&]([^=&?]*)= *(?=([^&]*))", _FLAGS)  # the text is one URL: a space does not end a value
_STARTS_WITH_URL = re.compile(_SCHEME, _FLAGS)


def _configured_dsns(workspace: str) -> list[str]:
    """The DSNs of the block-store section of *workspace* (primary and replicas), longest first."""
    from .storage import _block_store_section, _load_workspace_config

    section, _err = _block_store_section(_load_workspace_config(workspace, quiet=True))
    replicas = section.get("replicas")
    values = [section.get("dsn"), *(replicas if isinstance(replicas, list) else [])]
    return sorted((v for v in values if isinstance(v, str) and v.strip()), key=len, reverse=True)


def _password_spans(text: str) -> Iterator[tuple[int, int]]:
    """The (start, end) of each password value in *text*; spans can overlap."""
    for rule in (_KEY_VALUE, _USER_INFO, _USER_INFO_SLASH):
        for match in rule.finditer(text):
            yield match.span(1)
    query = _WHOLE_URL_QUERY_VALUE if _STARTS_WITH_URL.match(text) else _QUERY_VALUE
    for match in query.finditer(text):
        if unquote(match.group(1)).strip().lower() in _PASSWORD_KEYS:
            yield match.span(2)


def _redacted(text: str) -> str:
    parts: list[str] = []
    end = 0
    for start, stop in sorted(_password_spans(text)):
        if start > end:  # else it touches or overlaps the span before it
            parts += (text[end:start], MASK)
        end = max(end, stop)
    return "".join(parts) + text[end:]


def redact_dsn(text: str, workspace: str | None = None) -> str:
    """*text* with each connection-string password masked.

    With *workspace*, each DSN configured for its block store is first
    replaced whole by ``<dsn>``, and a password of such a DSN that stands
    alone in double quotes (libpq quotes a value it refuses) is masked.
    """
    for dsn in _configured_dsns(workspace) if workspace else ():
        text = text.replace(dsn, KNOWN_DSN)
        for start, stop in _password_spans(dsn):
            text = text.replace(f'"{dsn[start:stop]}"', f'"{MASK}"')
    return _redacted(text)


def shell_quote(arg: str) -> str:
    """*arg* quoted for the shell of the running platform (``cmd.exe`` on Windows, POSIX otherwise)."""
    return subprocess.list2cmdline([arg]) if os.name == "nt" else shlex.quote(arg)


def index_build_hint(workspace: str) -> str:
    """The command line that rebuilds the recall index of *workspace*, to paste in any folder.

    It is the argv of ``module_command``: the interpreter in use (``python3``
    on PATH can be one with no mind-mem), and ``-P``, so a ``mind_mem/`` in
    the folder where it is pasted is not imported.
    """
    argv = module_command("mind_mem.sqlite_index", "build", "--full", "--workspace", workspace).argv
    return " ".join(shell_quote(arg) for arg in argv)

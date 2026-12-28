# Copyright 2026 STARGA, Inc.
"""Text the CLI shows an operator: connection secrets removed, commands quoted for the running shell.

This module is the one redactor of connection strings. The ``mm doctor``
report and the log of the PostgreSQL connection pool (:func:`redact_pool_log`)
hold driver text and pass it through :func:`redact_dsn`. The ``mm
migrate-store`` receipt and the ``mind-mem-connect`` summary hold one DSN and
pass it through :func:`redact_one_dsn`. Both mask the value of each secret
option (``SECRET_KEYS``) the way libpq reads it:

* a keyword value, in any case, with spaces around ``=``: quoted with
  backslash escapes (``'a\\'b c'``), or unquoted with backslash escapes
  (``a\\ b``). A space is an ASCII space, as in libpq;
* in a URL of any scheme, the password of the user info and each query value
  whose percent-decoded key is a secret key.

Each rule reads the original text and gives the spans to mask, and the union
of the spans is masked. So no rule can cut a value that another rule would
have masked whole. Each rule reads a run of characters one time, so the work
grows with the length of the text, not with its square.

Where a value ends depends on what is known of the text:

* :func:`redact_one_dsn` gets one connection string and nothing else. A URL
  password goes up to the last ``@`` that can end it, also when it holds a
  space, a slash or both. A query value ends at the next parameter, so the
  names after it stay.
* :func:`redact_dsn` gets any text. There a space ends a URL password that
  holds a slash, because the ``@`` after it can belong to the next words. An
  unquoted ``password=`` value goes to the next space.

Neither knows a password that follows a raw slash in the user name
(``postgres://a/b:secret@h``): libpq reads that text as a database name.

A driver can also quote a piece of a configured DSN alone, with no key beside
it: see :func:`redact_dsn`.

:func:`shell_quote` quotes one argument for the shell of the running platform,
and :func:`command_hint` is a whole command line an operator can paste.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess  # nosec B404 — only list2cmdline (quoting of one string); no process is started
from collections.abc import Iterable, Iterator
from typing import Final
from urllib.parse import unquote

from .module_spawn import module_command

MASK = "***"
KNOWN_DSN = "<dsn>"
#: The connection options that hold a secret: the ones libpq hides, the two SCRAM keys, each of which stands for a password,
#: and the password of the client key in a Redis URL.
SECRET_KEYS: Final = frozenset({"password", "sslpassword", "ssl_password", "oauth_client_secret", "scram_client_key", "scram_server_key"})
#: More quote marks than this in a text and in a DSN: the pieces are not searched, the text between the marks goes.
MAX_QUOTE_MARKS: Final = 32
_FLAGS = re.IGNORECASE | re.ASCII | re.DOTALL
_KEYS = "|".join(sorted(SECRET_KEYS))
_KEY = re.compile(rf"\b(?:{_KEYS})\s*=\s*", _FLAGS)
_KEY_AFTER_URL = re.compile(rf"[^?&\s]\s+(?:{_KEYS})\s*=\s*", _FLAGS)  # a space ends a URL: the key is no part of it
# libpq: a quoted value ends at an unescaped quote, an unquoted one at an unescaped space. An unclosed quote runs to the end.
_QUOTED = re.compile(r"'(?:[^'\\]|\\.)*'?", _FLAGS)
_UNQUOTED = re.compile(r"(?:[^\s\\]|\\.)*", _FLAGS)
_SCHEME_END = r"[a-z0-9+.\-]://"  # any scheme; its last character is enough, so a long word is read one time
_USER_INFO = re.compile(rf"{_SCHEME_END}[^:@/]*:(?=([^/]*)@)", _FLAGS)
_USER = re.compile(rf"{_SCHEME_END}[^:@/\s]*:", _FLAGS)
# In one DSN a user name can hold an "@" (an address): redis-py splits the user info at the last "@" before the host.
_USER_OF_ONE_DSN = re.compile(rf"{_SCHEME_END}([^:/]*):", _FLAGS)
_HOST = r"(?:\[[^\]@/?]*\]|[^:,@/?\[\]]*)(?::[0-9]*)?"
_HOSTS_ONLY = re.compile(rf"{_HOST}(?:,{_HOST})*(?=[/?]|\Z)", _FLAGS)  # the whole of ``host:port,host``, to the path or the query
_NO_SPACE = re.compile(r"\S*", _FLAGS)
_NO_QUERY = re.compile(r"[^?\s]*", _FLAGS)
_ALL = re.compile(r".*", _FLAGS)  # the text is one DSN: a tab or a newline is a character of the password too
_ALL_NO_QUERY = re.compile(r"[^?]*", _FLAGS)
# libpq drops the spaces around a query value and refuses one inside it, but not a tab or a newline.
_QUERY_KEY = re.compile(r"[?&]([^=&?]*)= *", _FLAGS)
_QUERY_VALUE = re.compile(r"[^& ]*", _FLAGS)
_WHOLE_URL_QUERY_VALUE = re.compile(r"[^&]*", _FLAGS)  # the text is one URL: a space does not end a value
_OPTION = re.compile(r"[a-z_]+")  # each libpq option name; another word after a raw "&" is a part of the value
_STARTS_WITH_URL = re.compile(r"[a-z][a-z0-9+.\-]*://", _FLAGS)
_QUOTE_MARK = re.compile(r"[\"']")
_DROPPED_IN_A_URL: Final = {9: None, 10: None, 13: None}  # a URL parser drops a raw tab, LF and CR wherever they stand
_CMD_SPECIAL = re.compile(r"[&|<>^()%,;=]")

Span = tuple[int, int]


class _Run:
    """The end of the run of *pattern* that holds a position.

    Positions come in rising order, and each position inside a run has the
    end of that run, so a run is read one time however many keys it holds.
    """

    def __init__(self, pattern: re.Pattern[str], text: str) -> None:
        self._pattern = pattern
        self._text = text
        self._end = -1
        self._last_at = -1

    def end(self, start: int) -> int:
        if start > self._end:
            self._end = _end(self._pattern, self._text, start)
            self._last_at = self._text.rfind("@", start, self._end)
        return self._end

    def last_at(self, start: int) -> int:
        """The last ``@`` of the run (before *start*, or -1, when there is none in the rest of it)."""
        self.end(start)
        return self._last_at


def _end(pattern: re.Pattern[str], text: str, start: int) -> int:
    match = pattern.match(text, start)
    return match.end() if match else start


def _keyword_spans(text: str, key: re.Pattern[str] = _KEY) -> Iterator[Span]:
    unquoted = _Run(_UNQUOTED, text)
    for match in key.finditer(text):
        start = match.end()
        yield start, _end(_QUOTED, text, start) if text.startswith("'", start) else unquoted.end(start)


def _user_info_spans(text: str, one_dsn: bool) -> Iterator[Span]:
    if one_dsn:
        yield from _user_info_of_one_dsn(text)
        return
    for match in _USER_INFO.finditer(text):
        yield match.span(1)
    # A raw slash in the password. The text before the slash can also be a whole ``password@host`` or ``host:port``:
    # then an ``@`` of the query is not the end of a password, but one of the path is.
    yield from _slash_spans(text, _USER.finditer(text), _Run(_NO_SPACE, text), _Run(_NO_QUERY, text))


def _user_info_of_one_dsn(text: str) -> Iterator[Span]:
    """The same for a text that is one DSN. ``user@host:port`` with no password in it gives nothing."""
    users = [m for m in _USER_OF_ONE_DSN.finditer(text) if not _names_hosts_only(text, m)]
    for match in users:
        slash = text.find("/", match.end())
        yield match.end(), text.rfind("@", match.end(), slash if slash >= 0 else len(text))
    yield from _slash_spans(text, users, _Run(_ALL, text), _Run(_ALL_NO_QUERY, text))


def _names_hosts_only(text: str, user: re.Match[str]) -> bool:
    at = user.group(1).rfind("@")
    return at >= 0 and _HOSTS_ONLY.match(text, user.start(1) + at + 1) is not None


def _slash_spans(text: str, users: Iterable[re.Match[str]], anywhere: _Run, before_query: _Run) -> Iterator[Span]:
    for match in users:
        start = match.end()
        head = text[start : text.find("/", start)]
        whole = "?" not in head and ("@" in head or not head.rpartition(":")[2].strip("0123456789"))
        yield start, (before_query if whole else anywhere).last_at(start)


def _query_name(key: re.Match[str]) -> str:
    """The name that a driver reads: a URL parser drops a raw tab, CR and LF, and the escapes are decoded."""
    return unquote(key.group(1).translate(_DROPPED_IN_A_URL)).strip()


def _query_spans(text: str) -> Iterator[Span]:
    whole = _STARTS_WITH_URL.match(text) is not None
    value = _Run(_WHOLE_URL_QUERY_VALUE if whole else _QUERY_VALUE, text)
    for match in _QUERY_KEY.finditer(text):
        if _query_name(match).lower() in SECRET_KEYS:
            start = match.end()
            yield start, value.end(start if whole else _end(_QUOTED, text, start))


def _parameter_spans(url: str) -> Iterator[Span]:
    """The secret query values of *url*, a DSN that is one URL: each one ends at the ``&`` of the next parameter."""
    start = -1
    for match in _QUERY_KEY.finditer(url):
        key = _query_name(match)
        if start >= 0 and url[match.start()] == "&" and _OPTION.fullmatch(key):
            yield start, match.start()
            start = -1
        if start < 0 and key.lower() in SECRET_KEYS:
            start = match.end()
    if start >= 0:
        yield start, len(url)


def _secret_spans(text: str, *, one_dsn: bool = False) -> list[Span]:
    """The (start, end) of each secret value in *text*, no empty one; spans can overlap. With *one_dsn* the text is a DSN alone."""
    if one_dsn and _STARTS_WITH_URL.match(text):
        by_key = (*_keyword_spans(text, _KEY_AFTER_URL), *_parameter_spans(text))
    else:
        by_key = (*_keyword_spans(text), *_query_spans(text))
    return [(start, stop) for start, stop in (*by_key, *_user_info_spans(text, one_dsn)) if stop > start]


def _masked(text: str, spans: Iterable[Span]) -> str:
    parts: list[str] = []
    end = 0
    for start, stop in sorted(spans):
        if start > end:  # else it touches or overlaps the span before it
            parts += (text[end:start], MASK)
        end = max(end, stop)
    return "".join(parts) + text[end:]


def _configured_dsns(workspace: str) -> list[str]:
    """The DSNs of the block-store section of *workspace* (primary and replicas)."""
    from .storage import _block_store_section, _load_workspace_config

    section, _err = _block_store_section(_load_workspace_config(workspace, quiet=True))
    replicas = section.get("replicas")
    values = [section.get("dsn"), *(replicas if isinstance(replicas, list) else [])]
    return [v for v in values if isinstance(v, str)]


def _driver_accepts(dsn: str) -> bool:
    """True when libpq can parse *dsn* (parse only, no connection). With no driver to ask, False: more is masked."""
    try:
        from psycopg.conninfo import conninfo_to_dict

        conninfo_to_dict(dsn)
    except Exception:  # refused (ProgrammingError), or psycopg or libpq is absent (ImportError)
        return False
    return True


def _forms(dsn: str) -> list[str]:
    """*dsn* as a driver error can write a piece of it.

    libpq names a URL key decoded. psycopg writes a host with ``repr``, which
    escapes a single quote only when the host holds a double quote too. A URL
    parser quotes a piece with each raw tab, LF and CR gone.
    """
    whole = dict.fromkeys((dsn, dsn.translate(_DROPPED_IN_A_URL)))
    plain = [form for text in whole for form in (text, unquote(text))]
    escaped = [repr(form + "'\"")[1:-4] for form in plain]
    return [*plain, *escaped, *(form.replace("\\'", "'") for form in escaped)]


def _quote_marks(text: str) -> list[int]:
    return [m.start() for m in _QUOTE_MARK.finditer(text)]


def _pieces(text: str, marks: list[int], forms: list[str]) -> Iterator[tuple[int, str]]:
    """The (start, piece) of each text between two of the quote *marks* that is a part of one of *forms*."""
    for index, opening in enumerate(marks):
        start = opening + 1
        for at in range(index + 1, len(marks)):  # no copy of the rest: that alone would grow with the square
            closing = marks[at]
            if not any(text[start:closing] in form for form in forms):
                break  # a longer piece from this mark is no part either
            if closing > start:
                yield start, text[start:closing]


def _spans_of_piece(piece: str, form: str) -> list[Span]:
    """The secret part of *piece*, as spans in it: empty when *form* also holds the piece outside its secrets."""
    secrets = _secret_spans(form, one_dsn=True)
    if any(form[start:stop] == piece for start, stop in secrets):
        return [(0, len(piece))]
    found: list[Span] = []
    at = form.find(piece)
    while at >= 0:
        cut = [(max(at, start) - at, min(at + len(piece), stop) - at) for start, stop in secrets if start < at + len(piece) and stop > at]
        if not cut:
            return []
        found += cut
        at = form.find(piece, at + 1)
    return found


def _quoted_spans(text: str, dsn: str) -> Iterator[Span]:
    """The parts of *text* that quote a secret of *dsn* with no key beside it.

    A piece can hold as many marks as the DSN does, so the search is steep in
    the number of marks when both have many. Then all between them goes.
    """
    marks, forms = _quote_marks(text), _forms(dsn)
    if len(marks) > MAX_QUOTE_MARKS and any(len(_quote_marks(form)) > MAX_QUOTE_MARKS for form in forms):
        yield marks[0] + 1, marks[-1]
        return
    pieces = list(_pieces(text, marks, forms))
    accepted = bool(pieces) and _driver_accepts(dsn)
    # Each different piece is examined one time: a long text can repeat it, and the DSN holds only so many.
    secret = {
        piece: set(_spans_of_piece(piece, next(f for f in forms if piece in f))) if accepted else {(0, len(piece))}
        for piece in {piece for _start, piece in pieces}
    }
    for start, piece in pieces:
        for first, last in secret[piece]:
            yield start + first, start + last


def redact_one_dsn(dsn: str) -> str:
    """*dsn*, one connection string with no text around it, with each secret masked. The other names stay."""
    return _masked(dsn, _secret_spans(dsn, one_dsn=True))


def redact_dsn(text: str, workspace: str | None = None, *, dsns: Iterable[str] = ()) -> str:
    """*text* with each connection-string secret masked. For a DSN alone use :func:`redact_one_dsn`.

    The DSNs in *dsns*, and with *workspace* the ones configured for its block
    store, are known. Each one is first replaced whole by ``<dsn>``. Then a
    piece of it that stands in quotes with no key beside it is masked:

    * libpq refuses the DSN: each such piece. Where libpq stopped is not where
      the secret ends, so any piece can hold a part of it.
    * libpq accepts the DSN: a secret value, or the part of the piece that is
      inside one (a raw ``@`` in a password gives a host name that starts with
      the rest of the password). A host, port, user or database name stays.
    """
    configured = _configured_dsns(workspace) if workspace else []
    known = sorted({dsn for dsn in (*dsns, *configured) if dsn.strip()}, key=len, reverse=True)
    for dsn in known:
        text = text.replace(dsn, KNOWN_DSN)
    return _masked(text, [*_secret_spans(text), *(span for dsn in known for span in _quoted_spans(text, dsn))])


class _PoolLogRedactor(logging.Filter):
    """Masks the secrets of the known DSNs in each record; it drops no record."""

    def __init__(self) -> None:
        super().__init__()
        self.dsns: frozenset[str] = frozenset()

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_dsn(record.getMessage(), dsns=self.dsns)
        record.args = None
        return True


_pool_log_redactor = _PoolLogRedactor()


def redact_pool_log(dsn: str) -> None:
    """Mask the secrets of *dsn* in the log of ``psycopg_pool``, which prints the text of a driver error as it is.

    Call it before a pool is opened. The pool logs from its own threads, also
    after the caller has gone on, so the filter stays for the process.
    """
    _pool_log_redactor.dsns |= {dsn}
    logging.getLogger("psycopg.pool").addFilter(_pool_log_redactor)  # adding it again changes nothing


def shell_quote(arg: str) -> str:
    """*arg* quoted for the shell of the running platform (``cmd.exe`` on Windows, POSIX otherwise).

    For ``cmd.exe`` an argument with a space or a character it acts on goes in
    double quotes, where ``& | < > ^ ( )`` are plain. One character is not made
    safe: ``cmd.exe`` reads ``%name%`` as a variable inside double quotes too.
    :func:`command_hint` handles such a path.
    """
    if os.name != "nt":
        return shlex.quote(arg)
    quoted = subprocess.list2cmdline([arg])
    if quoted.startswith('"') or not _CMD_SPECIAL.search(arg):
        return quoted
    tail = arg[len(arg.rstrip("\\")) :]  # the backslashes before the closing quote are doubled, as list2cmdline does
    return f'"{quoted}{tail}"'


def command_hint(*argv: str) -> str:
    """The command line of *argv*, to paste in the shell of the running platform.

    On Windows an argument with a ``%`` cannot be pasted safely (see
    :func:`shell_quote`). The line then holds ``<path>`` in its place and says
    to type the path by hand.
    """
    by_hand = [arg for arg in argv if "%" in arg] if os.name == "nt" else []
    line = " ".join("<path>" if arg in by_hand else shell_quote(arg) for arg in argv)
    if not by_hand:
        return line
    return f"{line} (type <path> by hand, cmd.exe reads %name% in a pasted line as a variable: {', '.join(by_hand)})"


def index_build_hint(workspace: str) -> str:
    """The command line that rebuilds the recall index of *workspace*, to paste in any folder.

    It is the argv of ``module_command``: the interpreter in use (``python3``
    on PATH can be one with no mind-mem), and ``-P``, so a ``mind_mem/`` in
    the folder where it is pasted is not imported.
    """
    return command_hint(*module_command("mind_mem.sqlite_index", "build", "--full", "--workspace", workspace).argv)

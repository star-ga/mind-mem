# Copyright 2026 STARGA, Inc.
"""The one connection-string redactor, and the platform quoting of repair commands.

Each password form below is one libpq reads (``PQconninfoParse``), or one a
URL parser reads. Each case holds the marker ``MARKZ`` where the password is,
and asserts the exact text that comes out: the marker is gone and the rest of
the text stays. The same text goes through the two doors that print a
connection string: the ``mm doctor`` report and the ``mm migrate-store``
receipt. Both give the text of :func:`redact_dsn`.
"""

from __future__ import annotations

import json
import pathlib
import types
from typing import Any

import pytest
from _doctor_store import doctor, row, store_ws

from mind_mem import mm_cli, operator_text
from mind_mem.operator_text import redact_dsn, shell_quote

A_ID = "D-20260101-001"
MARK = "MARKZ"

# (id, the connection string with the password MARKZ, what the redactor gives)
FORMS = [
    ("keyword", f"host=h password={MARK} dbname=d", "host=h password=*** dbname=d"),
    ("keyword-upper-case", f"host=h PassWord={MARK} dbname=d", "host=h PassWord=*** dbname=d"),
    ("keyword-spaces-around-eq", f"host=h password = {MARK} dbname=d", "host=h password = *** dbname=d"),
    ("keyword-empty-then-space", f"password= {MARK} host=h", "password= *** host=h"),
    ("keyword-sslpassword", f"host=h sslpassword={MARK} dbname=d", "host=h sslpassword=*** dbname=d"),
    ("quoted-with-space", f"host=h password='a {MARK}' dbname=d", "host=h password=*** dbname=d"),
    ("quoted-escaped-quote", f"host=h password='a\\'b {MARK}' dbname=d", "host=h password=*** dbname=d"),
    ("quoted-escaped-backslash", f"host=h password='a\\\\{MARK}' dbname=d", "host=h password=*** dbname=d"),
    ("unquoted-backslash-space", f"host=h password=a\\ b{MARK} dbname=d", "host=h password=*** dbname=d"),
    ("quoted-backslash-newline", f"host=h password='a\\\nb {MARK}' dbname=d", "host=h password=*** dbname=d"),
    ("unquoted-backslash-newline", f"host=h password=a\\\n{MARK} dbname=d", "host=h password=*** dbname=d"),
    ("unquoted-no-break-space", f"host=h password=a\u00a0{MARK} dbname=d", "host=h password=*** dbname=d"),
    ("key-in-a-value", f"password=postgres://u@h/d?password='a {MARK}' dbname=d", "password=*** dbname=d"),
    ("url-userinfo", f"postgresql://u:{MARK}@h:5432/d", "postgresql://u:***@h:5432/d"),
    ("url-upper-scheme", f"POSTGRES://u:{MARK}@h/d", "POSTGRES://u:***@h/d"),
    ("url-userinfo-question", f"postgres://u:pa?{MARK}@h/d", "postgres://u:***@h/d"),
    ("url-userinfo-at", f"postgres://u:p@{MARK}@h/d", "postgres://u:***@h/d"),
    ("url-userinfo-space", f"postgres://u:a b{MARK}@h/d", "postgres://u:***@h/d"),
    ("url-userinfo-slash", f"postgres://u:pa/{MARK}@h/d", "postgres://u:***@h/d"),
    ("url-userinfo-slash-at", f"postgres://u:p/a@{MARK}@h/d", "postgres://u:***@h/d"),
    ("url-userinfo-at-in-query", f"postgres://u:{MARK}@h/d?application_name=a@b", "postgres://u:***@h/d?application_name=a@b"),
    ("url-userinfo-key", f"postgres://u:{MARK}-password=x@h", "postgres://u:***"),
    ("url-query", f"postgres://u@h/d?sslmode=off&password={MARK}", "postgres://u@h/d?sslmode=off&password=***"),
    ("url-query-encoded-key", f"postgres://u@h/d?Pass%77ord={MARK}&sslmode=off", "postgres://u@h/d?Pass%77ord=***&sslmode=off"),
    ("url-userinfo-and-encoded-key", f"postgres://u:longsecret@h/d?pass%77ord={MARK}", "postgres://u:***@h/d?pass%77ord=***"),
    ("url-question-in-user", f"postgres://u?x@h/d?pass%77ord={MARK}", "postgres://u?x@h/d?pass%77ord=***"),
    ("url-query-key-spaces", f"postgres://u@h/d?a=b& pass%77ord ={MARK}", "postgres://u@h/d?a=b& pass%77ord =***"),
    ("url-query-sslpassword", f"postgres://u@h/d?ssl%70assword={MARK}", "postgres://u@h/d?ssl%70assword=***"),
    ("url-query-tab", f"postgres://u@h/d?pass%77ord=a\tb{MARK}&sslmode=off", "postgres://u@h/d?pass%77ord=***&sslmode=off"),
    ("url-query-newline", f"postgres://u@h/d?password=a\n{MARK}", "postgres://u@h/d?password=***"),
    ("url-query-value-space", f"postgres://u@h/d?pass%77ord= {MARK}&sslmode=off", "postgres://u@h/d?pass%77ord= ***&sslmode=off"),
    ("url-query-quote-pair", f"postgres://u@h/d?pass%77ord=''{MARK}&sslmode=off", "postgres://u@h/d?pass%77ord=***&sslmode=off"),
    ("url-quoted-query", f"postgres://u@h/d?password='a b{MARK}'", "postgres://u@h/d?password=***"),
    ("url-quoted-query-encoded-key", f"postgres://u@h/d?pass%77ord='a b{MARK}'", "postgres://u@h/d?pass%77ord=***"),
]
# Kept as they are: no password in them.
NO_PASSWORD = [
    "",
    "postgresql://u@h:5432/d",
    "postgres://h:5432/d?sslmode=off",
    "postgres://h:5432/d?application_name=a@b",
    "postgres://h:1,g:2/d?application_name=a@b",
    "http://h:x@y",
    "postgres://h failed:a/b@c",
    "host=h user=u dbname=d",
    "db_password=x passwordless=y",
]
IDS = [f[0] for f in FORMS]


@pytest.mark.parametrize(("dsn", "expected"), [f[1:] for f in FORMS], ids=IDS)
def test_each_password_form_is_masked_and_the_rest_stays(dsn: str, expected: str) -> None:
    assert MARK in dsn  # control: the marker is in the input
    assert redact_dsn(f"bad {dsn} end") == f"bad {expected} end"


@pytest.mark.parametrize("text", NO_PASSWORD)
def test_a_string_with_no_password_is_kept(text: str) -> None:
    assert redact_dsn(text) == text


def test_an_unclosed_quote_is_masked_to_the_end() -> None:
    """libpq refuses the string; an error text that quotes it holds no part of the value."""
    assert redact_dsn(f"bad host=h password='a {MARK} dbname=d") == "bad host=h password=***"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"x postgres://u@h/d?password='a b{MARK}' y", "x postgres://u@h/d?password=*** y"),
        (f"postgres://h:1 password='a x@y {MARK}' end", "postgres://h:*** end"),
        (f"postgres://u:{MARK}@h/d and postgres://v:{MARK}@g/d", "postgres://u:***@h/d and postgres://v:***@g/d"),
        (f"x password='postgres://u:p@h/ {MARK}' y", "x password=*** y"),
        ("x postgres://u:p@h/d?password=&a=b y", "x postgres://u:***@h/d?password=*** y"),
    ],
    ids=["value-longer-than-the-url", "value-longer-than-the-user-info", "two-urls", "url-inside-a-value", "empty-query-value"],
)
def test_overlapping_values_leave_no_fragment(text: str, expected: str) -> None:
    """Two rules can see one value with two ends: the union of the two spans goes, once."""
    assert redact_dsn(text) == expected


@pytest.mark.parametrize("key", ["password", "pass%77ord"])
def test_a_space_does_not_end_a_query_value_when_the_text_is_one_url(key: str) -> None:
    assert redact_dsn(f"postgres://u@h/d?{key}=a b{MARK}") == f"postgres://u@h/d?{key}=***"
    assert redact_dsn(f"postgres://u@h/d?pass%77ord=a b{MARK}&sslmode=off") == "postgres://u@h/d?pass%77ord=***&sslmode=off"
    assert redact_dsn(f"see postgres://u@h/d?{key}={MARK} end") == f"see postgres://u@h/d?{key}=*** end"  # control: other text stays


def _store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, dsn: str, replicas: list[str] | None = None) -> tuple[str, Any]:
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")], dsn=dsn)
    if replicas is not None:
        cfg_path = pathlib.Path(ws) / "mind-mem.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["block_store"]["replicas"] = replicas
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return ws, store


def test_a_configured_dsn_goes_whole_and_first(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The longest configured DSN goes first, so a shorter one inside it leaves no part of it."""
    primary = "host=db.invalid port=1"
    replica = f"host=db.invalid port=1 password={MARK}"
    ws, _store_ = _store(tmp_path, monkeypatch, primary, [replica])
    assert redact_dsn(f"to {replica} and {primary} now", ws) == "to <dsn> and <dsn> now"
    assert redact_dsn(f"to {replica} now") == "to host=db.invalid port=1 password=*** now"  # no workspace: the rules only


@pytest.mark.parametrize("dsn", [f"postgres://u:a b{MARK}@h/d", f"postgres://u:{MARK}%zz@h/d"], ids=["space", "percent"])
def test_a_configured_password_that_the_driver_quotes_is_masked(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, dsn: str) -> None:
    """libpq names a value it refuses in double quotes, without the connection string around it."""
    secret = dsn.split(":")[-1].partition("@")[0]
    ws, _store_ = _store(tmp_path, monkeypatch, "host=db.invalid", [dsn])
    text = f'unexpected spaces found in "{secret}", use percent-encoded spaces'
    assert redact_dsn(text, ws) == 'unexpected spaces found in "***", use percent-encoded spaces'
    assert redact_dsn(text) == text  # control: with no workspace the value is not known


def _doctor_text(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], store: Any, text: str) -> tuple[str, str]:
    doctor(monkeypatch, capsys, "--rebuild-cache")
    store.fail = RuntimeError(text)
    _rc, report, out = doctor(monkeypatch, capsys)
    return report["parity_error"], out


def _receipt_dsn(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dsn: str) -> tuple[str, str]:
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["mm", "migrate-store", "--from", "markdown", "--to", "postgres", "--dsn", dsn, "--dry-run"])
    assert mm_cli.main() == 0
    out = capsys.readouterr().out
    return json.loads(out[out.index("{") : out.rindex("}") + 1])["dsn"], out


@pytest.mark.parametrize(("dsn", "expected"), [f[1:] for f in FORMS], ids=IDS)
def test_both_doors_print_the_text_of_the_one_redactor(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dsn: str, expected: str
) -> None:
    ws, store = _store(tmp_path, monkeypatch, "host=db.invalid port=1 dbname=none")
    error, out = _doctor_text(monkeypatch, capsys, store, f"bad {dsn} end")
    assert (error, MARK in out) == (f"RuntimeError: bad {expected} end", False)
    receipt, out = _receipt_dsn(monkeypatch, capsys, dsn)
    assert (receipt, MARK in out) == (expected, False)


PATH = "/srv/w s/it's"
WIN_PATH = "C:\\Users\\n\\w s"


def _on(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(operator_text, "os", types.SimpleNamespace(name=name))


def test_shell_quote_uses_the_quoting_of_the_running_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, "posix")
    assert (shell_quote(PATH), shell_quote("/srv/ws")) == ("'/srv/w s/it'\"'\"'s'", "/srv/ws")
    _on(monkeypatch, "nt")
    assert (shell_quote(WIN_PATH), shell_quote("C:\\ws")) == ('"C:\\Users\\n\\w s"', "C:\\ws")

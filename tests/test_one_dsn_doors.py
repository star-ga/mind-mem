# Copyright 2026 STARGA, Inc.
"""The two doors that print one connection string: ``mm migrate-store --dry-run`` and ``mind-mem-connect --dry-run``.

Each one holds a DSN with no text around it, so it reads the DSN to its end:
a raw space does not end a URL password, and a query value ends at the next
parameter. Each case runs both commands. No database is reached.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _status_forms import new_workspace

from mind_mem import federation_connect, mm_cli
from mind_mem.operator_text import redact_dsn

MARK = "MARKZ"
NAMES = ["host=db.invalid", "port=15", "user=usr", "dbname=dbn"]


def _query(place: int, secret: str) -> str:
    return "postgresql:///data?" + "&".join([*NAMES[:place], f"password={secret}", *NAMES[place:]])


# (id, the DSN, what each door prints)
FORMS = [
    ("sqlalchemy", f"postgresql+psycopg://u:{MARK}@h:1/d", "postgresql+psycopg://u:***@h:1/d"),
    ("asyncpg", f"postgresql+asyncpg://u:{MARK}@h:1/d", "postgresql+asyncpg://u:***@h:1/d"),
    ("redis-sentinel", f"redis+sentinel://:{MARK}@h:1/0", "redis+sentinel://:***@h:1/0"),
    ("mysql", f"mysql://u:{MARK}@h/d", "mysql://u:***@h/d"),
    ("https", f"https://u:{MARK}@h/d", "https://u:***@h/d"),
    ("unknown-scheme", f"x-9.y+z://u:{MARK}@h/d", "x-9.y+z://u:***@h/d"),
    *[(f"scheme-that-ends-in-{end}", f"x{end}://u:{MARK}@h/d", f"x{end}://u:***@h/d") for end in "3+.-"],
    ("unknown-scheme-query", f"x-9.y+z://h/d?password={MARK}&user=u", "x-9.y+z://h/d?password=***&user=u"),
    ("space-and-slash", f"postgres://u:a b/{MARK}@h/d", "postgres://u:***@h/d"),
    ("slash-and-space", f"postgres://u:a/b {MARK}@h/d", "postgres://u:***@h/d"),
    # redis-py splits the user info at the last "@" before the host, so the user name can be an address.
    ("address-as-the-user-name", f"redis://me@corp.example:{MARK}@h/0", "redis://me@corp.example:***@h/0"),
    ("address-as-the-user-name-and-slash", f"redis://me@corp.example:a/{MARK}@h/0", "redis://me@corp.example:***@h/0"),
    ("address-as-the-user-name-no-path", f"redis://me@corp:{MARK}@h.invalid:6379", "redis://me@corp:***@h.invalid:6379"),
    ("raw-tab-in-a-query-key", f"rediss://h/0?ssl_pass\tword={MARK}&db=1", "rediss://h/0?ssl_pass\tword=***&db=1"),
    ("raw-return-in-a-query-key", f"redis://h/0?pass\rword={MARK}", "redis://h/0?pass\rword=***"),
    ("raw-newline-in-a-query-key", f"redis://h/0?pass\nword={MARK}", "redis://h/0?pass\nword=***"),
    # No password: each name stays, also with an "@" in the path or the query.
    *[
        (f"no-password-{n}", dsn, dsn)
        for n, dsn in enumerate(
            (
                "postgresql://u@h.invalid:5432?application_name=a@b",
                "postgresql://u@h1.invalid:1,h2.invalid/x@y",
                "postgresql://u@h1.invalid:1,h2.invalid/d?application_name=a@b",
                "postgresql://u@[::1]/x@y",
                "postgresql://u@[::1]:5432,[::2]/x@y",
                "redis://u@h.invalid:6379?client_name=a@b",
                "redis://a@b@h.invalid:6379/x@y",
            )
        )
    ],
    ("user-host-and-port", "postgres://u@h:5432/x@y", "postgres://u@h:5432/x@y"),
    ("user-and-two-hosts", "postgres://u@h1:1,h2:2/x@y?application_name=a@b", "postgres://u@h1:1,h2:2/x@y?application_name=a@b"),
    ("redis-client-key-password", f"rediss://h/0?ssl_password={MARK}&db=1", "rediss://h/0?ssl_password=***&db=1"),
    ("space-in-the-user-name", f"postgres://u v:a/{MARK}@h/d", "postgres://u v:***@h/d"),
    ("space-and-slash-with-a-query", f"postgres://u:a b/{MARK}@h/d?user=x", "postgres://u:***@h/d?user=x"),
    *[(f"password-at-{place}", _query(place, MARK), _query(place, "***")) for place in range(5)],
    ("two-secrets", f"postgres://h/d?password={MARK}&sslpassword={MARK}&user=u", "postgres://h/d?password=***&sslpassword=***&user=u"),
    ("encoded-next-name", f"postgres://h/d?password={MARK}&us%65r=u", "postgres://h/d?password=***&us%65r=u"),
    ("name-with-an-underscore", f"postgres://h/d?password={MARK}&ssl_max=u", "postgres://h/d?password=***&ssl_max=u"),
    ("question-mark", f"postgres://h/d?password=a?{MARK}&user=u", "postgres://h/d?password=***&user=u"),
    ("question-mark-and-name", f"postgres://h/d?password=a?user={MARK}&user=u", "postgres://h/d?password=***&user=u"),
    # A raw "&" in a password: libpq refuses the DSN. What follows is no parameter, so it is a part of the value.
    ("raw-ampersand", f"postgres://h/d?password=a&{MARK}", "postgres://h/d?password=***"),
    ("raw-ampersand-then-name", f"postgres://h/d?password=a&{MARK}&user=u", "postgres://h/d?password=***&user=u"),
    ("raw-ampersand-and-equals", f"postgres://h/d?password=a&{MARK}%5a=b", "postgres://h/d?password=***"),
    ("raw-ampersand-and-name-with-capitals", f"postgres://h/d?password=a&user{MARK}=b", "postgres://h/d?password=***"),
    ("raw-ampersand-and-secret", f"postgres://h/d?password=a&PassWord={MARK}&user=u", "postgres://h/d?password=***&user=u"),
    # A key after a space is not inside the URL.
    ("key-after-the-url", f"postgres://u@h/d password={MARK}", "postgres://u@h/d password=***"),
    ("key-after-a-query", f"postgres://u@h/d?a=b password='x {MARK}'", "postgres://u@h/d?a=b password=***"),
    ("space-before-a-query-key", f"postgres://h/d?a=b& password ={MARK}&user=u", "postgres://h/d?a=b& password =***&user=u"),
    ("space-before-the-first-key", f"postgres://h/d? password ={MARK}&user=u", "postgres://h/d? password =***&user=u"),
    ("keyword-form", f"host=h password='a {MARK}' user=u", "host=h password=*** user=u"),
    ("no-secret", "postgres://u@h/d?application_name=a@b", "postgres://u@h/d?application_name=a@b"),
]


def _receipt(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dsn: str) -> tuple[str, str]:
    monkeypatch.setattr("sys.argv", ["mm", "migrate-store", "--from", "markdown", "--to", "postgres", "--dsn", dsn, "--dry-run"])
    assert mm_cli.main() == 0
    return _printed(capsys)


def _summary(capsys: pytest.CaptureFixture[str], ws: str, dsn: str) -> tuple[str, str]:
    """The DSN stands in the config that the command reads, so a scheme that the command refuses to write is shown too."""
    with open(f"{ws}/mind-mem.json", "w", encoding="utf-8") as handle:
        json.dump({"block_store": {"backend": "postgres", "dsn": dsn}}, handle)
    assert federation_connect.main(["--workspace", ws, "--redis-url", "redis://h.invalid/0", "--dry-run"]) == 0
    return _printed(capsys)


def _printed(capsys: pytest.CaptureFixture[str]) -> tuple[str, str]:
    captured = capsys.readouterr()
    return json.loads(captured.out[: captured.out.rindex("}") + 1])["dsn"], captured.out + captured.err


@pytest.mark.parametrize(("dsn", "expected"), [f[1:] for f in FORMS], ids=[f[0] for f in FORMS])
def test_both_doors_print_the_dsn_with_only_the_secret_masked(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dsn: str, expected: str
) -> None:
    ws = new_workspace(tmp_path / "ws", {})
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.delenv("MIND_MEM_DSN", raising=False)
    capsys.readouterr()
    for shown, out in (_receipt(monkeypatch, capsys, dsn), _summary(capsys, ws, dsn)):
        assert (shown, MARK in out) == (expected, False)


@pytest.mark.parametrize("dsn", [f"postgresql://u:{MARK}@[h/d", f"postgresql://?password={MARK}"], ids=["open-bracket", "no-host"])
def test_a_configured_url_that_cannot_be_parsed_is_withheld_whole(tmp_path: Any, capsys: pytest.CaptureFixture[str], dsn: str) -> None:
    ws = new_workspace(tmp_path / "ws", {})
    capsys.readouterr()
    shown, out = _summary(capsys, ws, dsn)
    assert (shown, MARK in out) == ("<unparseable url>", False)


def test_the_recall_cache_logs_no_password_when_redis_cannot_start(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import recall_cache

    url, logged = f"redis://me@corp.example:{MARK}@h/0", []

    def refuse(given: str) -> None:
        raise ValueError(f"cannot use {given}")

    monkeypatch.setattr(recall_cache, "_RedisCache", refuse)
    monkeypatch.setattr(recall_cache.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(recall_cache._log, "warning", lambda event, **fields: logged.append((event, fields)))
    assert recall_cache.RecallCache(url).backend_label == "lru"
    assert logged == [("redis_init_failed", {"url": "redis://me@corp.example:***@h/0", "error": "cannot use <dsn>"})]


@pytest.mark.parametrize("dropped", ["\t", "\n", "\r"], ids=["tab", "newline", "return"])
def test_a_piece_that_a_url_parser_quotes_without_a_dropped_character_is_masked(dropped: str) -> None:
    dsn = f"redis://u:MAR{dropped}KZ/x@h.invalid/0"
    shown = redact_dsn(f"Port could not be cast to integer value as '{MARK}'", dsns=[dsn])
    assert shown == "Port could not be cast to integer value as '***'"
    assert redact_dsn(f"cannot use redis://h/0?pass{dropped}word={MARK}") == f"cannot use redis://h/0?pass{dropped}word=***"

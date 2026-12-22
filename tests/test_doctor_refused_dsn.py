# Copyright 2026 STARGA, Inc.
"""No secret of a configured DSN is printed: not in the report, not on stderr.

libpq is the real one. Each refused DSN stops at the parser and each accepted
one names a host under ``.invalid``, so no server is reached and no DSN of a
server is read. The PostgreSQL job of the CI selects this file by the name
MIND_MEM_TEST_PG_DSN, because only that job installs the driver.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

psycopg = pytest.importorskip("psycopg")
psycopg_pool = pytest.importorskip("psycopg_pool")

from _doctor_store import doctor  # noqa: E402
from _pg_recorder import configure, record  # noqa: E402
from _status_forms import new_workspace  # noqa: E402

from mind_mem import block_store_postgres  # noqa: E402
from mind_mem.module_spawn import child_env  # noqa: E402
from mind_mem.operator_text import redact_dsn  # noqa: E402

MARK = "MARKZ"
REFUSED = {
    "user-info-percent": f"postgres://u:{MARK}%zz@db.invalid:1/d",
    "query-percent": f"postgres://u@db.invalid:1/d?password={MARK}%zz",
    "query-leading-space-percent": f"postgres://u@db.invalid:1/d?password= {MARK}%zz",
    "query-leading-space-inner-space": f"postgres://u@db.invalid:1/d?password= a {MARK}",
    "query-inner-space": f"postgres://u@db.invalid:1/d?password=a {MARK}",
    "query-trailing-space-percent": f"postgres://u@db.invalid:1/d?password={MARK}%zz &sslmode=disable",
    "keyword-unquoted-space": f"host=db.invalid port=1 password=a {MARK} dbname=d",
    "query-raw-ampersand": f"postgres://u@db.invalid:1/d?password=a&{MARK}",
    "query-raw-ampersand-encoded": f"postgres://u@db.invalid:1/d?password=a&{MARK[:-1]}%5a=b",
    "keyword-quote-in-the-rest": f'host=db.invalid port=1 password=a x"{MARK} dbname=d',
}
# (DSN that libpq accepts, the driver error it gives, what is shown)
ACCEPTED = {
    "host": (f"postgres://u:{MARK}@db.invalid:1/d", "failed to resolve host 'db.invalid': x", "failed to resolve host 'db.invalid': x"),
    "libpq-host": (
        f"host=db.invalid password={MARK}",
        'could not translate host name "db.invalid" to address: x',
        'could not translate host name "db.invalid" to address: x',
    ),
    "user-and-database": (
        f"postgres://u:{MARK}@db.invalid:1/d",
        'user "u" at port "1" of database "d"',
        'user "u" at port "1" of database "d"',
    ),
    "password-alone": (f"postgres://u:{MARK}@db.invalid/d", f'bad value "{MARK}"', 'bad value "***"'),
    "at-sign-in-password": (f"postgres://u:pa@{MARK}@db.invalid:1/d", f"host '{MARK}@db.invalid': x", "host '***@db.invalid': x"),
    "colon-and-slash-in-password": (f"postgres://u:pa:{MARK}/x@db.invalid/d", f'invalid port "pa:{MARK}"', 'invalid port "***"'),
    "encoded-at-sign": (f"postgres://u:pa@{MARK}%20b@db.invalid/d", f"host '{MARK} b@db.invalid': x", "host '***@db.invalid': x"),
    "backslash-in-repr": (f"postgres://u:pa@{MARK}\\b@db.invalid/d", f"host '{MARK}\\\\b@db.invalid': x", "host '***@db.invalid': x"),
    "tab-and-slash-in-password": (
        f"postgres://u:a\t/{MARK}@db.invalid/d",
        f'database "{MARK}@db.invalid/d"',
        'database "***@db.invalid/d"',
    ),
    "digits-slash-and-tab-in-password": (
        f"postgres://u:5/\t{MARK}@db.invalid/d",
        f'database "\t{MARK}@db.invalid/d"',
        'database "***@db.invalid/d"',
    ),
    "question-at-slash-in-password": (f"postgres://u:?@{MARK}/x@db.invalid/d", f'host "{MARK}"', 'host "***"'),
    "single-quote-in-repr": (f"postgres://u:'\"@\\{MARK}'@db.invalid/d", f'host "\\\\{MARK}\'@db.invalid": x', 'host "***@db.invalid": x'),
    "both-quotes-in-repr": (f"postgres://u:a@\"{MARK}'@db.invalid/d", f"host '\"{MARK}\\'@db.invalid': x", "host '***@db.invalid': x"),
    "port-in-password": (f"postgres://u:15{MARK}@db.invalid:15/d", 'port "15"', 'port "15"'),
    "encoded-at-sign-in-query": (f"postgres://u:{MARK}@db.invalid?application_name=a%40b", 'host "db.invalid"', 'host "db.invalid"'),
    "piece-that-starts-before-the-password": (f"postgres://u:{MARK}@h/d", f'bad "u:{MARK}@h"', 'bad "u:***@h"'),
    "user-in-password": (f"postgres://doc:doc{MARK}@db.invalid/d", 'user "doc"', 'user "doc"'),
}


def _refused(dsn: str) -> str:
    """The text of libpq for a DSN it refuses."""
    with pytest.raises(psycopg.ProgrammingError) as caught:
        psycopg.conninfo.conninfo_to_dict(dsn)
    return str(caught.value)


@pytest.mark.parametrize("dsn", REFUSED.values(), ids=REFUSED)
def test_the_error_of_a_refused_dsn_shows_no_piece_of_it(dsn: str) -> None:
    text = _refused(dsn)
    assert MARK in text  # control: libpq quotes the marker
    shown = redact_dsn(text, dsns=[dsn])
    assert MARK not in shown and '"***"' in shown, shown


@pytest.mark.parametrize("dsn", REFUSED.values(), ids=REFUSED)
def test_the_doctor_prints_no_secret_of_a_refused_dsn(tmp_path: Any, dsn: str) -> None:
    """The CLI in its own process, both calls, both streams."""
    ws = new_workspace(tmp_path / "ws", {}, backend="sqlite")
    configure(ws, dsn)
    for flags in ([], ["--rebuild-cache"]):
        done = subprocess.run(
            [sys.executable, "-P", "-m", "mind_mem.mm_cli", "doctor", *flags],
            env={**child_env(), "MIND_MEM_WORKSPACE": ws, "MIND_MEM_PG_POOL_TIMEOUT": "0.5"},
            cwd=ws,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=100,
        )
        report = json.loads(done.stdout)
        assert (done.returncode, report["block_store_health"]["ok"]) == (1, False), done.stdout
        assert "***" in report["block_store_health"]["error"], report  # control: the error text is there
        assert report["parity"].startswith("skipped: "), report
        assert (MARK in done.stdout, MARK in done.stderr) == (False, False), done.stdout + done.stderr
        assert "pool" not in done.stderr, done.stderr  # no pool is opened


@pytest.mark.parametrize(("dsn", "text", "shown"), ACCEPTED.values(), ids=ACCEPTED)
def test_the_error_of_an_accepted_dsn_keeps_the_names_and_loses_the_secret(dsn: str, text: str, shown: str) -> None:
    psycopg.conninfo.conninfo_to_dict(dsn)  # control: libpq accepts it
    assert redact_dsn(text, dsns=[dsn]) == shown


def test_an_empty_text_in_quotes_is_no_piece_of_a_refused_dsn() -> None:
    dsn = REFUSED["query-percent"]
    assert redact_dsn('option "" is empty', dsns=[dsn]) == 'option "" is empty'
    assert redact_dsn('option "d" is empty', dsns=[dsn]) == 'option "***" is empty'  # control


def test_the_driver_is_asked_only_about_a_quoted_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    parse = psycopg.conninfo.conninfo_to_dict
    monkeypatch.setattr(psycopg.conninfo, "conninfo_to_dict", lambda dsn, **kw: asked.append(dsn) or parse(dsn, **kw))
    dsn = "host=db.invalid"
    assert redact_dsn('no piece here, "nor here"', dsns=[dsn]) == 'no piece here, "nor here"'
    assert asked == []
    assert redact_dsn('name "db.invalid"', dsns=[dsn]) == 'name "db.invalid"'
    assert asked == [dsn]


NAMES = ["host=db.invalid", "port=15", "user=usr", "dbname=dbn"]
NAMES_TEXT = 'failed to resolve host \'db.invalid\' port "15" user "usr" database "dbn" password "{}"'


@pytest.mark.parametrize("place", range(5))
def test_the_names_of_an_accepted_dsn_stay_wherever_the_password_stands(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, place: int
) -> None:
    """The password is before, between or after the names in the query. The doctor and the pool log both name what failed."""
    dsn = "postgresql:///?" + "&".join([*NAMES[:place], f"password={MARK}", *NAMES[place:]])
    assert psycopg.conninfo.conninfo_to_dict(dsn)["password"] == MARK  # control: libpq accepts it

    def down(*_a: Any, **_kw: Any) -> Any:
        raise psycopg.OperationalError(NAMES_TEXT.format(MARK))

    ws = new_workspace(tmp_path / "ws", {}, backend="sqlite")
    configure(ws, dsn)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setattr(psycopg, "connect", down)
    _rc, report, out = doctor(monkeypatch, capsys)
    assert (report["block_store_health"]["error"], MARK in out) == (NAMES_TEXT.format("***"), False)

    monkeypatch.setenv("MIND_MEM_PG_POOL_TIMEOUT", "0.5")
    monkeypatch.setattr(block_store_postgres, "_pool_registry", {})
    monkeypatch.setattr(psycopg.Connection, "connect", down)
    store = block_store_postgres.PostgresBlockStore(dsn)
    try:
        with caplog.at_level(logging.WARNING, logger="psycopg.pool"), pytest.raises(block_store_postgres.BlockStoreError):
            store.get_all()
    finally:
        store._get_pool().close()
    lines = [r.getMessage() for r in caplog.records if r.name == "psycopg.pool"]
    assert any(NAMES_TEXT.format("***") in line for line in lines), lines
    assert MARK not in caplog.text


def test_the_pool_log_shows_no_secret(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Any other command opens the pool, whose own threads log the driver error."""
    monkeypatch.setenv("MIND_MEM_PG_POOL_TIMEOUT", "1")
    monkeypatch.setattr(block_store_postgres, "_pool_registry", {})
    store = block_store_postgres.PostgresBlockStore(REFUSED["query-raw-ampersand"])
    try:
        with caplog.at_level(logging.WARNING, logger="psycopg.pool"), pytest.raises(block_store_postgres.BlockStoreError):
            store.get_all()
    finally:
        store._get_pool().close()
    lines = [r.getMessage() for r in caplog.records if r.name == "psycopg.pool"]
    assert any("missing key/value separator" in line and '"***"' in line for line in lines), lines
    assert MARK not in caplog.text


def test_the_pool_log_of_a_replicated_store_shows_the_secret_of_no_dsn(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """The replica fails after the pool of the primary is open, so its record is written when a newer DSN is known."""
    primary, replica = (f"postgres://u:{MARK}{n}%zz@db{n}.invalid:1/d" for n in (1, 2))
    ws = new_workspace(tmp_path / "ws", {}, backend="sqlite")
    configure(ws, primary, replicas=[replica])
    record(monkeypatch, [])  # the ping is answered
    monkeypatch.setattr(block_store_postgres, "_psycopg_pool", psycopg_pool.ConnectionPool)  # the pools are the real ones
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_PG_POOL_TIMEOUT", "0.5")
    primary_is_open = threading.Event()

    def down(dsn: str, **_kw: Any) -> Any:
        if dsn == replica:
            primary_is_open.wait(20)
        else:
            primary_is_open.set()
        raise psycopg.OperationalError(f'invalid token: "{dsn[13:22]}"')

    monkeypatch.setattr(psycopg.Connection, "connect", down)

    def pools_that_logged() -> set[str]:
        return {r.getMessage().split("'")[1] for r in caplog.records if r.name == "psycopg.pool"}

    try:
        with caplog.at_level(logging.WARNING, logger="psycopg.pool"):
            _rc, report, out = doctor(monkeypatch, capsys)
            deadline = time.monotonic() + 20
            while len(pools_that_logged()) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
    finally:
        for pool in list(block_store_postgres._pool_registry.values()):
            pool.close()
    assert report["block_store_health"]["ok"] is True and "parity_error" in report, report  # control: the read was tried
    assert len(pools_that_logged()) == 2, caplog.text  # control: both pools logged their error
    assert '"***"' in caplog.text and MARK not in caplog.text + out


def test_with_no_driver_to_ask_more_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    dsn = f"host=db.invalid password={MARK}"
    assert redact_dsn('name "db.invalid"', dsns=[dsn]) == 'name "db.invalid"'  # control: libpq accepts the DSN
    monkeypatch.setitem(sys.modules, "psycopg.conninfo", None)
    assert redact_dsn('name "db.invalid"', dsns=[dsn]) == 'name "***"'

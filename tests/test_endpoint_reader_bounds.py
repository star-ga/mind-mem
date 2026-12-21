# Copyright 2026 STARGA, Inc.
"""Boundary controls for the bounded GET reader of the endpoint importers.

Each bound is checked at its floor (0 refused, 1 accepted), at its top (top
accepted, top + 1 refused) and against non-integers. The per-response and the
cumulative byte bounds are checked with a body exactly at the bound (read) and
one byte over it (refused), through a loopback server. The timeout is
checked at its floor (0 refused), at its top (300 accepted; the next float
above 300, 300.1, 300.5 and 301 refused) and against booleans and non-numbers.
A server that answers after 3 s is refused at the reader's 1 s timeout.
"""

from __future__ import annotations

import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from mind_mem.importers._endpoint_http import (
    MAX_PAGE_SIZE,
    MAX_PAGES,
    MAX_RECORDS,
    MAX_RESPONSE_BYTES,
    MAX_TOTAL_RESPONSE_BYTES,
    Bounds,
    EndpointReader,
)
from mind_mem.importers.records import ImportParseError

#: Each served body is a JSON object of exactly this many bytes.
BODY_11 = b'{"a":12345}'
LIMITS = {
    "page_size": ("page size", MAX_PAGE_SIZE),
    "max_pages": ("max pages", MAX_PAGES),
    "max_records": ("max records", MAX_RECORDS),
    "max_response_bytes": ("response bound", MAX_RESPONSE_BYTES),
    "max_total_response_bytes": ("cumulative response bound", MAX_TOTAL_RESPONSE_BYTES),
}


class _Body(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.startswith("/slow"):
            time.sleep(3)  # answers after the reader's 1 s timeout
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(BODY_11)))
        self.end_headers()
        self.wfile.write(BODY_11)


@pytest.fixture
def server() -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Body)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("field", sorted(LIMITS))
def test_each_bound_refuses_zero_and_accepts_one(field: str) -> None:
    name, top = LIMITS[field]
    with pytest.raises(ImportParseError, match=f"t {name} must be an integer from 1 to {top}"):
        Bounds("t", **{field: 0})
    assert getattr(Bounds("t", **{field: 1}), field) == 1


@pytest.mark.parametrize("field", sorted(LIMITS))
def test_each_bound_accepts_its_top_and_refuses_one_more(field: str) -> None:
    name, top = LIMITS[field]
    assert getattr(Bounds("t", **{field: top}), field) == top
    with pytest.raises(ImportParseError, match=f"t {name} must be an integer"):
        Bounds("t", **{field: top + 1})


@pytest.mark.parametrize("value", [-1, True, 1.0, "5", None])
@pytest.mark.parametrize("field", sorted(LIMITS))
def test_each_bound_refuses_a_value_that_is_not_a_positive_integer(field: str, value: Any) -> None:
    with pytest.raises(ImportParseError, match="must be an integer"):
        Bounds("t", **{field: value})


def test_a_response_at_the_byte_bound_is_read(server: str) -> None:
    assert EndpointReader(server, Bounds("t", max_response_bytes=len(BODY_11)), {}).get("/ok", []) == {"a": 12345}


def test_a_response_one_byte_over_the_bound_is_refused(server: str) -> None:
    reader = EndpointReader(server, Bounds("t", max_response_bytes=len(BODY_11) - 1), {})
    with pytest.raises(ImportParseError, match=f"t response exceeds {len(BODY_11) - 1} bytes"):
        reader.get("/big", [])


def test_the_cumulative_bound_reads_up_to_it_and_refuses_one_byte_over(server: str) -> None:
    reader = EndpointReader(server, Bounds("t", max_total_response_bytes=2 * len(BODY_11)), {})
    assert reader.get("/1", []) == reader.get("/2", []) == {"a": 12345}
    with pytest.raises(ImportParseError, match="cumulative response exceeds"):
        reader.get("/3", [])
    short = EndpointReader(server, Bounds("t", max_total_response_bytes=2 * len(BODY_11) - 1), {})
    short.get("/1", [])
    with pytest.raises(ImportParseError, match="cumulative response exceeds"):
        short.get("/2", [])


@pytest.mark.parametrize("value", [300, 300.0, 0.001, 1])
def test_the_timeout_accepts_a_number_above_zero_up_to_its_top(value: float) -> None:
    assert Bounds("t", timeout=value).timeout == value


@pytest.mark.parametrize("value", [0, 0.0, -1, math.nextafter(300, math.inf), 300.1, 300.5, 301, True, False, "30", None])
def test_the_timeout_refuses_zero_its_top_plus_any_fraction_and_non_numbers(value: Any) -> None:
    with pytest.raises(ImportParseError, match="t timeout must be a number greater than 0 and at most 300 seconds"):
        Bounds("t", timeout=value)


def test_the_reader_gives_up_at_its_timeout(server: str) -> None:
    reader = EndpointReader(server, Bounds("t", timeout=1), {})
    started = time.monotonic()
    with pytest.raises(ImportParseError, match="t endpoint request failed"):
        reader.get("/slow", [])
    elapsed = time.monotonic() - started
    assert 0.9 <= elapsed < 2.5, elapsed  # the 1 s timeout reached the request; the server answers at 3 s

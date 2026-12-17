# Copyright 2026 STARGA, Inc.
"""Bounded, read-only HTTP for the endpoint-backed vector-store importers.

The Pinecone and Weaviate readers share one discipline with the Qdrant
reader: the endpoint is validated (http or https, a host, no credentials,
query or fragment), a redirect is refused so an API key never leaves the
named host, every response and the whole run are byte-bounded, duplicate
JSON keys are refused, and a key is read from a named environment variable
and never written anywhere.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .records import ImportParseError

__all__ = [
    "MAX_PAGE_SIZE",
    "MAX_PAGES",
    "MAX_RECORDS",
    "MAX_RESPONSE_BYTES",
    "MAX_TOTAL_RESPONSE_BYTES",
    "Bounds",
    "EndpointReader",
    "api_key_from_env",
    "base_url",
]

MAX_PAGE_SIZE = 100
MAX_PAGES = 1_000
MAX_RECORDS = 100_000
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_RESPONSE_BYTES = 64 * 1024 * 1024
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _DuplicateKeyError(ValueError):
    """A JSON object repeated a key and cannot be trusted."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


class _RejectRedirect(HTTPRedirectHandler):
    """Keep an API key bound to the explicitly supplied host."""

    def redirect_request(self, _request: Request, _fp: Any, _code: int, _msg: str, _headers: Any, _new_url: str) -> None:
        raise ImportParseError("endpoint returned a redirect; refusing to follow it")


_OPENER = build_opener(_RejectRedirect)


@dataclass(frozen=True)
class Bounds:
    """The per-run limits of one endpoint export, validated on construction."""

    label: str
    page_size: int = 100
    max_pages: int = MAX_PAGES
    max_records: int = MAX_RECORDS
    max_response_bytes: int = MAX_RESPONSE_BYTES
    max_total_response_bytes: int = MAX_TOTAL_RESPONSE_BYTES
    timeout: float = 30.0

    def __post_init__(self) -> None:
        checks = (
            ("page size", self.page_size, MAX_PAGE_SIZE),
            ("max pages", self.max_pages, MAX_PAGES),
            ("max records", self.max_records, MAX_RECORDS),
            ("response bound", self.max_response_bytes, MAX_RESPONSE_BYTES),
            ("cumulative response bound", self.max_total_response_bytes, MAX_TOTAL_RESPONSE_BYTES),
        )
        for name, value, top in checks:
            if type(value) is not int or not 1 <= value <= top:
                raise ImportParseError(f"{self.label} {name} must be an integer from 1 to {top}")
        timeout = self.timeout
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout <= 300:
            raise ImportParseError(f"{self.label} timeout must be a number greater than 0 and at most 300 seconds")


def base_url(endpoint: str, label: str) -> tuple[str, str, str]:
    """Validate *endpoint*; return its (scheme, netloc, path without a trailing slash)."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ImportParseError(f"{label} endpoint must be a non-empty URL")
    try:
        parsed = urlsplit(endpoint.strip())
        hostname = parsed.hostname
    except ValueError as exc:
        raise ImportParseError(f"{label} endpoint is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise ImportParseError(f"{label} endpoint must use http or https and include a host")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ImportParseError(f"{label} endpoint must not contain credentials, query parameters, or a fragment")
    return parsed.scheme, parsed.netloc, parsed.path.rstrip("/")


def api_key_from_env(api_key_env: str | None, label: str) -> str | None:
    """The API key held in the environment variable named *api_key_env*, or None when no name is given."""
    if api_key_env is None or api_key_env == "":
        return None
    if not isinstance(api_key_env, str) or not _ENV_NAME_RE.fullmatch(api_key_env):
        raise ImportParseError(f"{label} api-key environment name is invalid")
    value = os.environ.get(api_key_env)
    if not value:
        raise ImportParseError(f"{label} api-key environment variable {api_key_env!r} is not set")
    return value


class EndpointReader:
    """GET JSON objects from one validated host under one run's byte bounds."""

    def __init__(self, endpoint: str, bounds: Bounds, headers: Mapping[str, str]) -> None:
        self._scheme, self._netloc, self._path = base_url(endpoint, bounds.label)
        self._bounds = bounds
        self._headers = {"Accept": "application/json", **headers}
        self._total = 0
        self.requests = 0

    def get(self, path: str, query: list[tuple[str, str]]) -> Mapping[str, Any]:
        """GET ``<endpoint><path>?<query>`` and return the decoded JSON object."""
        bounds, label = self._bounds, self._bounds.label
        if self.requests >= bounds.max_pages:
            raise ImportParseError(f"{label} export exceeded the {bounds.max_pages}-request bound before reaching the end")
        remaining = bounds.max_total_response_bytes - self._total
        if remaining <= 0:
            raise ImportParseError(f"{label} cumulative response exceeds {bounds.max_total_response_bytes} bytes")
        self.requests += 1
        url = urlunsplit((self._scheme, self._netloc, self._path + path, urlencode(query), ""))
        request = Request(url, headers=self._headers, method="GET")
        try:
            with _OPENER.open(request, timeout=float(bounds.timeout)) as response:  # nosec B310 — scheme/host validated in base_url
                raw = response.read(min(bounds.max_response_bytes, remaining) + 1)
        except HTTPError as exc:
            raise ImportParseError(f"{label} endpoint returned HTTP {exc.code}") from exc
        except (OSError, URLError, TimeoutError) as exc:
            raise ImportParseError(f"{label} endpoint request failed ({type(exc).__name__})") from exc
        if len(raw) > bounds.max_response_bytes:
            raise ImportParseError(f"{label} response exceeds {bounds.max_response_bytes} bytes")
        if self._total + len(raw) > bounds.max_total_response_bytes:
            raise ImportParseError(f"{label} cumulative response exceeds {bounds.max_total_response_bytes} bytes")
        self._total += len(raw)
        try:
            payload = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
        except _DuplicateKeyError as exc:
            raise ImportParseError(f"{label} response {self.requests} contains duplicate JSON object keys") from exc
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ImportParseError(f"{label} response {self.requests} is not valid JSON") from exc
        if not isinstance(payload, Mapping):
            raise ImportParseError(f"{label} response {self.requests} is not a JSON object")
        return payload

# Copyright 2026 STARGA, Inc.
"""The request side of the ingest webhook: who may post, and when an event is accepted.

A request passes, in this order: the credential, the name rule of
:mod:`mind_mem.door_guard`, the size of the body, the per-client limit, the
shape of the event, a place in the queue, and the write-ahead log. An event
that is refused at any of these leaves nothing behind.

The credential is the one of the stdlib HTTP transport (``MIND_MEM_TOKENS``,
``MIND_MEM_TOKEN`` or ``MIND_MEM_ADMIN_TOKEN``), sent as ``X-MindMem-Token``
or as a bearer. When one is configured the door asks for it on every bind.
When none is configured the door starts on loopback only, and the name rule
applies.
"""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any

from .codepoint_sanitize import sanitize_structure
from .door_guard import MAX_BODY_BYTES, PEER_TIMEOUT_SECS, is_loopback_bind, is_own_host, is_own_origin
from .protection import AUTH_HEADER

if TYPE_CHECKING:
    from .ingestion_pipeline import IngestionQueue, WriteAheadLog

_log = logging.getLogger("mind_mem.ingest_webhook")


@dataclass(frozen=True)
class WebhookSetup:
    """What one webhook door is bound to."""

    ingestion: "IngestionQueue"
    wal: "WriteAheadLog | None"
    host: str
    sanitize: bool
    admit_client: Callable[[str], bool] | None
    client_id_header: str


class _Refused(Exception):
    """A request the door does not accept, with its status."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


def _credentials() -> tuple[bool, tuple[str, ...]]:
    """``(configured, active tokens)`` of the stdlib HTTP transport, read now."""
    from .http_transport import _capture_auth_snapshot  # late: a plain queue user pays no transport import

    snapshot = _capture_auth_snapshot(fallback=None)
    return snapshot.auth_configured, snapshot.active_tokens


def require_safe_bind(host: str) -> None:
    """Raise :class:`ValueError` for a bind beyond loopback while no credential is active."""
    if not is_loopback_bind(host) and not _credentials()[1]:
        raise ValueError(
            f"the ingest webhook does not listen on {host!r} without a credential: "
            "set MIND_MEM_TOKEN, or use a loopback host (127.0.0.1, localhost, ::1)"
        )


def _presents_credential(headers: Any, active: tuple[str, ...]) -> bool:
    scheme, _, bearer = (headers.get("Authorization") or "").partition(" ")
    sent = headers.get(AUTH_HEADER) or (bearer if scheme.lower() == "bearer" else "")
    raw = sent.encode("utf-8", "surrogatepass")
    return any([hmac.compare_digest(raw, token.encode("utf-8", "surrogatepass")) for token in active])


def build_webhook_handler(setup: WebhookSetup) -> type[BaseHTTPRequestHandler]:
    """The handler class of ``POST /ingest`` for *setup*."""

    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_TIMEOUT_SECS

        def log_message(self, format: str, *args: Any) -> None:  # silence default
            return

        def do_POST(self) -> None:
            try:
                self._admit_caller()
                body = self._body()
                if not self._client_admitted():
                    self._answer(429, {"accepted": False, "reason": "rate_limited"}, {"Retry-After": "1"})
                    return
                accepted = _accept(setup, _event_of(setup, body))
            except _Refused as refused:
                setup.ingestion.reject()
                self.send_response(refused.status)
                self.end_headers()
                return
            self._answer(202 if accepted else 503, {"accepted": accepted})

        def _admit_caller(self) -> None:
            configured, active = _credentials()
            port = int(getattr(self.server, "server_port", 0))
            if configured or not is_loopback_bind(setup.host):
                if not _presents_credential(self.headers, active):
                    raise _Refused(401)
            elif not (is_own_host(self.headers.get("Host"), port) and is_own_origin(self.headers.get("Origin"), port)):
                raise _Refused(403)
            if self.path != "/ingest":
                raise _Refused(404)

        def _body(self) -> bytes:
            declared = (self.headers.get("Content-Length") or "0").strip()
            if not (declared.isascii() and declared.isdigit()):
                raise _Refused(400)
            if len(declared) > 18 or int(declared) > MAX_BODY_BYTES:
                raise _Refused(413)
            return self.rfile.read(int(declared))

        def _client_admitted(self) -> bool:
            # After the body is read, so that the answer goes out on a clean
            # socket, and before the queue and the log: a refused request
            # leaves no trace downstream.
            if setup.admit_client is None:
                return True
            client = (self.headers.get(setup.client_id_header) or "").strip() or str(self.client_address[0])
            return setup.admit_client(client)

        def _answer(self, status: int, body: Mapping[str, Any], extra: Mapping[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

    return Handler


def _event_of(setup: WebhookSetup, body: bytes) -> dict[str, Any]:
    try:
        event = json.loads(body.decode("utf-8"))
        if setup.sanitize and isinstance(event, dict):
            event = sanitize_structure(event)  # ValueError: nesting deeper than the sanitizer's cap
    except (ValueError, RecursionError):  # ValueError covers JSONDecodeError and UnicodeDecodeError
        raise _Refused(400) from None
    if not isinstance(event, dict):
        raise _Refused(400)
    return event


def _accept(setup: WebhookSetup, event: dict[str, Any]) -> bool:
    """Take a place in the queue, then log the event; both happen or neither does.

    The place comes first, so the log never holds an event that the door
    refused, and every logged event has its place when the drain counts them.
    """
    if not setup.ingestion.offer(event):
        return False
    if setup.wal is None:
        return True
    try:
        setup.wal.append(event)
    except OSError as exc:
        setup.ingestion.withdraw()
        _log.error("ingest_log_write_failed: %s", type(exc).__name__)
        return False
    return True


__all__ = ["WebhookSetup", "build_webhook_handler", "require_safe_bind"]

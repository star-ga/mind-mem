# Copyright 2026 STARGA, Inc.
"""The one door for requests to a configured address: no redirect is followed, and a local address is asked directly.

Each sender checks the address that the configuration names (scheme, loopback
rule, alert destination rules) and nothing else. ``urllib`` follows a 301, 302
or 303 on its own, to an address that was never checked, and copies the request
headers to it, an ``Authorization`` value included. So a redirect answer is an
error here: ``urllib.error.HTTPError``, which every sender already handles.

``urllib`` also sends each request to the proxy that the environment or the
system settings name, one for a model on this machine included: the prompt then
leaves the machine. So a loopback or private address is asked with no proxy
(:class:`DirectToLocal`), and a public address keeps the proxy. The two senders
with an opener of their own put the same handler in it, and the Qdrant client,
which reads the proxy settings itself, gets :func:`qdrant_direct`.
"""

from __future__ import annotations

import http.client
import inspect
import ipaddress
import socket
import urllib.error
import urllib.request
from typing import Any, NoReturn
from urllib.parse import unquote, urlsplit

__all__ = ["DirectToLocal", "grpc_direct", "is_local_address", "open_url", "qdrant_direct"]

#: Name endings that are kept for the names of one machine or one private network.
_LOCAL_ENDINGS = (".localhost", ".local", ".localdomain", ".lan", ".home", ".home.arpa", ".internal", ".intranet", ".corp", ".private")


def is_local_address(url: str) -> bool:
    """True when the host of *url* is this machine or is in a private network.

    An address is judged as it is. A name with no dot, or with an ending that is
    kept for private networks, is local. Any other name is local when it resolves
    to such an address; a name that does not resolve is not known to be local.
    """
    from .alert_urls import _resolve

    try:
        host = unquote(urlsplit(url if "://" in url else f"//{url}").hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if not host:
        return False
    try:
        return _private(ipaddress.ip_address(socket.inet_aton(host)))  # also "127.1" and an address written as one number
    except (OSError, UnicodeError):
        pass
    if ":" not in host and ("." not in host or host.endswith(_LOCAL_ENDINGS)):
        return True
    return any(_private(address) for address in _resolve(host, 0))


def _private(address: Any) -> bool:
    address = getattr(address, "ipv4_mapped", None) or address
    if address.version == 6 and 1 < int(address) < 1 << 32:
        address = ipaddress.ip_address(int(address))  # "::10.0.0.1", the old form of an IPv4 address
    if getattr(address, "is_site_local", False):
        return True
    if address.is_loopback or address.is_private or address.is_link_local or address.is_unspecified:
        return True
    return address.version == 4 and int(address) >> 22 == 0x64400000 >> 22  # 100.64.0.0/10, the shared address space


class DirectToLocal(urllib.request.ProxyHandler):
    """The proxies of the environment, except for a request to a local address.

    ``urllib`` calls this only when a proxy is set for the scheme of the request,
    so nothing is looked up when there is none.
    """

    def proxy_open(self, req: urllib.request.Request, proxy: str, type: str) -> Any:  # noqa: A002 - the name of the base class
        return None if is_local_address(req.host or "") else super().proxy_open(req, proxy, type)


def qdrant_direct(client: type, url: str) -> dict[str, Any]:
    """The options that make the Qdrant *client* ask a local *url* directly; empty for a public one or with no proxy set.

    The client hands the options that it does not know to ``httpx``, which reads
    the proxy settings itself. Its version check opens a second connection that
    takes no options, so the check is left out.
    """
    if not urllib.request.getproxies() or not is_local_address(url):
        return {}
    options: dict[str, Any] = {"mounts": {"all://": None, "http://": None, "https://": None}, "follow_redirects": False}
    if "check_compatibility" in inspect.signature(client).parameters:
        options["check_compatibility"] = False
    return options


def grpc_direct(client: type, url: str) -> dict[str, Any]:
    """The option that makes a gRPC *client* ask a local *url* directly; gRPC reads the proxy variables itself.

    Raises:
        ValueError: the installed *client* takes no channel options, so a local address would be asked over the proxy.
    """
    if not urllib.request.getproxies() or not is_local_address(url):
        return {}
    if "channel_options" not in inspect.signature(client).parameters:
        raise ValueError("this version of the trace exporter cannot be kept from the proxy: update opentelemetry-exporter-otlp")
    return {"channel_options": (("grpc.enable_http_proxy", 0),)}


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """Raise on a redirect status, before the ``Location`` header is read."""

    def http_error_302(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any) -> NoReturn:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused: {msg}", headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def open_url(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` for a configured address: a redirect raises ``HTTPError``, a local address gets no proxy.

    A port that is none and an answer that is not HTTP raise errors which no sender expects.
    Here they are a ``URLError`` like every other failed connection.
    """
    try:
        return urllib.request.build_opener(_RefuseRedirect, DirectToLocal).open(request, timeout=timeout)
    except (http.client.HTTPException, OverflowError) as exc:
        raise urllib.error.URLError(f"{type(exc).__name__}: {exc}") from exc

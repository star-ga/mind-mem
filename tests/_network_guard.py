"""No test of the default run opens a connection to an address that is not local.

Loaded by the repository's root ``conftest.py``. For the whole run,
``connect``, ``connect_ex`` and ``sendto`` of every Python socket refuse an
address that is not loopback, unspecified (``0.0.0.0``, ``::``), a
``localhost`` name or a Unix socket, and ``getaddrinfo`` and
``gethostbyname`` refuse to look up any other name than those and this
machine's own, since the lookup is already a query on the network. The test
whose setup or body tried is failed with each address it tried named. The refusal is raised as well as recorded, so a test
that catches ``OSError`` still fails. The proxy variables of the environment
are taken out for the run, because through a proxy on loopback the address
that a library connects to is local while the request goes out. The model
hub is set offline for the run (``HF_HUB_OFFLINE``), so a model is read from
the local cache only; CI fetches the model in its install step before the run.
The hub reads that switch once, when it is first imported, so it is set when
this module is imported, which the root ``conftest.py`` does before any other
import. A connection from a thread that a test before this one started is
named as late, and the test's own failure or skip is kept beside the address.

What this does not see: a child process the test starts, and a socket that C
code opens without Python's ``socket`` module.
"""

from __future__ import annotations

import errno
import ipaddress
import os
import socket
import threading
from collections.abc import Callable, Iterator
from typing import Any, NoReturn

import pytest

LOCAL_NAMES = frozenset({"", "localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
OFFLINE_VARIABLES = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
REQUIRE_MODEL_VARIABLE = "MIND_MEM_REQUIRE_TEST_MODEL"  # set by the CI jobs that fetch the model

_tried: list[str] = []
_saved: dict[str, Any] = {}
_older: set[int | None] = set()  # the threads alive when the setup of the test in progress began


def go_offline() -> None:
    """Set the model hub offline (:data:`OFFLINE_VARIABLES`); :func:`uninstall` puts the old values back."""
    if "offline" not in _saved:
        _saved["offline"] = {k: os.environ.get(k) for k in OFFLINE_VARIABLES}
        os.environ.update(OFFLINE_VARIABLES)


go_offline()  # at import: the hub reads the variables once, at its own first import


class NonLocalConnection(OSError):
    """A test opened a connection to an address that is not local."""


def is_local(family: int, address: object) -> bool:
    """Whether a socket address of *family* is on this machine. Only an IPv4 or IPv6 address can be elsewhere."""
    if family not in (socket.AF_INET, socket.AF_INET6) or not isinstance(address, tuple) or not address:
        return True
    host = address[0]
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip().lower().rstrip(".")
    if host in LOCAL_NAMES or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False  # a name other than localhost: resolving it is already a lookup on the network
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_unspecified


def _record(what: str) -> None:
    """Note one refused address; one from a thread that a test before this one started is named as late."""
    thread = threading.current_thread()
    if thread is not threading.main_thread() and thread.ident in _older:
        what += f" (late: from the thread {thread.name!r}, started before this test)"
    _tried.append(what)


def _refuse(sock: socket.socket, address: object) -> None:
    if not is_local(sock.family, address):
        _record(repr(address))
        raise NonLocalConnection(errno.ENETUNREACH, f"the test network guard refuses a connection to {address!r}")


def _wrap_connect(real: Callable[..., Any]) -> Callable[..., Any]:
    def connect(self: socket.socket, address: object) -> Any:
        _refuse(self, address)
        return real(self, address)

    return connect


def _wrap_connect_ex(real: Callable[..., Any]) -> Callable[..., Any]:
    def connect_ex(self: socket.socket, address: object) -> Any:
        try:
            _refuse(self, address)
        except NonLocalConnection:
            return errno.ENETUNREACH
        return real(self, address)

    return connect_ex


def _own_names() -> frozenset[str]:
    """This machine's host name, whole and short, and its ``.local`` form.

    ``socket.getfqdn`` is not asked: it is a reverse lookup on the network, and
    on a macOS runner it can hold the start of every run for a long time.
    """
    name = socket.gethostname().lower().rstrip(".")
    short = name.split(".", 1)[0]
    return frozenset({name, short, f"{short}.local"})


def _wrap_lookup(real: Callable[..., Any], own: frozenset[str]) -> Callable[..., Any]:
    def lookup(host: Any, *rest: Any, **kwargs: Any) -> Any:
        text = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host or "")
        if text.lower().rstrip(".") not in own and not is_local(socket.AF_INET, (text, 0)):
            _record(repr(text))
            raise socket.gaierror(socket.EAI_NONAME, f"the test network guard refuses to look up {text!r}")
        return real(host, *rest, **kwargs)

    return lookup


PUBLIC_ADDRESS = "8.8.8.8"  # a public address; no test connects to it


def resolve_names_publicly(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """For one test, give every name that is not local the fixed :data:`PUBLIC_ADDRESS` in place of a lookup.

    For code that only judges where a name resolves, such as the alert URL
    policy. An address written as such (``10.0.0.1``) is no lookup: it goes to
    the real ``getaddrinfo`` and stays what it is. Returns the list of names
    that were looked up, in order.
    """
    real, unguarded, asked = socket.getaddrinfo, _saved.get("getaddrinfo", socket.getaddrinfo), []

    def lookup(host: Any, port: Any, *rest: Any, **kwargs: Any) -> Any:
        text = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host or "")
        if is_local(socket.AF_INET, (text, 0)):
            return real(host, port, *rest, **kwargs)
        try:
            ipaddress.ip_address(text.split("%", 1)[0])
        except ValueError:
            pass  # a name: it gets the public address
        else:
            return unguarded(host, port, *rest, **kwargs)
        asked.append(text)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (PUBLIC_ADDRESS, int(port or 0)))]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return asked


def _wrap_sendto(real: Callable[..., Any]) -> Callable[..., Any]:
    def sendto(self: socket.socket, data: Any, *rest: Any) -> Any:
        _refuse(self, rest[-1] if rest else None)
        return real(self, data, *rest)

    return sendto


def _wrap_sendmsg(real: Callable[..., Any]) -> Callable[..., Any]:
    def sendmsg(self: socket.socket, buffers: Any, *rest: Any) -> Any:
        _refuse(self, rest[2] if len(rest) > 2 else None)
        return real(self, buffers, *rest)

    return sendmsg


SOCKET_METHODS = {"connect": _wrap_connect, "connect_ex": _wrap_connect_ex, "sendto": _wrap_sendto, "sendmsg": _wrap_sendmsg}
LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex")


def install() -> None:
    """Refuse non-local connections and take the proxy variables out; :func:`uninstall` puts both back."""
    if "connect" in _saved:
        return
    for name, wrap in SOCKET_METHODS.items():
        real = getattr(socket.socket, name, None)
        if real is None:  # pragma: no cover - sendmsg is missing on Windows
            continue
        _saved[name] = real
        setattr(socket.socket, name, wrap(real))
    own = _own_names()
    for name in LOOKUPS:
        _saved[name] = getattr(socket, name)
        setattr(socket, name, _wrap_lookup(_saved[name], own))
    _saved["environ"] = {k: os.environ.pop(k) for k in PROXY_VARIABLES if k in os.environ}
    go_offline()


def uninstall() -> None:
    for name in SOCKET_METHODS:
        if name in _saved:
            setattr(socket.socket, name, _saved.pop(name))
    for name in LOOKUPS:
        if name in _saved:
            setattr(socket, name, _saved.pop(name))
    os.environ.update(_saved.pop("environ", {}))
    for name, value in _saved.pop("offline", {}).items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def pytest_configure(config: pytest.Config) -> None:
    install()


def pytest_unconfigure(config: pytest.Config) -> None:
    uninstall()


def _checked(item: pytest.Item, phase: str) -> Iterator[None]:
    if phase == "setup":
        _older.clear()
        _older.update(t.ident for t in threading.enumerate() if t is not threading.main_thread())
    _tried[:] = [a if "(late" in a else f"{a} (late: after the phase before this one ended)" for a in _tried]
    try:
        yield
    except BaseException as exc:
        _fail_if_tried(item, phase, exc)
        raise
    _fail_if_tried(item, phase, None)


def _fail_if_tried(item: pytest.Item, phase: str, exc: BaseException | None) -> None:
    """Fail the phase that tried, with the test's own failure or skip named beside the addresses."""
    if not _tried:
        return
    tried, _tried[:] = sorted(set(_tried)), []
    own = "" if exc is None or "the test network guard" in str(exc) else f"{type(exc).__name__}: {exc}"
    if isinstance(exc, pytest.skip.Exception):
        own = f"; the test itself skipped: {exc}"
    elif own:
        own = f"; the test itself failed too: {own}"
    message = f"{item.nodeid} opened a connection to an address that is not local in {phase}: {', '.join(tried)}{own}"
    raise pytest.fail.Exception(message, pytrace=False) from exc


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
    return (yield from _checked(item, "setup"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    return (yield from _checked(item, "the test"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Iterator[None]:
    return (yield from _checked(item, "teardown"))


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[Any]:
    """A file whose import or collection connects fails its collection, named by its path."""
    _tried.clear()
    report = yield
    if _tried:
        tried, _tried[:] = sorted(set(_tried)), []
        report.outcome = "failed"
        report.longrepr = f"{collector.path} opened a connection to an address that is not local at collection: {', '.join(tried)}"
    return report


def model_missing(reason: str) -> NoReturn:
    """Skip a test whose real model is not in the cache; fail it where the job requires the model."""
    if os.environ.get(REQUIRE_MODEL_VARIABLE):
        pytest.fail(f"{reason} ({REQUIRE_MODEL_VARIABLE} is set, so the model is required)", pytrace=False)
    pytest.skip(reason, allow_module_level=True)

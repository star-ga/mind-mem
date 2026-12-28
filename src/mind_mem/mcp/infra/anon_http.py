# Copyright 2026 STARGA, Inc.
"""Anonymous loopback MCP HTTP under a namespace ACL: every call is refused.

``--allow-unauthenticated-localhost`` with no token serves HTTP to any local
process. Such a caller proves no identity, gets its scope from
``MIND_MEM_SCOPE``, and would read and write as an unbound caller. So while a
namespace ACL is configured (or the ACL file is invalid) the no-token branch
of the auth snapshot answers ``refused`` and every tool call and resource read
answers :data:`~mind_mem.read_authz.WORKSPACE_LEVEL_TRANSPORT_REFUSAL`.

The process fact is set only by :func:`mind_mem.mcp.server.main` where the
HTTP token map is empty. ``MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST`` is not
read: a stdio server may inherit it and must stay unbound. The ACL state is
read on each call, so an ACL file written after the start refuses the next
call. Without the process fact the cost is one flag read.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager

from mind_mem.observability import get_logger, metrics

_log = get_logger("mcp_server")

#: True while ``main()`` serves HTTP with no token (see :func:`serving`). Never set from the environment.
_anonymous_http = False

#: The ``acl_denied`` reason of each refused call.
REFUSAL_REASON = "anonymous_http_under_namespace_acl"

#: Detail of ``anonymous_local_reads_refused_under_namespace_acl`` when the MCP server logs it.
START_DETAIL = (
    "a namespace ACL is configured and this MCP HTTP server has no token: every tool call "
    "and resource read is refused. Set MIND_MEM_TOKEN, send it as a bearer token, and grant "
    "mind-mem-user (and mind-mem-admin for MIND_MEM_ADMIN_TOKEN) in mind-mem-acl.json, or use stdio."
)


@contextmanager
def serving(*, anonymous: bool) -> Iterator[None]:
    """Hold the process fact while ``main()`` serves HTTP; *anonymous* when its token map is empty."""
    global _anonymous_http
    previous, _anonymous_http = _anonymous_http, anonymous
    try:
        yield
    finally:
        _anonymous_http = previous


def is_served() -> bool:
    """True while this process serves MCP HTTP with no token: every caller is then an unnamed one over the network."""
    return _anonymous_http


def unbound_status() -> str:
    """Status of a no-token call: ``refused`` on anonymous HTTP under a configured ACL, else ``unbound``."""
    if not _anonymous_http:
        return "unbound"
    from mind_mem.read_authz import namespace_acl_configured

    from .workspace import _workspace

    return "refused" if namespace_acl_configured(_workspace()) else "unbound"


def refusal(name: str) -> str:
    """Log one ``acl_denied`` for *name* and return the content-free refusal body."""
    from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL

    metrics.inc("mcp_acl_denied")
    _log.warning("acl_denied", tool=name, reason=REFUSAL_REASON)
    return json.dumps({"error": WORKSPACE_LEVEL_TRANSPORT_REFUSAL})

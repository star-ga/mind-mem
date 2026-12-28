# Copyright 2026 STARGA, Inc.
"""The one door for requests to a configured address: no redirect is followed.

Each sender checks the address that the configuration names (scheme, loopback
rule, alert destination rules) and nothing else. ``urllib`` follows a 301, 302
or 303 on its own, to an address that was never checked, and copies the request
headers to it, an ``Authorization`` value included. So a redirect answer is an
error here: ``urllib.error.HTTPError``, which every sender already handles.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any, NoReturn

__all__ = ["open_url"]


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """Raise on a redirect status, before the ``Location`` header is read."""

    def http_error_302(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any) -> NoReturn:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused: {msg}", headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def open_url(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` for a configured address: a redirect raises ``HTTPError``."""
    return urllib.request.build_opener(_RefuseRedirect).open(request, timeout=timeout)

# Copyright 2026 STARGA, Inc.
"""The one credential check of every server door.

``mm http-serve``, the REST API, MCP HTTP, gRPC and the ingest webhook ask
this module which static tokens are active and whether a presented string is
one of them, so a token that one door retired opens none of them.

The user tokens are ``MIND_MEM_TOKENS`` when it is set, and then
``MIND_MEM_TOKEN`` is not read; else ``MIND_MEM_TOKEN``. The admin tokens are
``MIND_MEM_ADMIN_TOKEN``. Each variable is a comma-separated list, and an entry
may end in ``|exp=<epoch>`` (see :mod:`mind_mem.token_expiry`). The
environment is read on each call, so an expiry takes effect in a running
server.
"""

from __future__ import annotations

import hmac
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

from .approval_identity import ADMIN_PRINCIPAL, USER_PRINCIPAL
from .observability import get_logger
from .token_expiry import active_token_values

_log = get_logger("credentials")

TOKENS_ENV = "MIND_MEM_TOKENS"
TOKEN_ENV = "MIND_MEM_TOKEN"
ADMIN_TOKEN_ENV = "MIND_MEM_ADMIN_TOKEN"
#: The variables that hold a static token.
STATIC_TOKEN_ENVS = (TOKENS_ENV, TOKEN_ENV, ADMIN_TOKEN_ENV)
#: A longer presented string is refused before any comparison.
MAX_CREDENTIAL_LEN = 4096


def matches(presented: str | None, tokens: Sequence[str]) -> bool:
    """Whether *presented* is one of *tokens*.

    Bytes are compared: a header can hold any byte, and the comparison of two
    ``str`` raises on one that is not ASCII. One constant-time comparison per
    token whatever the answer is, so the timing does not tell which matched.
    """
    if not presented or len(presented) > MAX_CREDENTIAL_LEN:
        return False
    sent = presented.encode("utf-8", "surrogatepass")
    return any([hmac.compare_digest(sent, token.encode("utf-8", "surrogatepass")) for token in tokens])


@dataclass(frozen=True, slots=True)
class CredentialSet:
    """The static tokens of one read of the environment.

    "Configured" is separate from the tokens: a list whose every entry has
    expired, or an admin variable that is set but empty, holds no token and
    still is no invitation to serve a caller without one.
    """

    user_tokens: tuple[str, ...]
    admin_tokens: tuple[str, ...]
    user_configured: bool
    admin_configured: bool
    #: Whether a variable names the user tokens. A token a server was only started with names no principal.
    user_named: bool

    @property
    def configured(self) -> bool:
        return self.user_configured or self.admin_configured

    @property
    def tokens(self) -> tuple[str, ...]:
        """Every token that authenticates. An admin token is a credential whatever it may then do."""
        return self.user_tokens + tuple(t for t in self.admin_tokens if t not in self.user_tokens)

    def principal(self, presented: str | None) -> str:
        """``ADMIN_PRINCIPAL`` or ``USER_PRINCIPAL`` for an active token, else ``""``."""
        if matches(presented, self.admin_tokens):
            return ADMIN_PRINCIPAL
        return USER_PRINCIPAL if matches(presented, self.user_tokens) else ""


def read_admin_variable() -> tuple[tuple[str, ...], bool]:
    """The entries of ``MIND_MEM_ADMIN_TOKEN``, expiry attributes and all, and whether it is set."""
    raw = os.environ.get(ADMIN_TOKEN_ENV)
    if raw is None:
        return (), False
    return tuple(t for t in (part.strip() for part in raw.split(",")) if t), True


def read_credentials(
    *,
    fallback: str | None = None,
    now: float | int | None = None,
    admin: tuple[tuple[str, ...], bool] | None = None,
) -> CredentialSet:
    """The active static tokens, each variable read once.

    *fallback* is the token a server was started with; it counts only while
    neither user variable holds anything. A variable that holds a list whose
    every entry has expired is still the source: falling through would bring
    a retired token back. *admin* is a :func:`read_admin_variable` the caller
    already made.
    """
    observed_at = time.time() if now is None else now
    admin_entries, admin_configured = read_admin_variable() if admin is None else admin
    raw_multi = os.environ.get(TOKENS_ENV)
    raw_single = os.environ.get(TOKEN_ENV)
    named = next((raw for raw in (raw_multi, raw_single) if raw and raw.strip()), None)
    source = named or fallback or None
    return CredentialSet(
        user_tokens=tuple(active_token_values(source, now=observed_at)),
        admin_tokens=tuple(active_token_values(",".join(admin_entries), now=observed_at)),
        user_configured=source is not None,
        admin_configured=admin_configured,
        user_named=named is not None,
    )


def say_ignored_token() -> None:
    """At the start of a server: say that ``MIND_MEM_TOKEN`` opens nothing while ``MIND_MEM_TOKENS`` is set and does not hold it."""
    several, single = os.environ.get(TOKENS_ENV, ""), os.environ.get(TOKEN_ENV, "")
    if not several.strip() or not single.strip():
        return
    held = active_token_values(several, now=time.time())
    if any(token not in held for token in active_token_values(single, now=time.time())):
        _log.warning(
            "token_variable_ignored", ignored=TOKEN_ENV, used=TOKENS_ENV, effect=f"a client that sends the token of {TOKEN_ENV} gets 401"
        )


def static_token_variable_set() -> bool:
    """Whether the environment holds a non-blank static token variable."""
    return any(os.environ.get(name, "").strip() for name in STATIC_TOKEN_ENVS)

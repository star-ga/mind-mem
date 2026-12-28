"""HTTP bearer-token authentication helpers for the MCP surface.

Extracted from ``mcp_server.py`` in the v3.2.0 §1.2 decomposition
(see docs/v3.2.0-mcp-decomposition-plan.md PR-1). Provides:

* :func:`_check_token` — the current user token, with ``None`` meaning
  "no user token".
* :func:`verify_token` — constant-time header verification for
  ``Authorization: Bearer`` and ``X-MindMem-Token``.
* :func:`_build_http_auth_tokens` — the token map of the active tokens, and
  :func:`live_token_map`, the one a running ``StaticTokenVerifier`` asks.

Which tokens are active is decided by :mod:`mind_mem.credentials`, the same
for every door.

The metric name ``mcp_http_auth_failures`` and the two header-name
spellings (lower-case and Title-Case) are part of the contract. The
comparison itself is :func:`mind_mem.credentials.matches`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from typing import Any

from mind_mem.approval_identity import ADMIN_PRINCIPAL, USER_PRINCIPAL
from mind_mem.credentials import matches, read_credentials
from mind_mem.observability import metrics


def _check_token() -> str | None:
    """The current user token (the first of the active set), or ``None`` when none is active."""
    return next(iter(read_credentials().user_tokens), None)


# Env var name for the explicit "I know there is no auth and I accept that
# only because I'm bound to loopback" opt-out. Set by the
# ``--allow-unauthenticated-localhost`` CLI flag on both ``mind-mem-mcp``
# and ``mm serve``; tests using the in-process FastAPI/MCP TestClient set
# it directly because TestClient does not bind a real port. Any other
# value (or absence) means HTTP/REST auth is fail-CLOSED. v3.7.0 H4.
ALLOW_UNAUTH_ENV = "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST"


#: One dependency-light declaration of the authentication mechanisms used by
#: the REST startup and request gates. A tuple is a conjunction; the outer
#: tuple is a disjunction. A blank value is no credential.
_USER_TOKEN_GROUPS: tuple[tuple[str, ...], ...] = (("MIND_MEM_TOKENS",), ("MIND_MEM_TOKEN",))
AUTH_ENV_GROUPS: tuple[tuple[str, ...], ...] = (
    *_USER_TOKEN_GROUPS,
    ("MIND_MEM_ADMIN_TOKEN",),
    ("MIND_MEM_API_KEY_DB",),
    ("OIDC_ISSUER", "OIDC_AUDIENCE"),
)


def _group_is_set(group: tuple[str, ...]) -> bool:
    return all(os.environ.get(var, "").strip() for var in group)


def auth_is_configured() -> bool:
    """Return whether at least one usable REST auth mechanism is configured."""
    return any(_group_is_set(group) for group in AUTH_ENV_GROUPS)


def _other_auth_configured() -> bool:
    """True when a usable auth mechanism OTHER than a user token is set."""
    return any(_group_is_set(group) for group in AUTH_ENV_GROUPS if group not in _USER_TOKEN_GROUPS)


def _unauthenticated_explicitly_allowed() -> bool:
    """Return True when the operator has opted into unauthenticated localhost.

    The opt-in is deliberately scoped — ``verify_token`` and
    ``_verify_bearer`` consult this when no token is configured; the
    CLI startup paths additionally enforce that binding is loopback-only
    before honouring it.
    """
    val = os.environ.get(ALLOW_UNAUTH_ENV, "").strip().lower()
    return val in ("1", "true", "yes", "on")


# Recommended minimum token length for production deployments.
# Shorter tokens are accepted (for backward compatibility and testing)
# but a startup warning is emitted by check_token_strength().
RECOMMENDED_MIN_TOKEN_LEN = 32


def check_token_strength() -> list[str]:
    """Return a list of security warnings about the configured tokens.

    Call this once at server startup to surface weak-token warnings in logs.
    Returns an empty list when no issues are found.
    """
    creds = read_credentials()
    source = "MIND_MEM_TOKENS entry" if os.environ.get("MIND_MEM_TOKENS", "").strip() else "MIND_MEM_TOKEN"
    named = [(source, t) for t in creds.user_tokens] + [("MIND_MEM_ADMIN_TOKEN", t) for t in creds.admin_tokens]
    return [
        f"{name} is only {len(token)} characters; recommend ≥{RECOMMENDED_MIN_TOKEN_LEN} chars (e.g. openssl rand -hex 32)"
        for name, token in named
        if len(token) < RECOMMENDED_MIN_TOKEN_LEN
    ]


def verify_token(headers: dict, *, allow_unauthenticated: bool | None = None) -> bool:
    """Verify Bearer token from request headers. Constant-time compare.

    v3.7.0 H4: fail-CLOSED by default when no token is configured.
    Pre-v3.7.0 returned True in that case ("auth disabled — allow"),
    which left HTTP/REST exposed unauthenticated for any operator who
    forgot to set ``MIND_MEM_TOKEN``. The new contract (the user tokens of
    :func:`~mind_mem.credentials.read_credentials`):

    * Token configured + matching header → True
    * Token configured + missing/wrong header → False
    * No token configured + ``MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST=1``
      → True (operator opted in for loopback-only deployments / tests)
    * No token configured + opt-in absent → False (fail-closed)

    A header value longer than ``credentials.MAX_CREDENTIAL_LEN`` is rejected
    before any compare to prevent DoS via oversized header values.

    ``allow_unauthenticated=None`` preserves the MCP helper's environment
    contract. REST always supplies an explicit app-scoped decision produced by
    its bind validator, so a direct ASGI import cannot gain access from the
    environment variable alone.
    """
    creds = read_credentials()
    if not creds.user_configured:
        # v3.7.0 H4: refuse unauthenticated requests unless the operator
        # has explicitly opted in via the env var. The CLI binds the
        # server to loopback when the matching ``--allow-unauthenticated-
        # localhost`` flag is passed; tests set the env var directly
        # because the in-process TestClient skips network binding.
        # The opt-in asserts "there is NO auth and I accept that because I am on
        # loopback". If another mechanism IS configured that assertion is false,
        # and honouring it hands out anonymous access on a server whose operator
        # configured authentication.
        #
        # This was reachable, not theoretical: `rest._auth_is_configured` counts
        # MIND_MEM_ADMIN_TOKEN, so `_enforce_fail_closed` returned EARLY on it and
        # never reached its loopback check -- letting `--host 0.0.0.0` bind -- while
        # this function read only MIND_MEM_TOKEN, so every request landed here and
        # was allowed. Measured on 28b9d7f1: verify_token({}) and a wrong bearer
        # both returned True.
        #
        # The admin token gains no reach from this: it does not become a user
        # credential, it only revokes the anonymous branch.
        anonymous_allowed = _unauthenticated_explicitly_allowed() if allow_unauthenticated is None else allow_unauthenticated
        if anonymous_allowed and not _other_auth_configured():
            return True
        metrics.inc("mcp_http_auth_failures")
        return False

    # Try Authorization: Bearer <token>
    auth = headers.get("authorization", headers.get("Authorization", ""))
    if auth.startswith("Bearer "):
        if matches(auth[7:], creds.user_tokens):
            return True

    # Try X-MindMem-Token header
    alt = headers.get("x-mindmem-token", headers.get("X-MindMem-Token", ""))
    if matches(alt, creds.user_tokens):
        return True

    metrics.inc("mcp_http_auth_failures")
    return False


def _token_claims(principal: str) -> dict[str, Any]:
    """StaticTokenVerifier metadata of *principal*."""
    scopes = ["user", "admin"] if principal == ADMIN_PRINCIPAL else ["user"]
    return {"client_id": principal, "scopes": scopes, "sub": principal}


def _build_http_auth_tokens() -> dict[str, dict[str, Any]]:
    """Build StaticTokenVerifier token metadata from the tokens active now."""
    creds = read_credentials()
    tokens = {token: _token_claims(USER_PRINCIPAL) for token in creds.user_tokens}
    tokens.update({token: _token_claims(ADMIN_PRINCIPAL) for token in creds.admin_tokens})
    return tokens


class _ActiveTokenMap(Mapping[str, dict[str, Any]]):
    """:func:`_build_http_auth_tokens` as a map that reads the active set at each lookup."""

    def __getitem__(self, presented: str) -> dict[str, Any]:
        principal = read_credentials().principal(presented)
        if not principal:
            raise KeyError("not an active token")
        return _token_claims(principal)

    def __iter__(self) -> Iterator[str]:
        return iter(_build_http_auth_tokens())

    def __len__(self) -> int:
        return len(_build_http_auth_tokens())


def live_token_map() -> Mapping[str, dict[str, Any]]:
    """The token map for a running verifier: an expiry and a changed set take effect at the next request."""
    return _ActiveTokenMap()


def static_principal(presented: str | None) -> str:
    """The principal of an active static token, else ``""``.

    An admin token is :data:`~mind_mem.approval_identity.ADMIN_PRINCIPAL` and a
    user token is ``USER_PRINCIPAL`` on MCP HTTP, REST, gRPC and the stdlib
    HTTP transport, so one credential is one identity on every transport.
    """
    return read_credentials().principal(presented)

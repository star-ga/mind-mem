"""REST API layer for mind-mem (v3.2.0, v3.2.1 hardening).

FastAPI application that mirrors the MCP tool surface with:
- Pydantic-validated request models
- Bearer-token auth via MIND_MEM_TOKEN / MIND_MEM_ADMIN_TOKEN env vars
- OIDC JWT auth (v3.2.1) — JWT scopes drive the admin gate
- Per-client sliding-window rate limiting
- Per-request workspace scoping via ContextVar (v3.2.1 — replaces
  earlier ``os.environ`` mutation which raced under concurrent load)
- Optional Prometheus exposition at /v1/metrics
- OpenAPI docs at /openapi.json (FastAPI default)

Launch via: mm serve [--port 8080] [--host 127.0.0.1]
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any, cast

try:
    from fastapi import Depends, FastAPI, HTTPException, Request, status
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, PlainTextResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel, Field, field_validator
except ImportError as _err:  # pragma: no cover
    raise ImportError("mind-mem REST API requires the 'api' extra: pip install 'mind-mem[api]'") from _err

from mind_mem import __version__ as _PACKAGE_VERSION
from mind_mem import audit_context as _audit_ctx
from mind_mem.api.api_keys import KeyRevokedError, ReservedKeyNameError
from mind_mem.api.principals import checked_key_name, oidc_principal
from mind_mem.approval_identity import ADMIN_PRINCIPAL, USER_PRINCIPAL
from mind_mem.asgi_connections import uvicorn_options
from mind_mem.asgi_tls import tls_server
from mind_mem.credentials import matches, read_credentials, say_ignored_token
from mind_mem.door_guard import OwnNameOnly
from mind_mem.door_limits import BodyLimit
from mind_mem.mcp.infra.constants import MCP_SCHEMA_VERSION
from mind_mem.mcp.infra.http_auth import _check_token, auth_is_configured, verify_token
from mind_mem.mcp.infra.rate_limit import SlidingWindowRateLimiter, _get_client_rate_limiter
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.request_text import MAX_QUERY_CHARS
from mind_mem.schema_version import CURRENT_SCHEMA_VERSION
from mind_mem.storage.refusal import REFUSAL_CODE, StoreRefused

# ---------------------------------------------------------------------------
# Agent-ID context variable (set by auth dependencies, read by audit chain)
# ---------------------------------------------------------------------------

#: The current request's authenticated agent ID.
#:
#: RE-EXPORT, not a definition. The variable is OWNED by
#: :mod:`mind_mem.audit_context`, at the package root, because the
#: governance layer and the MCP encryption tool read it and both are core
#: while this module is an optional extra (``pip install 'mind-mem[api]'``).
#: While the definition lived here those core readers had to reach for it
#: through a guarded lazy import, and the guard silently mis-attributed
#: every audit record whenever the import did not resolve. REST is one
#: transport among several (gRPC, MCP, CLI); it SETS the identity, it does
#: not own it.
#:
#: The alias is the same object, so ``mind_mem.api.rest.current_agent_id``
#: keeps working for anything importing it from here, and a ``.set`` on
#: either name is visible through the other.
#:
#: NOTE: ContextVar writes inside sync FastAPI dependencies run in
#: threadpool workers and do not propagate back to the calling request
#: context. Use :data:`fastapi.Request.state` when cross-dependency
#: state is required (see ``_require_auth``'s ``request.state.oidc_scopes``
#: handoff). ``current_agent_id`` is kept for audit-chain callers that
#: read it within the same sync dependency frame.
current_agent_id: ContextVar[str] = _audit_ctx.current_agent_id

#: The value ``_verify_bearer`` answers when nothing identified the caller.
#: It is the *absence* of an identity, not an identity named "anonymous",
#: and provenance fields treat it that way. One value for the whole
#: product now — the governance layer used to answer ``"system"`` to the
#: same question from its own ``except`` arm.
_UNIDENTIFIED = _audit_ctx.UNATTRIBUTED


def _oidc_admin_scope_names() -> tuple[str, ...]:
    """Scope names that grant admin access via OIDC.

    Configured via ``MIND_MEM_OIDC_ADMIN_SCOPES`` env var (comma- or
    space-separated). Defaults to ``"mind-mem.admin admin"`` so common
    OIDC IdP conventions (Okta custom scopes, Auth0 roles) work without
    extra configuration.
    """
    raw = os.environ.get("MIND_MEM_OIDC_ADMIN_SCOPES", "mind-mem.admin admin")
    parts = [s.strip() for s in raw.replace(",", " ").split() if s.strip()]
    return tuple(parts)


#: Process-wide cache of OIDC providers, keyed by issuer configuration.
#: Bounded, and holds only configuration-derived objects — nothing whose
#: owner can go away — so it cannot pin per-request or per-thread state.
_OIDC_PROVIDER_CACHE: dict[tuple[str, str, str, str], Any] = {}
_OIDC_PROVIDER_LOCK = threading.Lock()
_OIDC_PROVIDER_CACHE_MAX = 8


def _oidc_provider(issuer: str, client_id: str, client_secret: str, audience: str) -> Any:
    """Return the process-cached ``OIDCProvider`` for this configuration.

    ``OIDCProvider`` caches the issuer's JWKS on the *instance*
    (``self._jwks``) and its docstring promises that cache lives "for the
    lifetime of the process" — but both call sites built a fresh provider
    per call, so the cache was per-request and every authenticated
    request made its own blocking 10-second-timeout HTTPS fetch to the
    IdP. When the IdP then throttled, verification failed and the caller
    saw a silent 401.

    Keyed on the four configuration values so rotating any of them yields
    a new provider (never a stale JWKS) rather than requiring a restart.
    Past ``_OIDC_PROVIDER_CACHE_MAX`` distinct configurations the cache is
    dropped wholesale: a deployment has one configuration, and a bound is
    cheaper than an eviction policy nobody will tune.
    """
    from mind_mem.api.auth import OIDCConfig, OIDCProvider  # noqa: PLC0415

    key = (issuer, client_id, client_secret, audience)
    with _OIDC_PROVIDER_LOCK:
        cached = _OIDC_PROVIDER_CACHE.get(key)
        if cached is not None:
            return cached
        if len(_OIDC_PROVIDER_CACHE) >= _OIDC_PROVIDER_CACHE_MAX:
            _OIDC_PROVIDER_CACHE.clear()
        provider = OIDCProvider(OIDCConfig(issuer=issuer, client_id=client_id, client_secret=client_secret, audience=audience))
        _OIDC_PROVIDER_CACHE[key] = provider
        return provider


def _verify_oidc_token(token: str) -> tuple[str, tuple[str, ...]] | None:
    """Validate *token* as an OIDC JWT. Returns (agent_id, scopes) or None.

    Returns None when OIDC is not configured, the token isn't a JWT,
    or validation fails. Never raises — falls back cleanly so static
    token auth keeps working in deployments without OIDC.
    """
    issuer = os.environ.get("OIDC_ISSUER")
    audience = os.environ.get("OIDC_AUDIENCE", "")
    if not issuer or not audience:
        return None
    if token.count(".") != 2:
        # Fast reject: JWTs have exactly two dots. Avoids the cost of importing the optional JWT stack for every bearer token.
        return None
    try:
        from mind_mem.api.auth import AuthError  # noqa: PLC0415
    except ImportError:
        return None

    client_id = os.environ.get("OIDC_CLIENT_ID", "")
    client_secret = os.environ.get("OIDC_CLIENT_SECRET", "")
    provider = _oidc_provider(issuer, client_id, client_secret, audience)
    try:
        claims = provider.verify(token)
    except AuthError:
        return None
    except Exception:
        return None
    scopes = tuple(provider.extract_scopes(claims))
    agent_id = oidc_principal(claims)
    return None if agent_id is None else (agent_id, scopes)


# --------------------------------------------------------------------------- Auth helpers
# ---------------------------------------------------------------------------

_bearer_scheme = HTTPBearer(auto_error=False)


def _extract_bearer(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> str | None:
    """Return raw token string from Authorization: Bearer <token>, or None."""
    if credentials is not None:
        return str(credentials.credentials)
    return None


def _client_id_from_token(token: str | None) -> str:
    """Derive a stable per-client identifier from the bearer token.

    N-12: a truncated token is not a "non-sensitive" key. The old
    ``token[-16:]`` put a suffix of live credential material into the
    rate limiter's dict keys, and from there into every log line, metric
    label and 429 diagnostic that echoes a bucket — and for a token
    shorter than 16 characters it returned the whole secret verbatim. A
    digest identifies a client exactly as well and carries none of it.
    """
    if token is None:
        return "anonymous"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _verify_bearer(
    token: str | None,
    *,
    allow_unauthenticated: bool = False,
) -> tuple[bool, str, tuple[str, ...]]:
    """Return (valid, agent_id, oidc_scopes) for a bearer/API-key token.

    ``oidc_scopes`` is empty unless the token was validated as an OIDC
    JWT. Callers hand the scopes to :func:`_has_admin_scope` and/or
    stash them on ``request.state`` for cross-dependency reads.

    Priority (a static token is the same principal as on MCP HTTP, and the
    active set is :func:`~mind_mem.credentials.read_credentials`):
    1. MIND_MEM_ADMIN_TOKEN match → agent_id ``ADMIN_PRINCIPAL`` (mind-mem-admin)
    2. ``mmk_live_*`` or ``mmk_test_*`` → look up in APIKeyStore
    3. OIDC JWT (when OIDC_ISSUER + OIDC_AUDIENCE configured) →
       agent_id from the ``sub`` claim, scopes extracted from
       ``scope``/``scopes``/``roles`` claims.
    4. User token match (``MIND_MEM_TOKENS``, else ``MIND_MEM_TOKEN``) →
       agent_id ``USER_PRINCIPAL`` (mind-mem-user)
    5. No auth configured → fail CLOSED (v3.7.0 H4); operator must opt
       in via ``MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST=1`` for tests
       or loopback-only deployments. Pre-v3.7.0 anonymous access is
       no longer the default. In that mode a bearer that was sent is
       compared with nothing, so it names nobody.
    """
    if token is None:
        headers: dict[str, str] = {}
        return verify_token(headers, allow_unauthenticated=allow_unauthenticated), "anonymous", ()

    # 1. Admin token — fast path (checks env directly, not ContextVar)
    if matches(token, read_credentials().admin_tokens):
        return True, ADMIN_PRINCIPAL, ()

    # 2. API key (mmk_live_* / mmk_test_*)
    if token.startswith("mmk_live_") or token.startswith("mmk_test_"):
        record = _resolve_api_key_store_record(token)
        if record is not None:
            return True, record["agent_id"], ()
        return False, "anonymous", ()

    # 3. OIDC JWT (v3.2.1): validate and return scopes for admin-gate eval.
    oidc_configured = os.environ.get("OIDC_ISSUER") is not None and os.environ.get("OIDC_AUDIENCE") is not None
    oidc = _verify_oidc_token(token)
    if oidc is not None:
        agent_id, scopes = oidc
        return True, agent_id, scopes
    if oidc_configured and token.count(".") == 2:
        # OIDC is configured and the token looks like a JWT (two dots) but validation failed. Reject — don't silently fall through
        # to the static-token path which would accept any token when MIND_MEM_TOKEN is unset.
        return False, "anonymous", ()

    # 4. User bearer token
    headers = {"Authorization": f"Bearer {token}"}
    if verify_token(headers, allow_unauthenticated=allow_unauthenticated):
        return True, USER_PRINCIPAL if _check_token() is not None else _UNIDENTIFIED, ()
    return False, "anonymous", ()


def _resolve_api_key_store_record(raw_key: str) -> dict | None:
    """Verify an mmk_* API key and return its record, or None.

    Propagates :class:`APIKeyStoreUnavailable` rather than folding a
    broken store into "no such key": a configured-but-unopenable store
    is an operator problem (503), not a bad credential (401).
    """
    store = _get_api_key_store()
    if store is None:
        return None
    return cast(dict[str, Any] | None, store.verify(raw_key))


class APIKeyStoreUnavailable(RuntimeError):
    """``MIND_MEM_API_KEY_DB`` is set but the store could not be opened."""


#: Process-wide cache of API-key stores, keyed by (db path, production).
#: Bounded and configuration-derived; holds no per-request state.
_API_KEY_STORE_CACHE: dict[tuple[str, bool], Any] = {}
_API_KEY_STORE_LOCK = threading.Lock()
_API_KEY_STORE_CACHE_MAX = 8


def _get_api_key_store() -> Any:
    """Return the process-cached ``APIKeyStore``, or ``None`` if unconfigured.

    ``None`` now means exactly one thing: ``MIND_MEM_API_KEY_DB`` is
    unset. It used to mean that *or* "the store is configured but failed
    to open", because a bare ``except Exception`` returned ``None`` and
    recorded nothing. ``APIKeyStore.__init__`` does real I/O —
    ``os.makedirs`` plus a connect and ``CREATE TABLE`` — so an
    unwritable parent directory silently 401'd every ``mmk_*`` key and
    made ``GET /v1/admin/api_keys`` answer 501 "API key store not
    configured (set MIND_MEM_API_KEY_DB)" while the variable held
    exactly that path, pointing the operator away from the real cause.
    Construction failure now raises :class:`APIKeyStoreUnavailable` and
    is logged with the failing path and the exception type.

    Also cached: the store was rebuilt (and a sqlite file opened) on
    every key-authenticated request.

    Raises:
        APIKeyStoreUnavailable: the path is configured but unusable.
    """
    db_path = os.environ.get("MIND_MEM_API_KEY_DB")
    if not db_path:
        return None
    production = os.environ.get("MIND_MEM_ENV", "production") == "production"
    key = (db_path, production)
    with _API_KEY_STORE_LOCK:
        cached = _API_KEY_STORE_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        from mind_mem.api.api_keys import APIKeyStore  # noqa: PLC0415

        store = APIKeyStore(db_path, production=production)
    except Exception as exc:
        from mind_mem.observability import get_logger as _get_logger  # noqa: PLC0415

        _get_logger("rest").error(
            "api_key_store_unavailable",
            path=db_path,
            error=type(exc).__name__,
        )
        raise APIKeyStoreUnavailable(f"cannot open API key store at {db_path!r} ({type(exc).__name__})") from exc
    with _API_KEY_STORE_LOCK:
        if len(_API_KEY_STORE_CACHE) >= _API_KEY_STORE_CACHE_MAX:
            _API_KEY_STORE_CACHE.clear()
        _API_KEY_STORE_CACHE[key] = store
    return store


def _require_api_key_store() -> Any:
    """Admin-route helper: the store, or an HTTP error naming the real cause.

    Splits the two states ``_get_api_key_store`` used to conflate:
    503 when the configured store cannot be opened (with the path and
    exception type — these routes are already behind the admin gate),
    501 only when nothing is configured at all.
    """
    try:
        store = _get_api_key_store()
    except APIKeyStoreUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="API key store not configured (set MIND_MEM_API_KEY_DB)",
        )
    return store


def _has_admin_scope(token: str | None, oidc_scopes: tuple[str, ...] = ()) -> bool:
    """Return True when the token grants admin access.

    Admin is granted by either:
    * An active ``MIND_MEM_ADMIN_TOKEN`` entry (constant-time compare).
    * An OIDC JWT that carries one of the configured admin scopes
      (see :func:`_oidc_admin_scope_names`). Scopes must be passed in
      by the caller (read off ``request.state.oidc_scopes`` which
      :func:`_require_auth` populates after validating the JWT).
    """
    if token is None:
        return False

    # Static admin token match
    if matches(token, read_credentials().admin_tokens):
        return True

    # OIDC scope match — empty tuple is a cheap no-op for non-JWT tokens.
    if oidc_scopes:
        admin_scopes = _oidc_admin_scope_names()
        if any(s in admin_scopes for s in oidc_scopes):
            return True
    return False


def _api_key_has_admin_scope(token: str | None) -> bool:
    """Return True when an mmk_* key carries the admin scope."""
    if token is None or not (token.startswith("mmk_live_") or token.startswith("mmk_test_")):
        return False
    record = _resolve_api_key_store_record(token)
    if record is None:
        return False
    scopes: list[str] = record.get("scopes", [])
    # One definition, no fallback: mind_mem.scopes has no dependencies, so a
    # REST-only install resolves it without the MCP extra. A duplicated literal here would silently diverge the day either copy changes.
    from ..scopes import ADMIN_SCOPES

    return bool(set(scopes) & ADMIN_SCOPES)


# --------------------------------------------------------------------------- FastAPI dependencies
# ---------------------------------------------------------------------------


def _require_auth(
    request: Request,
    token: Annotated[str | None, Depends(_extract_bearer)],
) -> str | None:
    """Dependency: require valid bearer/API-key token when auth is configured.

    Sets the ``current_agent_id`` contextvar so audit records carry the
    authenticated identity. Also stashes any OIDC scopes from the
    validated JWT on ``request.state.oidc_scopes`` for
    :func:`_require_admin` to consult — ContextVar writes inside sync
    deps don't propagate back to the request context, so request.state
    is the authoritative handoff.
    """
    try:
        valid, agent_id, oidc_scopes = _verify_bearer(
            token,
            allow_unauthenticated=_request_allows_local_anonymous(request),
        )
    except APIKeyStoreUnavailable as exc:
        # The credential may well be valid; we cannot tell. 401 would blame the caller for an operator-side failure (and send them
        # off rotating a working key).
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key store unavailable",
        ) from exc
    if not valid:
        # Counted by the peer address only, apart from the budget of any credential: the holder of a good one is not locked out.
        _enforce_rate_limit(f"refused:{_rate_limit_bucket(request, None)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    current_agent_id.set(agent_id)
    request.state.oidc_scopes = oidc_scopes
    # This is a request-local default for downstream observed MCP callables.
    # A valid bearer must never inherit an ambient process-wide admin scope;
    # the admin dependency upgrades this state only after its own decision.
    request.state.mindmem_authenticated_scope = "user"
    # The ``.set`` above does not reach the endpoint: FastAPI runs this sync dependency in a threadpool worker under a *copy* of the
    # request context, so the assignment dies with the worker frame. That is why every REST-driven governed write recorded its actor as
    # "system" no matter who called. Record it on the two objects both frames genuinely share instead — the Request, and the audit
    # context the middleware bound — and let ``_acting_as`` re-establish the ContextVar inside the endpoint's own frame, where the write
    # actually happens.
    request.state.mindmem_authenticated_agent = agent_id
    # No credential is configured, so none was compared, and the deployment
    # explicitly allowed that (loopback opt-in). Whether the caller sent a
    # bearer says nothing here, and the flag is never inferred from the agent NAME.
    request.state.mindmem_unauthenticated = not auth_is_configured()
    _audit_ctx.record_authenticated_agent(agent_id)
    return token


def _admin_gate_is_configured() -> bool:
    """Return True when :func:`_require_admin` must enforce admin scope.

    Deliberately composed from :func:`_auth_is_configured` — the
    predicate the startup bind gate uses — rather than restating the
    list of mechanisms. The two *were* written out separately and
    drifted: the bind gate counted ``MIND_MEM_API_KEY_DB`` and this one
    did not, so an API-key-only deployment started as "authenticated,
    bind allowed" while every admin endpoint ran with its scope check
    skipped. Any valid low-privilege ``mmk_*`` key could then mint
    itself an admin key through ``POST /v1/admin/api_keys``. Composing
    the predicates makes that class of drift impossible: a mechanism
    added to the bind gate can never go missing here.

    The extra ``is not None`` terms are a fail-closed superset covering
    present-but-empty misconfiguration (e.g. ``OIDC_ISSUER=""``), which
    the bind gate reads as "no auth" but which must still resolve the
    admin gate *closed*.
    """
    if _auth_is_configured():
        return True
    return (
        _check_token() is not None
        or os.environ.get("MIND_MEM_ADMIN_TOKEN") is not None
        or os.environ.get("MIND_MEM_API_KEY_DB") is not None
        or (os.environ.get("OIDC_ISSUER") is not None and os.environ.get("OIDC_AUDIENCE") is not None)
    )


def _require_admin(
    request: Request,
    token: Annotated[str | None, Depends(_require_auth)],
) -> str | None:
    """Dependency: require admin-scope token (bearer, mmk_*, or OIDC JWT).

    The gate is enforced whenever *any* auth mechanism is configured —
    ``MIND_MEM_TOKENS``/``MIND_MEM_TOKEN`` (user-tier), ``MIND_MEM_ADMIN_TOKEN`` (static
    admin), ``MIND_MEM_API_KEY_DB`` (per-agent ``mmk_*`` keys), or OIDC
    (``OIDC_ISSUER`` + ``OIDC_AUDIENCE``) — see
    :func:`_admin_gate_is_configured`. Using ``_check_token()`` alone
    (MIND_MEM_TOKEN) was wrong: a deployment that skips MIND_MEM_TOKEN
    but sets MIND_MEM_ADMIN_TOKEN would silently bypass the admin
    check. Same bug applied pre-v3.2.1 for OIDC-only deployments, and
    again for API-key-only deployments until the two configuration
    predicates were composed instead of duplicated.
    """
    if _admin_gate_is_configured():
        oidc_scopes: tuple[str, ...] = getattr(request.state, "oidc_scopes", ())
        is_admin = _has_admin_scope(token, oidc_scopes=oidc_scopes) or _api_key_has_admin_scope(token)
        if not is_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin scope required",
            )
        request.state.mindmem_authenticated_scope = "admin"
    return token


@contextmanager
def _acting_as(request: Request):  # type: ignore[no-untyped-def]
    """Run the block with the request's authenticated identity in scope.

    ``governance_gate._current_agent()`` is
    :func:`mind_mem.audit_context.current_agent`, which reads
    :data:`current_agent_id`;
    it is the fallback an admission takes when its caller passes no
    explicit ``actor``. :func:`_require_auth` cannot set that ContextVar
    usefully — it runs in its own threadpool frame, so the assignment
    dies there — which is why the value was never in scope for anything
    the endpoint called. The endpoint re-establishes it here, in the
    frame that performs the work, and everything called synchronously
    from it, however deep, sees it.

    Scope of the claim, stated plainly: every in-tree gate caller that
    the three governance endpoints reach today passes an explicit actor
    naming the *mechanism* (``capture``, ``apply_engine``, ``intel_scan``),
    so this is defence in depth rather than the live attribution path for
    those three. The principal behind the request is recorded separately
    and non-optionally, by :func:`_request_provenance`, in the block's own
    ``ActorId``/``Purpose`` provenance fields. What this fixes is that a
    caller which *omits* the actor — ``mcp.tools.graph``'s
    ``admit_proposal(actor="")`` is one — attributed the write to
    ``"system"`` no matter who was authenticated.

    Falls back to the audit context bound by the middleware, which the
    dependency mutated with the same identity, and finally to leaving the
    ContextVar alone: an unauthenticated deployment keeps recording
    exactly what it recorded before.
    """
    agent = getattr(request.state, "mindmem_authenticated_agent", None)
    if not agent:
        ctx = _audit_ctx.current_audit_context()
        agent = ctx.agent_authenticated if ctx is not None else None
    if not agent or agent == _UNIDENTIFIED:
        # Nothing identified the caller, so leave the ContextVar exactly as
        # it was: an unauthenticated deployment keeps attributing writes the way it did before this existed.
        yield None
        return
    # The middleware's log bindings were snapshotted before auth ran, so the
    # resolved identity is pushed here rather than backfilled into a frame
    # that has already been copied.  Carry the authenticated REST decision
    # alongside it so an ambient MIND_MEM_SCOPE cannot elevate or deny this request inside the observed MCP callable.
    scope = getattr(request.state, "mindmem_authenticated_scope", None)
    from mind_mem.mcp.infra.acl import bind_transport_auth

    reset = current_agent_id.set(agent)
    try:
        with _audit_ctx.log_scope(agent=agent):
            if scope:
                with bind_transport_auth(principal=agent, scope=scope):
                    yield agent
            else:
                yield agent
    finally:
        current_agent_id.reset(reset)


def _refuse_if_denied(parsed: Any) -> Any:
    """Turn the tool path's ``namespace access denied`` answer into a 403."""
    if isinstance(parsed, dict) and parsed.get("error") == "namespace access denied":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="namespace access denied")
    return parsed


@contextmanager
def _reading_as(request: Request):  # type: ignore[no-untyped-def]
    """Run a READ endpoint's tool call as the authenticated principal.

    ``_require_auth`` authenticates in a threadpool frame whose ContextVar
    writes die with it, so a read endpoint that called its MCP tool bare ran
    the tool as an UNBOUND caller: workspace-wide, past the namespace ACL the
    same user hits through the MCP transport. This binds the decision the
    dependency recorded on the request -- principal and scope -- around the
    tool body, so the tool path's own ACL and admission checks apply
    unchanged.

    Fail closed: if the request carries no usable authentication decision (a
    route missing its auth dependency, a principal that is not a valid
    namespace id) the read is refused with 403; it is never run unbound. The
    one unbound case is the explicit loopback opt-in, where no credential exists.
    """
    if getattr(request.state, "mindmem_unauthenticated", None) is True:
        # The loopback opt-in authenticates nobody, so every request would read
        # as the unbound workspace-level caller. That is only coherent while no
        # per-agent namespace ACL exists; once one does, serving the read would
        # return what the namespace ACL denies. Refuse, as the stdlib HTTP and
        # gRPC transports do. This is deliberately NOT an operator override:
        # configure authentication (a token or API key maps to a principal) to read under an ACL.
        from mind_mem.mcp.infra.workspace import _workspace
        from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL, namespace_acl_configured

        if namespace_acl_configured(_workspace()):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=WORKSPACE_LEVEL_TRANSPORT_REFUSAL)
        yield None
        return
    agent = getattr(request.state, "mindmem_authenticated_agent", None)
    scope = getattr(request.state, "mindmem_authenticated_scope", None)
    if not agent or agent == _UNIDENTIFIED or scope not in {"admin", "user"}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="caller identity could not be determined")
    from mind_mem.namespaces import InvalidAgentIdError, _validate_agent_id

    try:
        _validate_agent_id(agent)
    except InvalidAgentIdError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="caller identity is not a valid namespace principal") from exc
    with _acting_as(request) as bound:
        yield bound


def _request_provenance(request: Request) -> dict[str, str]:
    """``actor_id`` / ``purpose`` to stamp on a proposal from this request.

    The actor recorded is the identity the server *authenticated*, never
    the ``X-MindMem-Actor`` header, whenever one is available — a
    provenance field filled from an unauthenticated claim is worse than
    an empty one, because it reads like a fact. The claimed actor is used
    only when the deployment authenticated nobody (loopback / opt-in
    unauthenticated mode), where a claim is all that exists.

    Both keys are empty strings when there is nothing to say, which is
    what ``propose_update`` already treats as "field absent" — so a
    caller that sends no headers to an unauthenticated server writes the
    exact block it wrote before.
    """
    ctx = _audit_ctx.current_audit_context()
    authenticated = getattr(request.state, "mindmem_authenticated_agent", None)
    if not authenticated and ctx is not None:
        authenticated = ctx.agent_authenticated
    if authenticated == _UNIDENTIFIED:
        # ``_verify_bearer`` answers "anonymous" for the loopback opt-in deployment, where nobody was identified. Stamping that string on
        # a block would read like an identity; it is the absence of one, so
        # an unauthenticated server keeps writing the block it always wrote.
        authenticated = None
    claimed = ctx.actor_claimed if ctx is not None else ""
    purpose = ctx.purpose if ctx is not None else ""
    return {"actor_id": authenticated or claimed or "", "purpose": purpose}


def _rate_limit_bucket(request: Request, token: str | None) -> str:
    """Pick the sliding-window bucket key for this request.

    A token identifies a client better than an address does (one client
    behind a proxy still gets its own bucket), so it wins when present.
    With no token there is nothing client-specific in
    :func:`_client_id_from_token` — it returns the constant
    ``"anonymous"`` — so the *address* is the only per-client signal left
    and must be used instead of collapsing every caller into one bucket.

    The old expression, ``_client_id_from_token(token) or
    request.client.host if request.client else "unknown"``, parsed as
    ``(_client_id_from_token(token) or request.client.host) if
    request.client else "unknown"``: `or` binds tighter than the
    conditional, and its left arm is never falsy, so the host branch was
    unreachable. Under
    ``MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST=1`` every caller shared
    the ``"anonymous"`` bucket, and one client's burst returned 429 to
    all the others — the starvation per-client buckets exist to prevent.
    """
    if token is not None:
        return _client_id_from_token(token)
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(bucket: str) -> None:
    """Raise 429 when *bucket* is over its sliding window."""
    limiter: SlidingWindowRateLimiter = _get_client_rate_limiter(bucket)
    allowed, retry_after = limiter.allow()
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(int(retry_after + 1))},
        )


def _rate_limit(request: Request, token: Annotated[str | None, Depends(_require_auth)]) -> None:
    """Dependency: enforce per-client sliding-window rate limit (auth required)."""
    unproven = getattr(request.state, "mindmem_unauthenticated", False)
    _enforce_rate_limit(_rate_limit_bucket(request, None if unproven else token))


def _public_rate_limit(request: Request) -> None:
    """Rate limit for routes that must stay reachable without a token.

    Same sliding window as :func:`_rate_limit`, but the bucket is always the
    peer address: no bearer was checked here, so a bearer is free text and
    would give each request a bucket of its own. It does not depend on :func:`_require_auth`, so an unauthenticated
    caller gets a 429 rather than a 401. Used by the liveness endpoint
    and by the OIDC callback, which is how a caller *becomes*
    authenticated and therefore cannot require a validated token.
    """
    _enforce_rate_limit(_rate_limit_bucket(request, None))


# --------------------------------------------------------------------------- Request models
# ---------------------------------------------------------------------------

_BACKEND_CHOICES = ("auto", "bm25", "hybrid")


class CreateAPIKeyRequest(BaseModel):
    """Request body for POST /v1/admin/api_keys."""

    agent_id: str = Field(..., min_length=1, max_length=128, description="Agent identifier")
    scopes: list[str] = Field(default_factory=list, description="Access scopes")
    expires_in_days: int = Field(90, ge=1, le=3650, description="Key validity in days")

    @field_validator("agent_id")
    @classmethod
    def _validate_agent_name(cls, v: str) -> str:
        return checked_key_name(v)


class RecallRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS, description="Search query")
    limit: int = Field(10, ge=1, le=200, description="Maximum number of results")
    active_only: bool = Field(False, description="Only return active (non-superseded) blocks")
    backend: str = Field("auto", description="Retrieval backend: auto | bm25 | hybrid")
    scoring_instant: str = Field(
        "",
        max_length=10,
        description=(
            "UTC date (YYYY-MM-DD) the recency layer scores against. Recall is deterministic "
            "given (corpus, config, scoring_instant); pass back the instant a previous run's "
            "attestation recorded to replay it. Empty means today in UTC."
        ),
    )
    intended_use: str = Field(
        "",
        max_length=32,
        description=(
            "What the answer will be used for: summary | answer | governed_write. When set, the response carries "
            "a first-class 'abstention' verdict (act / proceed_with_caution / do_not_act) whose band scales with the "
            "use -- a governed write needs more separation than a summary. Empty means no verdict unless the "
            "workspace opted in with recall.abstention.enabled."
        ),
    )

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, v: str) -> str:
        if v not in _BACKEND_CHOICES:
            raise ValueError(f"backend must be one of {_BACKEND_CHOICES}")
        return v

    @field_validator("intended_use")
    @classmethod
    def _validate_intended_use(cls, v: str) -> str:
        from mind_mem.recall_abstention import validate_intended_use

        return validate_intended_use(v) or ""


class ProposeUpdateRequest(BaseModel):
    block_type: str = Field(..., description="Block type: decision | task")
    statement: str = Field(..., min_length=1, max_length=500, description="The proposal statement")
    rationale: str = Field(
        "",
        max_length=2000,
        description="Written reason required for decisions and tasks: at least 8 non-whitespace characters",
    )
    tags: str = Field("", max_length=500, description="Comma-separated tags")
    confidence: str = Field("medium", description="Confidence level: low | medium | high")

    @field_validator("block_type")
    @classmethod
    def _validate_block_type(cls, v: str) -> str:
        if v not in ("decision", "task"):
            raise ValueError("block_type must be 'decision' or 'task'")
        return v

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, v: str) -> str:
        if v not in ("low", "medium", "high"):
            raise ValueError("confidence must be 'low', 'medium', or 'high'")
        return v


class ApproveApplyRequest(BaseModel):
    proposal_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^P-\d{8}-\d{3}$",
        description="Proposal ID in format P-YYYYMMDD-NNN",
    )
    dry_run: bool = Field(True, description="Dry-run (True) or commit (False)")
    proposal_digest: str | None = Field(
        None,
        pattern=r"^[0-9a-f]{32}$",
        description="Digest line of `mm review --show`: another stored proposal is refused",
    )


class RollbackProposalRequest(BaseModel):
    receipt_ts: str = Field(
        ...,
        min_length=15,
        max_length=18,
        pattern=r"^\d{8}-\d{6}(-\d{1,2})?$",
        description="Receipt timestamp in format YYYYMMDD-HHMMSS, or YYYYMMDD-HHMMSS-N for a second apply in one second",
    )
    reason: str = Field(
        ...,
        min_length=8,
        max_length=2000,
        description="Why this rollback is being performed. Required for audit trail (issue #510 / N-02).",
    )


# --------------------------------------------------------------------------- Workspace helper
# ---------------------------------------------------------------------------


def _active_workspace(workspace: str | None) -> str:
    if workspace:
        return os.path.abspath(workspace)
    from mind_mem.workspace_registry import selected_workspace

    return selected_workspace()  # the current folder only by the rule of the registry


def _set_workspace_env(workspace: str) -> None:
    """Export workspace so MCP tool functions resolve it.

    .. deprecated:: 3.2.1
        Kept for compatibility with existing callers. New code should
        wrap request handlers in :func:`mind_mem.mcp.infra.workspace.use_workspace`
        to avoid mutating process-global state. A FastAPI middleware in
        :func:`create_app` now sets a per-request ``ContextVar`` override
        which takes precedence over this env var.
    """
    os.environ["MIND_MEM_WORKSPACE"] = workspace


_SENSITIVE_LOG_KEYS = frozenset({"log", "traceback", "stack_trace", "exception"})


def _strip_sensitive_fields(data: Any) -> Any:
    """Recursively remove internal log/traceback fields before returning to clients.

    Prevents stack-trace-exposure (CodeQL py/stack-trace-exposure) by ensuring
    that fields carrying server-side diagnostic text never reach the wire.
    """
    if isinstance(data, dict):
        return {k: _strip_sensitive_fields(v) for k, v in data.items() if k not in _SENSITIVE_LOG_KEYS}
    if isinstance(data, list):
        return [_strip_sensitive_fields(item) for item in data]
    return data


def _parse_tool_json(raw: str) -> Any:
    """Parse JSON string returned by MCP tool functions.

    Strips internal diagnostic fields (log, traceback, etc.) so that
    server-side stack traces are never forwarded to REST callers. Output
    that is not JSON is not a tool envelope (an uncaught traceback, a stray
    print), so it is logged and replaced, never echoed.
    """
    from mind_mem.mcp.infra.reply_edge import public_reply

    try:
        parsed = json.loads(public_reply(raw))
    except (json.JSONDecodeError, TypeError):
        from mind_mem.observability import get_logger as _get_logger

        _get_logger("rest").warning("tool_output_not_json", output=str(raw)[:2000])
        return {"error": "tool returned an unreadable response; see the server log"}
    if isinstance(parsed, dict) and parsed.get("code") == REFUSAL_CODE:  # the tool's refusal body: answered as a 500
        raise StoreRefused.of_body(parsed)
    return _strip_sensitive_fields(parsed)


# --------------------------------------------------------------------------- App factory
# ---------------------------------------------------------------------------


# These four live above ``create_app`` rather than beside the launcher
# they otherwise belong to: the constructor consults them.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _auth_is_configured() -> bool:
    """Return True when at least one authentication mechanism is *usable*.

    The dependency-light :func:`auth_is_configured` owns the mechanism list
    and applies truthiness, matching the code that turns these variables into
    credentials. ``verify_token`` treats a blank ``MIND_MEM_TOKEN`` or
    ``MIND_MEM_TOKENS`` as no token at all.

    This gate used to test *presence* (``is not None``) for the two
    static tokens, so ``MIND_MEM_ADMIN_TOKEN=""`` — exported but empty —
    certified a routable bind as authenticated while no credential
    existed: :func:`_enforce_fail_closed` returned without raising and
    every subsequent request 401'd, because the constant-time compare
    could only match an empty bearer that ``HTTPBearer`` never produces.
    A gate must not certify a property it did not check, whichever
    direction the mismatch happens to fail in today.

    Note that :func:`_admin_gate_is_configured` deliberately keeps its
    extra ``is not None`` terms: that one is a fail-closed *superset*,
    so present-but-empty must still resolve the admin gate closed.
    """
    return auth_is_configured()


BIND_HOST_ENV = "MIND_MEM_BIND_HOST"


def _docs_enabled(host: str | None = None) -> bool:
    """Whether ``/docs``, ``/redoc`` and ``/openapi.json`` are served.

    N-13: the schema enumerates every route, including the admin ones,
    to any unauthenticated caller. On a loopback bind that is a
    development convenience worth keeping. On a routable bind, once the
    server is authenticated, it is free reconnaissance — so the docs go
    away and the API keeps working.

    ``MIND_MEM_API_DOCS=on|off`` overrides in both directions. With no
    known bind (``create_app`` called directly by a test or an ASGI
    factory) the docs stay on: there is nothing to judge, and silently
    dropping the schema would be a worse surprise than serving it.
    """
    override = os.environ.get("MIND_MEM_API_DOCS", "").strip().lower()
    if override in ("1", "true", "on", "yes"):
        return True
    if override in ("0", "false", "off", "no"):
        return False
    if host is None:
        host = os.environ.get(BIND_HOST_ENV, "").strip()
    if not host:
        return True
    if host.strip("[]").lower() in _LOOPBACK_HOSTS:
        return True
    return not _auth_is_configured()


_LOCAL_ANONYMOUS_CAPABILITY = object()


def _request_allows_local_anonymous(request: Request) -> bool:
    """Whether the checked launcher granted this application local access."""
    return getattr(request.app.state, "mindmem_local_anonymous_capability", None) is _LOCAL_ANONYMOUS_CAPABILITY


def create_app(
    workspace: str | None = None,
    *,
    _local_anonymous_capability: object | None = None,
) -> FastAPI:
    """Create and return the configured FastAPI application.

    Parameters
    ----------
    workspace:
        Absolute path to the mind-mem workspace.  When *None* the
        ``MIND_MEM_WORKSPACE`` environment variable is used, or the cwd by
        the rule of :mod:`mind_mem.workspace_registry`.

    A directly constructed application is fail-closed when no authentication
    is configured. The private capability is supplied only by :func:`run`
    after it validates an explicitly requested loopback-only deployment.
    """
    resolved_ws = _active_workspace(workspace)

    # Persist into env so tool functions see it even if called without context
    _set_workspace_env(resolved_ws)

    application = FastAPI(
        title="mind-mem REST API",
        description="REST API that mirrors the mind-mem MCP tool surface.",
        # The package version, not a hand-maintained constant: three
        # different versions used to be advertised at once (this string,
        # the health endpoint's "3.2.0", and the real package version),
        # so a client capability-gating on either number negotiated
        # against a value frozen years before the code it was talking to.
        version=_PACKAGE_VERSION,
        # N-13: gated — see _docs_enabled().
        docs_url="/docs" if _docs_enabled() else None,
        redoc_url="/redoc" if _docs_enabled() else None,
        openapi_url="/openapi.json" if _docs_enabled() else None,
    )
    application.state.mindmem_local_anonymous_capability = (
        _LOCAL_ANONYMOUS_CAPABILITY if _local_anonymous_capability is _LOCAL_ANONYMOUS_CAPABILITY else None
    )

    # ------------------------------------------------------------------
    # Per-request workspace scoping (v3.2.1)
    # ------------------------------------------------------------------
    #
    # Wrap every request in ``use_workspace`` so tool calls read the
    # workspace from a request-local ``ContextVar`` instead of mutating
    # ``os.environ`` on every handler. ContextVar is task-local under
    # asyncio and propagates through Starlette's thread pool for sync
    # handlers, so concurrent requests can no longer race on workspace
    # state (v3.2.0 audit finding → v3.2.1).
    @application.middleware("http")
    async def _scope_workspace(request: Request, call_next):  # type: ignore[no-untyped-def]
        with use_workspace(resolved_ws):
            return await call_next(request)

    # Audit-header propagation (roadmap v4.0.0 Group D). Each request
    # carries a server-assigned ``X-MindMem-Request-Id`` (UUID-4) for
    # log correlation; the client may set ``X-MindMem-Actor`` and
    # ``X-MindMem-Purpose`` to identify the calling agent + intent.
    # All three are echoed on the response so a downstream proxy /
    # SIEM can stitch traces without parsing the body. The values are
    # sanitised against CRLF / control-char injection (same pattern as
    # ``v4.federation._safe`` after alert #192) before they touch the
    # log or response headers.
    @application.middleware("http")
    async def _audit_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        # Capture raw presence-vs-absence on the request: an absent
        # client header should NOT echo a synthetic "anonymous" string
        # on the response (operators read header absence as
        # "unattributed", not as a literal value).
        raw_actor = request.headers.get("x-mindmem-actor")
        raw_purpose = request.headers.get("x-mindmem-purpose")

        ctx = _audit_ctx.context_from_headers(request.headers.get, transport="rest")
        request_id = ctx.request_id
        actor = ctx.actor_claimed or "anonymous"
        purpose = ctx.purpose
        # Stash on request.state for any downstream handler that wants
        # to record actor/purpose in the audit chain. ``actor`` defaults
        # to "anonymous" here so the chain has a stable string to record;
        # the response-echo path below uses the raw presence check.
        request.state.mindmem_request_id = request_id
        request.state.mindmem_actor = actor
        request.state.mindmem_purpose = purpose
        # Bind the same attribution where code that has never heard of
        # FastAPI can read it. This is what turns the three headers from
        # "parsed and echoed" into "propagated": the context object bound
        # here is the one ``_require_auth`` mutates with the authenticated
        # identity (a ContextVar set inside a threadpool-run sync
        # dependency would not survive), the one every governance
        # endpoint reads to attribute its write, and the one that feeds
        # the structured-log correlation id.
        with _audit_ctx.bind_audit_context(ctx):
            response = await call_next(request)
        # Echo on the response — operators stitch upstream logs by these.
        response.headers["X-MindMem-Request-Id"] = request_id
        if raw_actor and ctx.actor_claimed:
            response.headers["X-MindMem-Actor"] = ctx.actor_claimed
        if raw_purpose and purpose:
            response.headers["X-MindMem-Purpose"] = purpose
        return response

    # Outermost, so a refused request reaches neither the parser nor a route.
    application.add_middleware(BodyLimit)
    if application.state.mindmem_local_anonymous_capability is not None:
        application.add_middleware(OwnNameOnly)

    # ------------------------------------------------------------------
    # Global exception handler — prevent stack-trace-exposure (CodeQL py/stack-trace-exposure): unhandled
    # exceptions must never leak server-side tracebacks to REST callers. FastAPI's default 500 handler already
    # omits stack traces in non-debug mode, but we add an explicit handler here so CodeQL's taint analysis sees
    # a sanitisation point that breaks the data-flow from tool calls to the HTTP response body.
    # ------------------------------------------------------------------

    from fastapi.responses import JSONResponse as _JSONResponse

    from mind_mem.block_store import BlockStoreError as _BlockStoreError

    @application.exception_handler(_BlockStoreError)
    async def _answer_refusal(request: Request, exc: Exception) -> _JSONResponse:  # type: ignore[misc]
        """A refusal of the store: the code and the cause (never the path or the error text); any other store error: generic."""
        from mind_mem.storage.corpus_files import is_refusal
        from mind_mem.storage.refusal import refusal_body

        if not is_refusal(exc):
            return await _sanitise_unhandled(request, exc)
        from mind_mem.observability import get_logger as _get_logger

        _get_logger("rest").error("store_refused", path=str(request.url.path), error=str(exc))
        return _JSONResponse(status_code=500, content=refusal_body(exc))

    @application.exception_handler(RequestValidationError)
    async def _answer_invalid(request: Request, exc: Exception) -> _JSONResponse:  # type: ignore[misc]
        """The usual 422. The refused value is left out when JSON cannot write it: a lone surrogate, a number out of range."""
        errors = jsonable_encoder(exc.errors()) if isinstance(exc, RequestValidationError) else []
        try:
            return _JSONResponse(status_code=422, content={"detail": errors})
        except ValueError:  # UnicodeEncodeError is one
            named = [{key: error[key] for key in ("type", "loc", "msg") if key in error} for error in errors]
            return _JSONResponse(status_code=422, content={"detail": named})

    @application.exception_handler(Exception)
    async def _sanitise_unhandled(request: Request, exc: Exception) -> _JSONResponse:  # type: ignore[misc]
        """Return a generic 500 body — never echo exception messages or tracebacks."""
        from mind_mem.observability import get_logger as _get_logger

        _get_logger("rest").warning("unhandled_exception", path=str(request.url.path), error=type(exc).__name__)
        return _JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": "An unexpected error occurred. See server logs."},
        )

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    @application.get(
        "/v1/health",
        tags=["observability"],
        summary="Workspace health and schema version",
        # Deliberately reachable without a token — this is the liveness
        # probe, and an orchestrator that cannot call it restarts a
        # healthy server. It is rate limited by source address so it
        # cannot be used as a free amplifier, and the parts of the body
        # that describe the host (the workspace path and whether it
        # exists) are withheld from unauthenticated callers.
        dependencies=[Depends(_public_rate_limit)],
    )
    def health(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    ) -> JSONResponse:
        ws = _active_workspace(workspace)
        body: dict[str, Any] = {
            "_schema_version": MCP_SCHEMA_VERSION,
            "status": "ok",
            "schema_version": CURRENT_SCHEMA_VERSION,
            # The real package version. This was a hardcoded "3.2.0" that
            # had not moved since that release, so it could not even
            # distinguish a pre-v3.7.0 fail-OPEN server from the current
            # fail-closed one — while /openapi.json advertised a third,
            # different number for the same app.
            "api_version": _PACKAGE_VERSION,
        }
        token = str(credentials.credentials) if credentials is not None else None
        try:
            authenticated, _agent_id, _scopes = _verify_bearer(
                token,
                allow_unauthenticated=_request_allows_local_anonymous(request),
            )
        except APIKeyStoreUnavailable:
            authenticated = False
        if authenticated:
            from mind_mem.read_authz import namespace_acl_configured

            # Under a namespace ACL the caller is a namespaced principal, not
            # an operator: it gets the workspace name, never the host path.
            body["workspace"] = os.path.basename(os.path.abspath(ws)) if namespace_acl_configured(ws) else ws
            body["workspace_exists"] = os.path.isdir(ws)
        return JSONResponse(body)

    @application.get(
        "/v1/metrics",
        tags=["observability"],
        summary="Prometheus metrics exposition (requires prometheus_client)",
        # The default Prometheus registry includes `mcp_http_auth_failures`
        # — i.e. whether credential guessing is underway — plus workspace
        # and traffic shape. Unlike liveness, nothing needs this
        # anonymously, so it takes the authenticated limiter.
        dependencies=[Depends(_rate_limit)],
    )
    def metrics_endpoint() -> PlainTextResponse:
        try:
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # type: ignore[import-untyped]

            output = generate_latest()
            return PlainTextResponse(
                content=output.decode("utf-8") if isinstance(output, bytes) else output,
                media_type=CONTENT_TYPE_LATEST,
            )
        except ImportError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Prometheus metrics not available. Install: pip install 'mind-mem[otel]'",
            )

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    @application.post(
        "/v1/recall",
        tags=["recall"],
        summary="Search memory with BM25/hybrid backend",
        dependencies=[Depends(_rate_limit)],
    )
    def recall(request: Request, body: RecallRequest, _token: Annotated[str | None, Depends(_require_auth)]) -> Any:
        from mind_mem.mcp.infra.workspace import _door_refusal
        from mind_mem.mcp.tools.recall import _recall_impl
        from mind_mem.storage.corpus_files import one_request

        with _reading_as(request), one_request():
            if (refused := _door_refusal("recall")) is not None:  # the door start: before the index is opened
                return _parse_tool_json(refused)
            raw = _recall_impl(
                query=body.query,
                limit=body.limit,
                active_only=body.active_only,
                backend=body.backend,
                scoring_instant=body.scoring_instant or None,
                intended_use=body.intended_use or None,
            )
        return _parse_tool_json(raw)

    @application.get(
        "/v1/block/{block_id}",
        tags=["recall"],
        summary="Retrieve a single block by ID",
        dependencies=[Depends(_rate_limit)],
    )
    def get_block(request: Request, block_id: str, _token: Annotated[str | None, Depends(_require_auth)]) -> Any:
        from mind_mem.mcp.tools.memory_ops import get_block as _get_block

        with _reading_as(request):
            raw = _get_block(block_id)
        parsed = _parse_tool_json(raw)
        if isinstance(parsed, dict) and parsed.get("error") == "namespace access denied":
            # Answered exactly like a miss: a distinct 403 would confirm that
            # the id exists in a namespace this caller may not read.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "_schema_version": MCP_SCHEMA_VERSION,
                    "block_id": block_id,
                    "found": False,
                    "error": f"Block {block_id} not found in any corpus file.",
                    "hint": "Check the block ID and ensure the workspace is initialized.",
                },
            )
        if isinstance(parsed, dict) and parsed.get("found") is False:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=parsed)
        return parsed

    # ------------------------------------------------------------------
    # Governance
    # ------------------------------------------------------------------

    @application.post(
        "/v1/propose_update",
        tags=["governance"],
        summary="Stage a new decision or task proposal",
        dependencies=[Depends(_rate_limit)],
    )
    def propose_update(
        request: Request,
        body: ProposeUpdateRequest,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> Any:
        from mind_mem.mcp.tools.governance import propose_update as _propose_update

        provenance = _request_provenance(request)
        with _acting_as(request):
            raw = _propose_update(
                block_type=body.block_type,
                statement=body.statement,
                rationale=body.rationale,
                tags=body.tags,
                confidence=body.confidence,
                actor_id=provenance["actor_id"],
                purpose=provenance["purpose"],
            )
        return _parse_tool_json(raw)

    @application.post(
        "/v1/approve_apply",
        tags=["governance"],
        summary="Apply a staged proposal (admin scope required)",
        dependencies=[Depends(_rate_limit)],
    )
    def approve_apply(
        request: Request,
        body: ApproveApplyRequest,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> Any:
        from mind_mem.mcp.tools.governance import approve_apply as _approve_apply

        with _acting_as(request):
            raw = _approve_apply(proposal_id=body.proposal_id, dry_run=body.dry_run, proposal_digest=body.proposal_digest)
        return _parse_tool_json(raw)

    @application.post(
        "/v1/rollback_proposal",
        tags=["governance"],
        summary="Rollback an applied proposal (admin scope required)",
        dependencies=[Depends(_rate_limit)],
    )
    def rollback_proposal(
        request: Request,
        body: RollbackProposalRequest,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> Any:
        from mind_mem.mcp.tools.governance import rollback_proposal as _rollback

        with _acting_as(request):
            raw = _rollback(receipt_ts=body.receipt_ts, reason=body.reason)
        return _parse_tool_json(raw)

    @application.get(
        "/v1/scan",
        tags=["governance"],
        summary="Run workspace integrity scan",
        dependencies=[Depends(_rate_limit)],
    )
    def scan(request: Request, _token: Annotated[str | None, Depends(_require_auth)]) -> Any:
        from mind_mem.mcp.tools.governance import scan as _scan

        with _reading_as(request):
            raw = _scan()
        return _refuse_if_denied(_parse_tool_json(raw))

    @application.get(
        "/v1/contradictions",
        tags=["governance"],
        summary="List detected contradictions with resolution analysis",
        dependencies=[Depends(_rate_limit)],
    )
    def list_contradictions(request: Request, _token: Annotated[str | None, Depends(_require_auth)]) -> Any:
        from mind_mem.mcp.tools.governance import list_contradictions as _list_contradictions

        with _reading_as(request):
            raw = _list_contradictions()
        return _refuse_if_denied(_parse_tool_json(raw))

    # ------------------------------------------------------------------
    # OIDC / SSO callback
    # ------------------------------------------------------------------

    @application.post(
        "/v1/auth/oidc/callback",
        tags=["auth"],
        summary="Exchange an OIDC access_token for a validated session",
        # This route intentionally has no auth dependency (it is how a
        # caller *becomes* authenticated), which made it the one endpoint
        # an anonymous party could use to drive an outbound IdP request
        # per HTTP request they sent. It is rate limited per client
        # instead, by source address — `_public_rate_limit` does not
        # require a token.
        dependencies=[Depends(_public_rate_limit)],
    )
    def oidc_callback(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    ) -> JSONResponse:
        """Validate an OIDC JWT supplied via ``Authorization: Bearer <token>``.

        When valid, returns the decoded claims so callers can confirm their
        identity was accepted.  Configure the issuer via ``OIDC_ISSUER``,
        ``OIDC_CLIENT_ID``, ``OIDC_AUDIENCE`` environment variables.
        """
        oidc_issuer = os.environ.get("OIDC_ISSUER")
        oidc_client_id = os.environ.get("OIDC_CLIENT_ID", "")
        oidc_client_secret = os.environ.get("OIDC_CLIENT_SECRET", "")
        oidc_audience = os.environ.get("OIDC_AUDIENCE", "")

        if not oidc_issuer:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="OIDC not configured (set OIDC_ISSUER, OIDC_CLIENT_ID, OIDC_AUDIENCE)",
            )
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            from mind_mem.api.auth import AuthError  # noqa: PLC0415

            provider = _oidc_provider(oidc_issuer, oidc_client_id, oidc_client_secret, oidc_audience)
            claims = provider.verify(credentials.credentials)
            scopes = provider.extract_scopes(claims)
            agent_id = oidc_principal(claims)
            if agent_id is None:
                raise AuthError("the token has no subject of its own", code="invalid_token")
            current_agent_id.set(agent_id)
        except AuthError as exc:
            from mind_mem.observability import get_logger as _get_logger

            # The cause names the provider and the audience, so it goes to the operator's log only.
            _get_logger("rest").warning("oidc_token_refused", code=exc.code, error=str(exc))
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="The bearer token was not accepted",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        return JSONResponse({"authenticated": True, "agent_id": agent_id, "scopes": scopes})

    # ------------------------------------------------------------------
    # Admin: per-agent API key management
    # ------------------------------------------------------------------

    @application.post(
        "/v1/admin/api_keys",
        tags=["admin"],
        summary="Create a new per-agent API key (admin scope required)",
    )
    def create_api_key(
        request: Request,
        body: CreateAPIKeyRequest,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> JSONResponse:
        from mind_mem.compliance.door_screen import screened
        from mind_mem.compliance.text_screen import TextRefused
        from mind_mem.mcp.infra.workspace import _workspace

        store = _require_api_key_store()
        try:  # the names of a key stay on disk: v4.redaction decides, as for each other storing call
            screened(_workspace(), "rest.create_api_key", {"agent_id": body.agent_id, "scopes": body.scopes})
        except TextRefused as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
        raw_key = store.create(
            agent_id=body.agent_id,
            scopes=body.scopes,
            expires_in_days=body.expires_in_days,
            issued_by=getattr(request.state, "mindmem_authenticated_agent", ""),
        )
        return JSONResponse(
            {"key": raw_key, "agent_id": body.agent_id, "scopes": body.scopes},
            status_code=status.HTTP_201_CREATED,
        )

    @application.get(
        "/v1/admin/api_keys",
        tags=["admin"],
        summary="List API keys (admin scope required)",
    )
    def list_api_keys(
        _token: Annotated[str | None, Depends(_require_admin)],
        agent_id: str = "",
    ) -> JSONResponse:
        store = _require_api_key_store()
        keys = store.list_keys(agent_id=agent_id)
        return JSONResponse({"keys": keys})

    @application.delete(
        "/v1/admin/api_keys/{key_id}",
        tags=["admin"],
        summary="Revoke an API key (admin scope required)",
    )
    def revoke_api_key(
        key_id: str,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> JSONResponse:
        store = _require_api_key_store()
        revoked = store.revoke(key_id)
        if not revoked:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"API key not found or already revoked: {key_id}",
            )
        return JSONResponse({"revoked": True, "key_id": key_id})

    @application.post(
        "/v1/admin/api_keys/{key_id}/rotate",
        tags=["admin"],
        summary="Rotate an API key — revoke old, issue new (admin scope required)",
    )
    def rotate_api_key(
        request: Request,
        key_id: str,
        _token: Annotated[str | None, Depends(_require_admin)],
    ) -> JSONResponse:
        store = _require_api_key_store()
        try:
            new_key = store.rotate(key_id, issued_by=getattr(request.state, "mindmem_authenticated_agent", ""))
        except KeyRevokedError:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"API key is revoked: {key_id}")
        except ReservedKeyNameError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"API key not found: {key_id}",
            )
        return JSONResponse({"key": new_key, "rotated_from": key_id})

    return application


# ---------------------------------------------------------------------------
# Default application instance (used by `mm serve` and in tests)
# ---------------------------------------------------------------------------

app: FastAPI


def __getattr__(name: str) -> Any:
    """Build ``app`` at its first use: an import of this module chooses no workspace and changes no variable."""
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global app
    app = create_app()
    return app


# ---------------------------------------------------------------------------
# Convenience launcher
# ---------------------------------------------------------------------------


def _enforce_fail_closed(host: str, allow_unauthenticated_localhost: bool) -> object | None:
    """v3.7.0 H4: refuse to bind a network port without authentication.

    Raises :class:`SystemExit` with a structured message when:

    * No auth is configured AND ``--allow-unauthenticated-localhost``
      is not set → unauthenticated bind is forbidden.
    * ``--allow-unauthenticated-localhost`` is set BUT ``host`` is not
      a loopback interface → routable unauthenticated bind is forbidden.

    Returns the opaque application capability for a validated anonymous-local
    deployment, or ``None`` when configured authentication will be used.
    """
    if _auth_is_configured():
        return None
    if not allow_unauthenticated_localhost:
        raise SystemExit(
            "mind-mem REST: refusing to start without authentication.\n"
            "  Set MIND_MEM_TOKEN, MIND_MEM_TOKENS, MIND_MEM_ADMIN_TOKEN, MIND_MEM_API_KEY_DB,\n"
            "  or OIDC_ISSUER+OIDC_AUDIENCE — or pass\n"
            "  --allow-unauthenticated-localhost to bind 127.0.0.1 only."
        )
    if host not in _LOOPBACK_HOSTS:
        raise SystemExit(
            "mind-mem REST: --allow-unauthenticated-localhost requires a loopback bind.\n"
            f"  Refusing to listen on host={host!r} without auth.\n"
            "  Use --host 127.0.0.1 (or localhost / ::1)."
        )
    return _LOCAL_ANONYMOUS_CAPABILITY


def _floored_uvicorn_config(
    server_app: Any,
    host: str,
    port: int,
    *,
    tls_certfile: str,
    tls_keyfile: str | None,
    tls_keyfile_password: str | None,
    tls_client_ca: str | None,
) -> Any:
    """Return a loaded uvicorn ``Config`` whose TLS context carries the floor.

    uvicorn builds its listener context with ``ssl.SSLContext(ssl_version)``
    and never touches ``minimum_version``, so its default listener happily
    completes a TLS 1.2 handshake. The floor is raised here, on the context
    object uvicorn will hand to the socket, **before** ``Server.run`` binds
    anything — so a peer that can only speak TLS 1.2 fails the handshake and
    there is no connection to inspect afterwards. Nothing in this path reads
    ``SSLSocket.version()`` and logs a complaint; by then the request has
    already been served.

    ``config.load()`` is called here rather than left to ``Server.run``,
    which is what makes the context exist early enough to floor. ``run``
    checks ``config.loaded`` and does not redo it.

    Raises:
        TlsFloorUnavailable: this interpreter cannot enforce TLS 1.3, or
            uvicorn produced no context for a TLS bind. Either way the
            server does not start.
    """
    import ssl as _ssl

    import uvicorn  # type: ignore[import-untyped]

    from mind_mem.v4.tls_floor import TlsFloorUnavailable, apply_floor, context_meets_floor

    config = uvicorn.Config(
        server_app,
        host=host,
        port=port,
        **uvicorn_options(host),
        ssl_certfile=tls_certfile,
        ssl_keyfile=tls_keyfile,
        ssl_keyfile_password=tls_keyfile_password,
        ssl_ca_certs=tls_client_ca,
        ssl_cert_reqs=int(_ssl.CERT_REQUIRED) if tls_client_ca else int(_ssl.CERT_NONE),
    )
    config.load()
    ctx = getattr(config, "ssl", None)
    if ctx is None:
        raise TlsFloorUnavailable("uvicorn built no SSL context for a TLS bind; refusing to start a listener whose floor cannot be set")
    apply_floor(ctx)
    if not context_meets_floor(ctx):  # pragma: no cover - apply_floor already read back
        raise TlsFloorUnavailable("uvicorn's SSL context does not carry the TLS 1.3 floor after it was applied")
    return config


def run(
    host: str = "127.0.0.1",
    port: int = 8080,
    workspace: str | None = None,
    *,
    allow_unauthenticated_localhost: bool = False,
    tls_certfile: str | None = None,
    tls_keyfile: str | None = None,
    tls_keyfile_password: str | None = None,
    tls_client_ca: str | None = None,
) -> None:
    """Launch the REST API with uvicorn.

    Parameters
    ----------
    host:
        Interface to bind (default ``127.0.0.1``).
    port:
        TCP port (default ``8080``).
    workspace:
        mind-mem workspace path; falls back to ``MIND_MEM_WORKSPACE`` or cwd.
    allow_unauthenticated_localhost:
        v3.7.0 H4: explicit operator opt-in to skip authentication.
        Permitted only when ``host`` is a loopback interface; routable
        binds without auth are refused at startup.
    tls_certfile, tls_keyfile, tls_keyfile_password:
        Serve HTTPS directly instead of behind a terminating proxy. When
        ``tls_certfile`` is given the listener is built with the TLS 1.3
        floor already on its context (roadmap v4.0.0 Group D) — a TLS 1.2
        peer cannot complete a handshake. Omitting them keeps the plain
        ``uvicorn.run`` path exactly as it was.
    tls_client_ca:
        Require client certificates signed by this CA (mutual TLS). This
        is the recommended way to bind a peer's identity. Certificate
        pinning is the outbound half of the same question and lives on
        the client (``FederationClient(..., pinned_pubkey_sha256=...)``),
        opt-in — see :data:`mind_mem.v4.tls_floor.CERT_PINNING_DECISION`.
    """
    try:
        import uvicorn  # type: ignore[import-untyped]
    except ImportError as err:  # pragma: no cover
        raise ImportError("uvicorn is required to run the REST API server. Install: pip install 'mind-mem[api]'") from err

    if tls_keyfile and not tls_certfile:
        raise ValueError("tls_keyfile was given without tls_certfile; a TLS listener needs the certificate chain too")
    if tls_client_ca and not tls_certfile:
        raise ValueError("tls_client_ca requires tls_certfile: mutual TLS is a property of a TLS listener")

    local_anonymous_capability = _enforce_fail_closed(host, allow_unauthenticated_localhost)
    from mind_mem.acl_file import log_start_acl_events
    from mind_mem.apply_settle import settle_at_start
    from mind_mem.observability import get_logger as _get_logger

    settle_at_start(_active_workspace(workspace))  # a killed apply is undone before the first answer
    log_start_acl_events(_active_workspace(workspace), _get_logger("rest"), anonymous=local_anonymous_capability is not None)
    say_ignored_token()
    # N-13: create_app() has no view of the bind, so publish it here.
    os.environ[BIND_HOST_ENV] = host

    server_app = create_app(
        workspace,
        _local_anonymous_capability=local_anonymous_capability,
    )
    if tls_certfile is None:
        uvicorn.run(server_app, host=host, port=port, **uvicorn_options(host))
        return
    config = _floored_uvicorn_config(
        server_app,
        host,
        port,
        tls_certfile=tls_certfile,
        tls_keyfile=tls_keyfile,
        tls_keyfile_password=tls_keyfile_password,
        tls_client_ca=tls_client_ca,
    )
    tls_server(config).run()  # as uvicorn.Server, with the limits of a connection from its first byte

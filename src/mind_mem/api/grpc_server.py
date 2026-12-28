"""gRPC wire protocol for mind-mem (v4.0 prep).

REST (FastAPI) is fine for interactive clients, but service-to-service
callers in a cluster want lower-latency typed RPCs. This module is a
minimal gRPC stub that exposes the same recall / governance surface
as the REST layer.

Design notes:
* Protocol shape is defined inline as typed dataclasses and *they are
  the schema of record*. This repo ships no ``.proto`` file and no
  generated code; an operator who wants real protobufs mirrors these
  dataclasses by hand and drops the protoc output in as
  ``mind_mem.api.grpc_generated`` (see :func:`serve`).
* No grpcio dependency at import time. The handler functions are
  plain Python and take dicts; a thin gRPC servicer adapts them in
  :func:`serve` when grpcio is available.
* **Static tokens only, and no tenant routing.** When a static token is
  configured (:mod:`mind_mem.credentials`, the set of every door) the
  servicer asks for it in the ``authorization`` (``Bearer <token>``) or
  ``x-mindmem-token`` metadata of ``Recall`` and ``Governance``, and the
  call runs with that token's principal and scope. With none configured no
  credential is asked. API keys and OIDC tokens are not read here. The
  transport never enters ``mcp.infra.workspace.use_workspace`` — every call
  resolves the process-wide workspace. ``tenant_id`` is consequently
  *rejected* rather than accepted and silently served from the wrong corpus
  (see :func:`handle_recall` and :func:`handle_governance`), and
  :func:`serve` binds loopback only — and now *enforces* it:
  a non-loopback ``MIND_MEM_GRPC_HOST`` is refused unless the operator
  sets ``MIND_MEM_GRPC_ALLOW_INSECURE_BIND=true``, mirroring the REST
  layer's fail-closed bind check.

There is no ``mm`` subcommand for this surface. An operator starts it
in their own process::

    python -c "from mind_mem.api.grpc_server import serve; serve(50051)"

or, under their own supervision (systemd, a k8s Deployment), imports
the handler functions and binds them in their own server loop.
Requires ``grpcio``, which mind-mem does not depend on.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple

from mind_mem import audit_context as _audit_ctx
from mind_mem.approval_identity import ADMIN_PRINCIPAL
from mind_mem.credentials import read_credentials, static_token_variable_set
from mind_mem.observability import get_logger
from mind_mem.path_redact import public_cause

_log = get_logger("grpc_server")

#: Why a populated ``tenant_id`` is refused instead of ignored. This transport
#: has no per-tenant routing: it never enters ``use_workspace``, so every call
#: resolves the one process-wide workspace. Accepting the field and dropping it
#: would answer a scoped request from an unscoped corpus — and answer it with
#: ``ok``. Fail closed until real routing exists.
TENANT_UNSUPPORTED = (
    "tenant_id is not supported by the gRPC transport: it performs no "
    "per-tenant routing and would serve the request from the process-wide "
    "workspace. Omit tenant_id, or use a transport that scopes the workspace."
)


def _reject_unsupported_tenant(tenant_id: str | None) -> None:
    """Raise if the caller asked for a tenant this transport cannot honour."""
    if tenant_id:
        raise ValueError(TENANT_UNSUPPORTED)


# --------------------------------------------------------------------------- Audit-header propagation (roadmap v4.0.0 Group D)
# ---------------------------------------------------------------------------


#: The answer to an RPC that does not present an active token while one is configured.
UNAUTHENTICATED = "missing or invalid token"


def _presented_token(context: Any) -> str:
    """The token in the metadata of an RPC: ``x-mindmem-token``, else an ``authorization`` bearer."""
    getter = getattr(context, "invocation_metadata", None)
    metadata = {str(k).lower(): v for k, v in (getter() or ()) if isinstance(v, str)} if getter else {}
    scheme, _, bearer = metadata.get("authorization", "").partition(" ")
    return metadata.get("x-mindmem-token") or (bearer if scheme.lower() == "bearer" else "")


@contextmanager
def authenticated_call(context: Any) -> Iterator[None]:
    """Admit one RPC by the shared credential check, and run it as that principal.

    With no static token variable set this is a no-op, as before. Otherwise
    the call needs an active token: an ``abort`` of the servicer context when
    it has one, else :class:`PermissionError`.
    """
    if not static_token_variable_set():
        yield
        return
    principal = read_credentials().principal(_presented_token(context))
    if not principal:
        abort = getattr(context, "abort", None)
        if abort is not None:
            import grpc  # type: ignore

            abort(grpc.StatusCode.UNAUTHENTICATED, UNAUTHENTICATED)
        raise PermissionError(UNAUTHENTICATED)
    from mind_mem.mcp.infra.acl import bind_transport_auth

    with bind_transport_auth(principal=principal, scope="admin" if principal == ADMIN_PRINCIPAL else "user"):
        _audit_ctx.record_authenticated_agent(principal)
        yield


def audit_context_from_metadata(metadata: Optional[Sequence[Tuple[str, Any]]]) -> "_audit_ctx.AuditContext":
    """Build a request-scoped audit context from gRPC invocation metadata.

    gRPC metadata keys are lowercase ASCII, which is already the shape
    :func:`mind_mem.audit_context.context_from_headers` looks up, so
    the same three names carry across both transports and one correlation
    id survives a REST-to-gRPC hop.

    Binary metadata (a ``-bin`` key, whose value is ``bytes``) is ignored
    rather than coerced: these three headers are text, and a ``bytes``
    value here means the caller sent something this transport does not
    define.

    Note what is deliberately absent: nothing here fills
    ``agent_authenticated``. This transport performs no authentication at
    all (see the module docstring), so every identity it sees is a claim,
    and recording a claim as an authenticated identity is how attribution
    becomes forgery.
    """
    pairs: dict[str, str] = {}
    for key, value in metadata or ():
        if isinstance(value, str):
            pairs[str(key).lower()] = value
    return _audit_ctx.context_from_headers(pairs.get, transport="grpc")


@contextmanager
def bind_call_context(context: Any) -> Iterator[Optional["_audit_ctx.AuditContext"]]:
    """Bind the audit context for one RPC, from its ``ServicerContext``.

    A servicer context that cannot produce metadata (a plain object in a
    test harness, a generated stub that passes ``None``) yields ``None``
    and binds nothing — the handler then behaves exactly as it did before
    this existed.
    """
    getter = getattr(context, "invocation_metadata", None)
    if getter is None:
        yield None
        return
    try:
        metadata = getter()
    except Exception:
        yield None
        return
    ctx = audit_context_from_metadata(metadata)
    with _audit_ctx.bind_audit_context(ctx):
        yield ctx


# ---------------------------------------------------------------------------
# Typed request / response dataclasses — shape the .proto mirrors.
# ---------------------------------------------------------------------------


@dataclass
class RecallRequest:
    query: str
    limit: int = 10
    active_only: bool = False
    backend: str = "auto"
    format: str = "blocks"  # or "bundle"
    tenant_id: str | None = None
    #: UTC date (``YYYY-MM-DD``) the recency layer scores against. Recall is
    #: deterministic given (corpus, config, scoring_instant); replaying an
    #: attested run means sending back the instant it recorded. Empty = today
    #: in UTC.
    scoring_instant: str = ""


@dataclass
class RecallResponse:
    payload: str  # JSON-encoded recall result (blocks or bundle)
    took_ms: float = 0.0


@dataclass
class GovernanceRequest:
    operation: str  # "propose" | "approve" | "rollback" | "scan"
    args: dict[str, Any] = field(default_factory=dict)
    tenant_id: str | None = None


@dataclass
class GovernanceResponse:
    ok: bool
    payload: str  # JSON-encoded result
    error: str | None = None


@dataclass
class HealthResponse:
    status: str
    workspace: str
    schema_version: str


# ---------------------------------------------------------------------------
# Handlers — pure Python, grpcio-free.
# ---------------------------------------------------------------------------


def _refuse_if_namespace_acl_configured() -> None:
    """Refuse a read when a per-agent namespace ACL exists.

    This transport performs no authentication and binds no principal, so every
    caller is workspace-level. That cannot honour a configured namespace ACL;
    failing closed is the only answer that does not bypass it.
    """
    from mind_mem.mcp.infra.workspace import _workspace
    from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL, namespace_acl_configured

    if namespace_acl_configured(_workspace()):
        raise PermissionError(WORKSPACE_LEVEL_TRANSPORT_REFUSAL)


def handle_recall(request: RecallRequest) -> RecallResponse:
    """Recall handler — delegates to the shared ``_recall_impl``.

    Pulled out of the servicer so the same function can be exercised
    from tests + reused by REST / MCP / gRPC transports.

    Raises:
        ValueError: If ``request.tenant_id`` is set. :class:`RecallResponse`
            has no error channel, so a request this transport cannot scope
            fails loudly rather than returning another tenant's corpus.
    """
    import time

    _reject_unsupported_tenant(request.tenant_id)
    _refuse_if_namespace_acl_configured()
    t0 = time.perf_counter()
    from mind_mem.mcp.infra.reply_edge import public_reply
    from mind_mem.mcp.infra.workspace import _door_refusal
    from mind_mem.mcp.tools.recall import _recall_impl
    from mind_mem.storage.corpus_files import one_request

    with one_request():
        payload = _door_refusal("recall") or _recall_impl(
            query=request.query,
            limit=request.limit,
            active_only=request.active_only,
            backend=request.backend,
            format=request.format,
            scoring_instant=request.scoring_instant or None,
        )
    took_ms = (time.perf_counter() - t0) * 1000.0
    return RecallResponse(payload=public_reply(payload), took_ms=round(took_ms, 3))


def handle_governance(request: GovernanceRequest) -> GovernanceResponse:
    """Route a governance op to the existing MCP tool impl.

    A populated ``tenant_id`` is refused (see :data:`TENANT_UNSUPPORTED`) —
    these operations mutate the governed corpus, so running them against the
    process-wide workspace because the requested tenant could not be honoured
    is the one outcome worth failing closed on.
    """
    import json

    if request.tenant_id:
        return GovernanceResponse(ok=False, payload="", error=TENANT_UNSUPPORTED)
    ops = {
        "propose": ("mind_mem.mcp.tools.governance", "propose_update"),
        "approve": ("mind_mem.mcp.tools.governance", "approve_apply"),
        "rollback": ("mind_mem.mcp.tools.governance", "rollback_proposal"),
        "scan": ("mind_mem.mcp.tools.governance", "scan"),
    }
    if request.operation not in ops:
        return GovernanceResponse(ok=False, payload="", error=f"unknown operation: {request.operation}")
    mod_name, fn_name = ops[request.operation]
    if request.operation == "scan":
        # The one read among the four: it summarises the root corpus.
        try:
            _refuse_if_namespace_acl_configured()
        except PermissionError as exc:
            return GovernanceResponse(ok=False, payload="", error=str(exc))
    try:
        import importlib

        from mind_mem.mcp.infra.reply_edge import public_reply

        mod = importlib.import_module(mod_name)
        fn: Callable[..., str] = getattr(mod, fn_name)
        payload = public_reply(fn(**request.args), request.args)
    except Exception as exc:
        return GovernanceResponse(ok=False, payload="", error=public_cause(exc))
    # Unwrap JSON-string responses so the caller gets typed access.
    try:
        parsed = json.loads(payload)
        ok = not (isinstance(parsed, dict) and "error" in parsed)
    except json.JSONDecodeError:
        ok = True
    return GovernanceResponse(ok=ok, payload=payload)


def handle_health() -> HealthResponse:
    from mind_mem.mcp.infra.constants import MCP_SCHEMA_VERSION
    from mind_mem.mcp.infra.workspace import _workspace

    # Basename only: the absolute path is a filesystem-layout disclosure to
    # every caller of an endpoint that needs no credential.
    return HealthResponse(
        status="ok",
        workspace=os.path.basename(os.path.abspath(_workspace())),
        schema_version=MCP_SCHEMA_VERSION,
    )


# ---------------------------------------------------------------------------
# Servicer adapter — only loaded when grpcio is installed.
# ---------------------------------------------------------------------------


def _build_servicer() -> Any:
    """Return a grpcio-compatible servicer. Raises on missing deps."""
    try:
        import grpc  # type: ignore  # noqa: F401
    except ImportError as exc:
        # 'grpcio' is not a mind-mem dependency and there is no extra that
        # pulls it in — name the package the operator actually installs.
        raise RuntimeError("mind-mem gRPC server requires 'grpcio'. Install with: pip install grpcio") from exc

    # The real .proto-generated servicer classes live in
    # ``mind_mem.api.grpc_generated`` — shipped as a sibling package
    # with the operator's choice of protoc output. This function just
    # wraps our handler funcs into a dispatcher that package can call.
    class _Servicer:
        def Recall(self, request_dict: dict, context: Any) -> dict:
            with bind_call_context(context), authenticated_call(context):
                return handle_recall(RecallRequest(**request_dict)).__dict__

        def Governance(self, request_dict: dict, context: Any) -> dict:
            with bind_call_context(context), authenticated_call(context):
                return handle_governance(GovernanceRequest(**request_dict)).__dict__

        def Health(self, request_dict: dict, context: Any) -> dict:
            with bind_call_context(context):
                return handle_health().__dict__

    return _Servicer()


def _register_generated_services(server: Any, servicer: Any) -> bool:
    """Mount the operator-supplied generated servicer on ``server``.

    ``mind_mem.api.grpc_generated`` is not shipped by this package — it is
    the protoc output an operator drops in alongside it — so its absence is
    a supported state, not an error. It is *not* a silent one: without it
    the server binds a port and answers ``UNIMPLEMENTED`` to every RPC, and
    nothing on the server side would otherwise say why.

    Returns:
        True when services were registered, False when the generated
        package is absent.
    """
    try:
        from mind_mem.api import grpc_generated  # type: ignore
    except ImportError as exc:
        _log.warning(
            "grpc_generated_missing",
            detail=str(exc),
            effect="no services registered — every RPC will answer UNIMPLEMENTED",
            remedy="generate protoc output from the dataclasses in this module and install it as mind_mem.api.grpc_generated",
        )
        return False
    grpc_generated.register(server, servicer)
    return True


_GRPC_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _enforce_grpc_bind(host: str) -> None:
    """Refuse a routable bind on this transport, which has no TLS.

    The REST layer refuses to open a network port without authentication
    (``rest._enforce_fail_closed``). This surface is strictly more
    exposed -- no TLS, no credential asked unless a static token is set, and
    ``approve``/``rollback`` reachable through ``**kwargs`` -- and yet the only thing standing
    against ``MIND_MEM_GRPC_HOST=0.0.0.0`` was a comment saying an
    operator "should" front it with TLS. Same mistake as REST, failing
    the opposite way.

    Loopback binds pass. Anything else requires
    ``MIND_MEM_GRPC_ALLOW_INSECURE_BIND=true``, so exposing the HITL gate
    to the network is something an operator states rather than something
    they reach by setting a hostname.
    """
    import os as _os

    if host.strip("[]").lower() in _GRPC_LOOPBACK_HOSTS:
        return
    if _os.environ.get("MIND_MEM_GRPC_ALLOW_INSECURE_BIND", "").strip().lower() in ("1", "true", "yes"):
        _log.warning("grpc_insecure_bind_acknowledged", host=host)
        return
    raise RuntimeError(
        f"mind-mem gRPC: refusing to bind {host!r}.\n"
        "  This transport has no TLS, and without a static token it asks for no\n"
        "  credential. It drives governance mutations (approve/rollback), so a\n"
        "  routable bind lets any reachable party defeat the HITL gate.\n"
        "  Use MIND_MEM_GRPC_HOST=127.0.0.1, or set\n"
        "  MIND_MEM_GRPC_ALLOW_INSECURE_BIND=true to accept that risk."
    )


def serve(port: int = 50051) -> None:
    """Start a blocking gRPC server on ``port``.

    Requires ``grpcio`` installed. Operators that prefer their own
    supervision (systemd, k8s Deployment) import the handler
    functions directly and bind them in their own server loop.

    There is no ``mm`` subcommand that calls this; see the module
    docstring for how to launch it.
    """
    servicer = _build_servicer()
    # Actual .serve-and-block happens in the operator's
    # grpc_generated adapter; we surface the servicer as the mount
    # point so they don't re-implement the handlers.
    import os as _os
    from concurrent import futures

    # Before grpc is even imported: a check that runs after
    # add_insecure_port would leave the socket listening.
    _enforce_grpc_bind(_os.environ.get("MIND_MEM_GRPC_HOST", "127.0.0.1"))

    from mind_mem.workspace_registry import exit_unless_selected

    exit_unless_selected("mind-mem-grpc")  # with no MIND_MEM_WORKSPACE the current folder is nobody's choice

    import grpc  # type: ignore

    from mind_mem.credentials import say_ignored_token

    say_ignored_token()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    # Real gRPC needs generated servicer classes. Since those are
    # operator-provided, a missing package is logged (not swallowed) and
    # the server still starts, so an operator running their own registration
    # against this process is unaffected.
    _register_generated_services(server, servicer)
    # Bind loopback by default, NOT [::] (all interfaces). This gRPC surface
    # has no TLS and drives governance mutations
    # (approve/rollback) via **kwargs, so exposing it network-wide lets any
    # reachable party defeat the HITL gate. Operators who genuinely need a
    # non-loopback bind must opt in explicitly via MIND_MEM_GRPC_HOST (and
    # should front it with TLS and set a token).
    host = _os.environ.get("MIND_MEM_GRPC_HOST", "127.0.0.1")
    server.add_insecure_port(f"{host}:{port}")
    server.start()
    server.wait_for_termination()


__all__ = [
    "TENANT_UNSUPPORTED",
    "_enforce_grpc_bind",
    "audit_context_from_metadata",
    "bind_call_context",
    "RecallRequest",
    "RecallResponse",
    "GovernanceRequest",
    "GovernanceResponse",
    "HealthResponse",
    "handle_recall",
    "handle_governance",
    "handle_health",
    "serve",
]

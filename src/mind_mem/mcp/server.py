"""FastMCP instance + ``main()`` entry point for the Mind-Mem MCP server.

This is the final seat of the v3.2.0 §1.2 decomposition
(docs/v3.2.0-mcp-decomposition-plan.md PR-final). Before this
step, both concerns lived inside the ``mcp_server.py`` monolith:

* construction of the ``FastMCP`` instance
* wiring every ``@mcp.resource`` + ``@mcp.tool`` onto it
* the CLI entry point (transport parsing, watcher, HTTP auth)

All three now live here; ``mcp_server.py`` is a deprecation-soft
re-export shim that keeps every historical import path working
while directing new code at ``mind_mem.mcp.*`` submodules.

Registration order matters only for resources vs tools (resources
are read-only, tools are mutating) — within each category the
order is cosmetic. We register resources first so tool logs
surface below them in trace output.
"""

from __future__ import annotations

from typing import Any, cast

from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

from mind_mem import __version__
from mind_mem.credentials import say_ignored_token
from mind_mem.data_marking import DATA_NOTE
from mind_mem.mcp import resources as _resources
from mind_mem.mcp.infra import anon_http
from mind_mem.mcp.infra.http_auth import (
    ALLOW_UNAUTH_ENV,
    _build_http_auth_tokens,
    _check_token,
    auth_is_configured,
    check_token_strength,
    live_token_map,
)
from mind_mem.mcp.infra.local_door import serve_local
from mind_mem.mcp.infra.raised_errors import RaisedErrorText
from mind_mem.mcp.infra.workspace import _workspace
from mind_mem.mcp.tools import (
    agent as _tools_agent,
)
from mind_mem.mcp.tools import (
    arch_mind as _tools_arch_mind,
)
from mind_mem.mcp.tools import (
    audit as _tools_audit,
)
from mind_mem.mcp.tools import (
    benchmark as _tools_benchmark,
)
from mind_mem.mcp.tools import (
    calibration as _tools_calibration,
)
from mind_mem.mcp.tools import (
    chat as _tools_chat,
)
from mind_mem.mcp.tools import (
    consolidation as _tools_consolidation,
)
from mind_mem.mcp.tools import (
    core as _tools_core,
)
from mind_mem.mcp.tools import (
    encryption as _tools_encryption,
)
from mind_mem.mcp.tools import (
    frames as _tools_frames,
)
from mind_mem.mcp.tools import (
    governance as _tools_governance,
)
from mind_mem.mcp.tools import (
    graph as _tools_graph,
)
from mind_mem.mcp.tools import (
    guardrails as _tools_guardrails,
)
from mind_mem.mcp.tools import (
    kernels as _tools_kernels,
)
from mind_mem.mcp.tools import (
    lineage as _tools_lineage,
)
from mind_mem.mcp.tools import (
    lint as _tools_lint,
)
from mind_mem.mcp.tools import (
    memory_ops as _tools_memory_ops,
)
from mind_mem.mcp.tools import (
    mic_map as _tools_mic_map,
)
from mind_mem.mcp.tools import (
    model as _tools_model,
)
from mind_mem.mcp.tools import (
    ontology as _tools_ontology,
)
from mind_mem.mcp.tools import (
    pipeline as _tools_pipeline,
)
from mind_mem.mcp.tools import (
    quality as _tools_quality,
)
from mind_mem.mcp.tools import (
    recall as _tools_recall,
)
from mind_mem.mcp.tools import (
    signal as _tools_signal,
)
from mind_mem.mcp.tools import (
    trajectory as _tools_trajectory,
)
from mind_mem.mcp.tools import (
    walkthrough_persona as _tools_walkthrough_persona,
)
from mind_mem.observability import get_logger

_log = get_logger("mcp_server")


def _noted(item: Any) -> Any:
    """*item* of a listing, with the data note at the end of its description."""
    description = item.description or ""
    if DATA_NOTE in description:
        return item
    return item.model_copy(update={"description": f"{description.rstrip()}\n\n{DATA_NOTE}".lstrip()})


class DataNote(Middleware):
    """Each tool and resource that a client is offered says that stored text in its reply is data.

    Added where the surface is listed, so a tool registered later has the note with no list to keep.
    """

    async def on_list_tools(self, context: Any, call_next: Any) -> Any:
        return [_noted(tool) for tool in await call_next(context)]

    async def on_list_resources(self, context: Any, call_next: Any) -> Any:
        return [_noted(resource) for resource in await call_next(context)]

    async def on_list_resource_templates(self, context: Any, call_next: Any) -> Any:
        return [_noted(template) for template in await call_next(context)]


mcp = FastMCP(
    name="mind-mem",
    version=__version__,
    instructions=(
        "Mind-Mem: persistent, auditable, contradiction-safe memory for coding agents. "
        "Use recall to search memory. Use propose_update to suggest changes (never writes "
        f"directly to source of truth). All proposals go through human review. {DATA_NOTE}"
    ),
    middleware=[RaisedErrorText(), DataNote()],
)


# Resources first, tools second — keeps trace output readable.
_resources.register(mcp)

_tools_recall.register(mcp)
_tools_guardrails.register(mcp)
_tools_frames.register(mcp)
_tools_audit.register(mcp)
_tools_core.register(mcp)
_tools_consolidation.register(mcp)
_tools_ontology.register(mcp)
_tools_agent.register(mcp)
_tools_graph.register(mcp)
_tools_signal.register(mcp)
_tools_governance.register(mcp)
_tools_arch_mind.register(mcp)
_tools_encryption.register(mcp)
_tools_benchmark.register(mcp)
_tools_memory_ops.register(mcp)
_tools_kernels.register(mcp)
_tools_calibration.register(mcp)
_tools_model.register(mcp)
_tools_mic_map.register(mcp)
_tools_walkthrough_persona.register(mcp)
_tools_pipeline.register(mcp)
_tools_quality.register(mcp)
_tools_lint.register(mcp)
_tools_lineage.register(mcp)
_tools_chat.register(mcp)
_tools_trajectory.register(mcp)

# v3.2.0 — additive consolidated dispatchers (recall, staged_change,
# memory_verify, graph, core, kernels, compiled_truth). Registered
# last so the shadowed ``recall`` name routes through the
# mode-aware dispatcher; every other dispatcher name is new so no
# collision. See ``mcp/tools/public.py`` for the design rationale.
from mind_mem.mcp.tools import public as _tools_public  # noqa: E402

_tools_public.register(mcp)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

#: Every value of ``--transport``. Only ``stdio`` logs the unbound-session event; anonymous
#: ``http`` logs ``anonymous_local_reads_refused_under_namespace_acl`` and refuses every call.
TRANSPORTS = ("stdio", "http")

#: Detail of ``stdio_session_unbound_under_namespace_acl``. The reach is a
#: measured table, so the text names no scope and points to that table.
UNBOUND_STDIO_DETAIL = (
    "a namespace ACL is configured and this stdio session has no principal: "
    "the ACL does not restrict this session. Its reach is the unbound stdio "
    "reach table in docs/governance.md (L3)."
)


def _http_auth_is_enforceable() -> bool:
    """True when the MCP HTTP transport will actually verify a credential.

    Deliberately derived from :func:`_build_http_auth_tokens` — the very
    map :func:`main` hands to FastMCP's ``StaticTokenVerifier`` — so the
    startup gate and request-time enforcement cannot drift apart about
    what "authentication is configured" means. Asking the environment a
    second, hand-rolled question is exactly what let a credential-free
    listener pass the gate; see :func:`_enforce_http_auth_or_localhost`.
    """
    return bool(_build_http_auth_tokens())


def _enforce_http_auth_or_localhost(host: str, allow_unauthenticated_localhost: bool) -> None:
    """v3.7.0 H4: refuse to expose the MCP HTTP transport without auth.

    The pre-v3.7.0 behaviour logged a warning and started anyway, leaving
    every mutating MCP tool reachable from any client that could reach
    the listening socket. The contract now: either the transport can
    really verify a credential (an active ``MIND_MEM_TOKENS``/``MIND_MEM_TOKEN``
    or ``MIND_MEM_ADMIN_TOKEN`` entry, asked via :func:`_http_auth_is_enforceable`),
    or the operator passes ``--allow-unauthenticated-localhost`` AND binds
    to a loopback interface. Anything else exits non-zero before the
    listener opens.

    ``OIDC_ISSUER`` + ``OIDC_AUDIENCE`` deliberately do **not** satisfy
    this gate. There is no OIDC verifier on the MCP transport: the JWT
    path lives in the separate ``mind_mem.api.rest`` FastAPI app and
    nothing under ``mind_mem.mcp`` imports it. Treating the presence of
    those two variables as authentication let
    ``OIDC_ISSUER=... OIDC_AUDIENCE=... mind-mem-mcp --transport http
    --host 0.0.0.0`` publish every tool on every interface with no
    credential check — and skip the loopback-bind check below — while
    the startup log called the deployment authenticated. Empty-string
    tokens are excluded for the same reason: they never reach the
    verifier map either.
    """
    if _http_auth_is_enforceable():
        return
    if not allow_unauthenticated_localhost:
        raise SystemExit(
            "mind-mem-mcp: refusing to start HTTP transport without authentication.\n"
            "  Set a non-empty MIND_MEM_TOKEN, MIND_MEM_TOKENS or MIND_MEM_ADMIN_TOKEN,\n"
            "  or pass --allow-unauthenticated-localhost (binds 127.0.0.1 only).\n"
            "  OIDC_ISSUER/OIDC_AUDIENCE configure the REST API only — the MCP\n"
            "  transport cannot verify JWTs, so they do not count as auth here."
        )
    if host not in _LOOPBACK_HOSTS:
        raise SystemExit(
            "mind-mem-mcp: --allow-unauthenticated-localhost requires a loopback bind.\n"
            f"  Refusing to listen on host={host!r} without auth.\n"
            "  Use --host 127.0.0.1 (or localhost / ::1)."
        )
    if auth_is_configured():
        raise SystemExit(
            "mind-mem-mcp: refusing anonymous HTTP transport with REST-only authentication configured.\n"
            "  Set a non-empty MIND_MEM_TOKEN, MIND_MEM_TOKENS or MIND_MEM_ADMIN_TOKEN for MCP,\n"
            "  or remove the REST credential configuration before opting into anonymous loopback access."
        )


def _notice_unbound_stdio_under_acl(workspace: str, transport: str) -> bool:
    """Log one event when a stdio session starts unbound under a namespace ACL.

    The stdio peer is the process that started this server, under the same OS
    account, and has no namespace principal, so the ACL does not restrict it.
    HTTP does not log this event: anonymous HTTP under an ACL is refused and
    logs its own event in :func:`main`. Called once from :func:`main`.
    """
    if transport != "stdio":
        return False
    from mind_mem.read_authz import CallerUnresolved, caller_principal, namespace_acl_configured

    if not namespace_acl_configured(workspace):
        return False
    try:
        if caller_principal() is not None:
            return False
    except CallerUnresolved:
        return False  # every read of this session is refused, so it is not unbound
    from mind_mem.acl_file import acl_state

    _log.warning("stdio_session_unbound_under_namespace_acl", detail=UNBOUND_STDIO_DETAIL, acl_state=acl_state(workspace))
    return True


def main() -> None:
    """Entry point for the MCP server (used by console_scripts and __main__)."""
    import argparse
    import os
    import warnings

    parser = argparse.ArgumentParser(description="Mind-Mem MCP Server")
    parser.add_argument("--transport", choices=list(TRANSPORTS), default="stdio", help="Transport protocol (default: stdio)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1; only used with --transport http)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (only used with --transport http)")
    # Audit S-9: --token on argv leaks into /proc/cmdline (visible to
    # any local process via /proc/<pid>/cmdline and to `ps`), to shell
    # history, and to journald. Removed in v4.0.x. The MIND_MEM_TOKEN
    # environment variable is the only supported configuration channel.
    # The argument is still accepted so older invocations get a clean
    # error instead of an argparse "unrecognized arguments" abort.
    parser.add_argument(
        "--token",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--allow-unauthenticated-localhost",
        action="store_true",
        help=(
            "v3.7.0 H4: explicit operator opt-in to start HTTP transport without "
            "authentication. Requires a loopback bind (127.0.0.1 / localhost / ::1)."
        ),
    )
    parser.add_argument("--watch", action="store_true", help="Auto-reindex when workspace .md files change")
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=5.0,
        help="File watch polling interval in seconds (default: 5.0)",
    )
    args = parser.parse_args()

    if args.token is not None:
        parser.error(
            "The --token CLI flag was removed in v4.0.x because it leaked the "
            "secret into /proc/cmdline and shell history (audit S-9). Set the "
            "MIND_MEM_TOKEN environment variable instead, e.g. "
            "`MIND_MEM_TOKEN=$(cat /run/secrets/mindmem.token) mind-mem-mcp ...`."
        )

    from mind_mem.apply_settle import settle_at_start
    from mind_mem.workspace_registry import exit_unless_selected

    exit_unless_selected("mind-mem-mcp")  # with no MIND_MEM_WORKSPACE the folder of the client is nobody's choice

    if args.transport == "http":
        _enforce_http_auth_or_localhost(args.host, args.allow_unauthenticated_localhost)
        if args.allow_unauthenticated_localhost and not _http_auth_is_enforceable():
            os.environ[ALLOW_UNAUTH_ENV] = "1"

    if args.transport == "http" and _check_token() and not os.environ.get("MIND_MEM_ADMIN_TOKEN"):
        warnings.warn(
            "HTTP transport without MIND_MEM_ADMIN_TOKEN: authenticated clients only receive user scope. "
            "Set MIND_MEM_ADMIN_TOKEN to enable admin operations over HTTP.",
            stacklevel=2,
        )

    token = _check_token()
    if args.transport == "http":
        say_ignored_token()
    for _warn in check_token_strength():
        _log.warning("weak_token_config", detail=_warn)
    _log.info(
        "mcp_server_start",
        transport=args.transport,
        workspace=_workspace(),
        auth="token" if token else ("loopback-unauth" if args.allow_unauthenticated_localhost else "none"),
    )

    serve_local(args.transport == "stdio")  # a path of this machine is for the client that started this server
    _notice_unbound_stdio_under_acl(_workspace(), args.transport)
    settle_at_start(_workspace())  # a killed apply is undone before the first answer

    if args.watch:
        from mind_mem.sqlite_index import build_index
        from mind_mem.watcher import FileWatcher

        ws = _workspace()

        def _on_changes(changed_files: set[str]) -> None:
            try:
                result = build_index(ws, incremental=True)
                _log.info(
                    "watch_reindex_complete",
                    blocks_new=result.get("blocks_new", 0),
                    blocks_modified=result.get("blocks_modified", 0),
                )
            except Exception as e:
                _log.warning("watch_reindex_failed", error=str(e))

        watcher = FileWatcher(ws, callback=_on_changes, interval=args.watch_interval)
        watcher.start()
        _log.info("file_watcher_enabled", interval=args.watch_interval)

    if args.transport == "http":
        auth_tokens = _build_http_auth_tokens()
        from starlette.middleware import Middleware

        from mind_mem.asgi_connections import MCP_BODY_BYTES, MCP_BODY_SECS, uvicorn_options
        from mind_mem.door_limits import BodyLimit

        guards: list[Any] = [Middleware(BodyLimit, max_bytes=MCP_BODY_BYTES, seconds=MCP_BODY_SECS)]
        if not auth_tokens:
            from mind_mem.door_guard import OwnNameOnly

            guards = [Middleware(OwnNameOnly), *guards]
            _log.warning(
                "mcp_http_no_auth",
                hint="HTTP transport running unauthenticated on loopback (operator opt-in).",
            )
            from mind_mem.acl_file import log_start_acl_events

            log_start_acl_events(_workspace(), _log, anonymous=True, anonymous_detail=anon_http.START_DETAIL)
        else:
            from fastmcp.server.auth import StaticTokenVerifier

            # The verifier asks the active set at each request, so a rotation and an expiry reach this door too.
            mcp.auth = StaticTokenVerifier(tokens=cast(dict[str, Any], live_token_map()))
            _log.info("mcp_auth_enforced", mode="static_token", token_count=len(auth_tokens))
        # ``--transport http`` must actually serve Streamable HTTP. It used
        # to hand FastMCP the deprecated ``sse`` transport, which serves a
        # GET-only /sse stream: every client that speaks only Streamable
        # HTTP (Codex's ``--url``, among others) got 405 on POST /sse and
        # 404 on /mcp, so a remote mind-mem was reachable from Claude Code
        # and from nothing else.
        with anon_http.serving(anonymous=not auth_tokens):  # no token: every call refused under an ACL
            mcp.run(transport="http", host=args.host, port=args.port, middleware=guards, uvicorn_config=uvicorn_options(args.host))
    else:
        mcp.run()


if __name__ == "__main__":
    main()

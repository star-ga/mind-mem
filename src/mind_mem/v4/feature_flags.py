"""v4.0 feature-flag registry.

Every v4 surface is gated. Flags live in ``mind-mem.json`` under the
``v4`` key; absence of the key (or the specific sub-flag) means the
surface is OFF. v3.x deployments that never touch the config see no
change in behaviour.

Example ``mind-mem.json`` snippet to enable v4 block kinds + long-context
recall:

    {
        "version": "4.0.0-alpha.1",
        "v4": {
            "block_kinds": { "enabled": true },
            "long_context_recall": { "enabled": true, "max_tokens": 32000 }
        }
    }

The flags listed in :data:`ALL_V4_FLAGS` are the authoritative set; new
surfaces must register here when they're added.

Copyright STARGA, Inc.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Final

from ..file_share import read_text
from ..observability import get_logger
from ..path_redact import public_cause, workspace_label
from ..settings_text import settings_text
from .flag_registry import (
    FLAG_STATES,
    KILL_SWITCH,
    SHIPS_UNGATED,
    UNIMPLEMENTED,
    FlagState,
    UnimplementedCapabilityError,
    require_implemented,
    ships_ungated_module,
    state_of,
)

_log = get_logger("v4_feature_flags")

#: Last ``(path, error)`` warned about, so a broken config is reported
#: loudly but once — every flag lookup re-reads the file, and a caller
#: that checks a flag per operation must not flood the log with the same
#: parse error. Cleared on a successful read, so a re-break is reported
#: again.
_last_config_warning: tuple[str, str] | None = None

#: Last set of enabled-but-unimplemented flags warned about. A flag with no
#: consumer cannot announce itself — nothing reads it — so the config reader
#: announces it once instead, on the LOUD path only. Reset to ``None`` when a
#: read finds none, so fixing and then re-breaking the config warns again.
_last_unimplemented_warning: tuple[str, ...] | None = None

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Authoritative list of v4 feature flags. Each maps to a sub-key under
#: ``mind-mem.json: v4: {...}``. Order roughly matches ROADMAP §A→§E.
ALL_V4_FLAGS: Final[tuple[str, ...]] = (
    # Group A — cognition / model layer
    "cognitive_kernel",
    "surprise_retrieval",
    # 5.0.1: per-provider / per-domain reliability EMA fed by report_outcome
    # and persisted to intelligence/llm_profiles.json; surfaced in
    # calibration_stats. Sidecar only — nothing on the scored path reads it.
    "llm_noise_profile",
    # Group B — knowledge graph
    "block_kinds",
    "long_context_recall",
    "fusion",
    "streaming_recall",
    "chat",
    "prompt_schema",
    # Group C — governance / UX
    "idle_ingest",
    "lint",
    "contradiction_states",
    "self_heal",
    "viewer",
    "contradiction_stream",
    "world_staleness",  # external-anchor liveness check surfaced through scan()
    "maintenance_layout",  # first-run maintenance/ tracked|append-only split at apply time
    "ingest_serve",  # `mm ingest-serve` webhook door + its governed drain consumer
    "bootstrap_corpus",  # one-shot post-init backfill CLI (mind-mem-bootstrap); every write quarantined
    # Group D — platform scale (selected v4-introduced items)
    "rust_hot_path",
    "embedding_fallback",
    "pq",  # product-quantization codec (audit 4/4 consensus 2026-05-10)
    "hnsw_kind_index",  # HNSW kind-filtered ANN (audit 3/4)
    "federation",  # cross-agent version vectors + conflict log (round 2 audit 4/4)
    "embedding_pipeline",  # auto-derive embeddings (round 2 audit 4/4)
    "kind_summaries",  # GraphRAG-style per-kind summaries (round 2 audit 3/4)
    "self_editing",  # MemGPT-style propose_edit / approve_edit (round 2 audit 2/4)
    "granularity_align",  # named merge operation surfaced in plan_consolidation (proposal-only)
    "multi_modal",  # sidecar-described image/audio inbox drops + modality-aware pack cost
    "observability",  # counters / gauges / histograms (round 3 audit 4/4)
    "logging_context",  # correlation-ID + kv context on every log line (round 4 audit)
    "backpressure",  # ingestion overload signal (round 4 audit, 9.75→10)
    "block_metadata",  # ChromaDB-style tags + Weaviate-style validators (round 4 audit)
    "circuit_breaker",  # external dependency CB (round 5 audit, Mistral + GLM 9.9→10)
    # Group E — compliance-sensitive opt-in
    "redaction",
    "time_bounded_recall",
    "vocabulary",
    "provenance",
    "evidence",
    "tenant_kms",
    "tenant_chains",
    "compliance_export",
    "contraindicates_edges",
    "typed_edges",  # first-class typed relation layer + proposal-gated writes (roadmap §a)
    "entity_observations",  # per-entity accreted-facts field on the entity registry (roadmap §b)
    "core_export",  # .mmcore static export (OKF / JSON-LD / markdown) + governed OKF re-import
    # 5.0.1: MIND kernels. Turns the hash-chain import door from a
    # per-entry check into a SEQUENCE check, so a v3->v1 entry-hash
    # downgrade inside an imported segment is refused at the door
    # instead of being written and only discovered by a later
    # verify_chain(). Default OFF; see hash_chain_v2.import_jsonl.
    "mind_kernels",
    # 5.0.1: trajectory memory. Capture half writes a TRAJ- sidecar per
    # report_outcome; recall half is the similar_trajectories MCP tool. The
    # sidecar is never served by recall() and never bypasses the HITL gate.
    "trajectory",
    # 5.0.1: pack_recall_budget sizes its budget to the TARGET MODEL's real
    # context window instead of to whatever number the caller typed.
    "context_budget",
    # 5.0.1: measured retrieval quality in index_stats — weekly MRR drift
    # from the signal ledger, and the packed-vs-referenced token ratio.
    "retrieval_metrics",
    # 5.0.1: online training. Harvest half is a dream_cycle pass draining the
    # interaction-signal ledger into admission-filtered training tuples;
    # registry half is model_gate's persisted weight-promotion ledger.
    "online_training",
    # 5.0.1: v4/health's probe sweep folded into the `memory_health` MCP tool.
    # The flag gates the CALL SITE, not the check: `health.health_check` is
    # deliberately never flag-gated (an operator debugging a failure needs it
    # regardless) and each of its probes reports "disabled" for its own OFF
    # feature. What the flag buys is that `memory_health`'s payload -- which a
    # test pins byte-for-byte -- is unchanged until an operator asks for the
    # section, and that no clock is read on the OFF path.
    "health",
)


class FeatureDisabledError(RuntimeError):
    """Raised when a v4 surface is invoked while its flag is OFF.

    Caller should either flip the flag in ``mind-mem.json`` or stay on
    the v3.x equivalent.
    """


# ---------------------------------------------------------------------------
# Config loading (read-only; we never write here)
# ---------------------------------------------------------------------------


def _config_path() -> Path:
    """Resolve the active ``mind-mem.json``.

    Search order:
        1. ``$MIND_MEM_CONFIG`` env var (explicit override)
        2. ``$MIND_MEM_WORKSPACE/mind-mem.json`` (workspace-local), when the variable is an absolute path
        3. the same for a relative value, then ``./mind-mem.json`` (cwd), each only when the user took that folder as a
           workspace (:mod:`mind_mem.workspace_registry`)
        4. ``~/.mind-mem/mind-mem.json`` (user-level)

    Returns the first path that exists; if nothing is found, the user-level
    path, which won't exist, so ``is_enabled`` falls back to "OFF" cleanly.
    """
    explicit = os.environ.get("MIND_MEM_CONFIG")
    if explicit:
        return Path(explicit)

    ws = os.environ.get("MIND_MEM_WORKSPACE", "").strip()
    if os.path.isabs(ws) and (Path(ws) / "mind-mem.json").is_file():
        return Path(ws) / "mind-mem.json"

    for folder in (Path.cwd() / ws, Path.cwd()):
        if (folder / "mind-mem.json").is_file():
            from ..workspace_registry import is_registered

            if is_registered(str(folder)):
                return folder / "mind-mem.json"

    user = Path.home() / ".mind-mem" / "mind-mem.json"
    return user


def _read_v4_block(*, quiet: bool = False) -> tuple[dict, str]:
    """Return ``(v4 block, error)`` for the active config.

    ``error`` is ``""`` when the config was read successfully (including
    the ordinary case of no config file at all) and a short description
    when it exists but could not be read or parsed. Callers need the
    difference: an unparseable config turns *every* v4 surface off at
    once, like every flag being unset.

    ``quiet=True`` is for a PROBE — a caller asking "is this surface on?"
    whose answer, when it is *no*, must leave no trace. The loud path logs
    ``v4_config_unreadable`` on a malformed config, so a probe running on a
    default-OFF code path would emit a line the unwired build never emitted;
    that is a flag-off behaviour difference, and the whole restoration lands
    under "flag-off is byte-identical". A quiet read therefore neither logs
    nor touches ``_last_config_warning`` — it is a pure function of the file,
    indistinguishable from not having been called at all, so it can never
    swallow (or provoke) a warning the loud path owes its caller.
    """
    global _last_config_warning
    p = _config_path()
    if not p.is_file():
        if not quiet:
            _last_config_warning = None
        return {}, ""
    try:
        data = json.loads(read_text(p))
    except (OSError, ValueError) as exc:
        error = f"{p.name}: {public_cause(exc)}"  # published; the log line below names the path
        if not quiet and _last_config_warning != (str(p), str(exc)):
            _last_config_warning = (str(p), str(exc))
            _log.warning("v4_config_unreadable", path=str(p), error=str(exc))
        return {}, error
    if not quiet:
        _last_config_warning = None
    block = data.get("v4") if isinstance(data, dict) else None
    resolved = block if isinstance(block, dict) else {}
    if not quiet:
        _warn_unimplemented(resolved, p)
    return resolved, ""


def _flag_is_on(block: dict, flag: str) -> bool:
    """The canonical enable test, applied to an already-parsed ``v4`` block.

    ON is the nested ``{"enabled": true}`` shape and nothing else: a bare
    ``true``, a truthy string, or a non-dict section all read as OFF, so a
    typo cannot switch a surface on.
    """
    sub = block.get(flag)
    return isinstance(sub, dict) and sub.get("enabled") is True


def enabled_unimplemented_flags() -> tuple[str, ...]:
    """Declared-but-unimplemented flags the active config switches on.

    Empty on any healthy config. Non-empty means the operator asked for a
    capability that does not exist, and — because an unimplemented flag by
    definition has no consumer — nothing else in the process will ever
    mention it.
    """
    block, _error = _read_v4_block()
    return tuple(sorted(f for f in UNIMPLEMENTED if _flag_is_on(block, f)))


def require_valid_flag_config() -> None:
    """Raise if the active config enables a capability that does not exist.

    The whole-config counterpart to :func:`require_implemented`, for a
    start-up or ``doctor``-style check that wants to refuse once rather
    than at the first read of one particular flag.
    """
    offenders = enabled_unimplemented_flags()
    if not offenders:
        return
    # Split the report, because the two halves need opposite repairs. A
    # flag with nothing behind it may be removed from the config. A flag
    # whose capability SHIPS must not be — the operator would be deleting
    # a key over a feature that is running, and the honest fix is to wire
    # the kill switch the capability never got.
    absent = [f for f in offenders if f not in SHIPS_UNGATED]
    running = [f for f in offenders if f in SHIPS_UNGATED]
    parts = [f"mind-mem v4 config enables {len(offenders)} flag(s) no consumer reads: {', '.join(offenders)}."]
    if absent:
        parts.append(
            f"Nothing behind them: {', '.join(absent)} — declared with no consumer and no shipped "
            'capability, so enabling them changes nothing. Remove them from the "v4" block, or wire '
            "a consumer and move them out of mind_mem.v4.flag_registry.UNIMPLEMENTED."
        )
    if running:
        listed = ", ".join(f"{f} (mind_mem/{ships_ungated_module(f)})" for f in running)
        parts.append(
            f"CAPABILITY SHIPS, key does not control it: {listed} — each runs unconditionally today, "
            "so the missing piece is a default-ON consumer (is_kill_switch_active), not the feature. "
            "Do not remove the capability."
        )
    raise UnimplementedCapabilityError(" ".join(parts))


def _warn_unimplemented(block: dict, path: Path) -> None:
    """Announce enabled-but-unimplemented flags once per distinct set.

    Loud path only. The quiet probe must stay unobservable — a default-OFF
    build that logs is no longer indistinguishable from the build that
    never had the feature — and it is never the probe that discovers this
    anyway: a flag with no consumer has no probe.
    """
    global _last_unimplemented_warning
    offenders = tuple(sorted(f for f in UNIMPLEMENTED if _flag_is_on(block, f)))
    if not offenders:
        _last_unimplemented_warning = None
        return
    if _last_unimplemented_warning == offenders:
        return
    _last_unimplemented_warning = offenders
    _log.warning(
        "v4_unimplemented_flags_enabled",
        path=str(path),
        flags=list(offenders),
        # Named separately so the line cannot be read as "seven features
        # are missing". They are present and running; only the switch is.
        ships_ungated=[f for f in offenders if f in SHIPS_UNGATED],
    )


def _load_v4_block(*, quiet: bool = False) -> dict:
    """Return the ``v4`` block from active config, or ``{}`` if absent."""
    return _read_v4_block(quiet=quiet)[0]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


#: Parsed ``v4`` blocks, keyed by (path, mtime_ns, size).
#:
#: ``is_enabled_quiet`` is a PROBE: an off-by-default surface calls it to
#: decide whether to run at all, so it lands on hot paths — ``publish()``
#: called it once per event. Uncached, every one of those calls re-read AND
#: re-parsed ``mind-mem.json`` (measured: 1000 config reads per 1000 flag-OFF
#: publishes, 2.5x slower than a build with no config file at all). That is
#: the flag-off inertness rule broken: a default-OFF deployment must not pay
#: a cost the unwired build never paid.
#:
#: Keying on (mtime_ns, size) rather than time means an edited config still
#: takes effect on the next call — the cache changes the cost, never the
#: answer. A same-nanosecond same-size edit is not distinguishable, which is
#: why this is only used by the silent probe; ``is_enabled`` still reads live.
_QUIET_CACHE: dict[tuple[str, int, int], dict] = {}
_QUIET_CACHE_MAX = 32


def _quiet_block(path: Path, mtime_ns: int, size: int) -> dict:
    """Return the parsed ``v4`` block for *path*, cached on its stat."""
    key = (str(path), mtime_ns, size)
    hit = _QUIET_CACHE.get(key)
    if hit is not None:
        return hit
    block = json.loads(settings_text(path)).get("v4") or {}
    if not isinstance(block, dict):
        block = {}
    if len(_QUIET_CACHE) >= _QUIET_CACHE_MAX:
        _QUIET_CACHE.clear()
    _QUIET_CACHE[key] = block
    return block


def is_enabled_quiet(flag: str) -> bool:
    """:func:`is_enabled`, but guaranteed to emit nothing.

    Same resolver (``_config_path``, so ``MIND_MEM_CONFIG`` and the workspace
    search order still apply) and the same fail-closed
    ``{"enabled": true}`` interpretation — only the logging is skipped.

    Use this, never :func:`is_enabled`, for a PROBE that decides whether a
    feature is on. ``is_enabled`` goes through ``_read_v4_block``, which
    ``_log.warning("v4_config_unreadable", ...)`` on a malformed config; a
    probe on an OFF path that logs makes the flag-off build observably
    different from the build that never had the feature. (Caught in slice 1
    against a pristine tree: ``v4.logging_context``'s probe emitted a stderr
    line with the flag off.) A feature that is ON is free to call
    ``is_enabled`` afterwards and get the warning.
    """
    if flag not in ALL_V4_FLAGS:
        return False
    try:
        path = _config_path()
        st = path.stat()
        block = _quiet_block(path, st.st_mtime_ns, st.st_size)
        sub = block.get(flag) if isinstance(block, dict) else None
        return isinstance(sub, dict) and sub.get("enabled") is True
    except Exception:
        # Missing, unreadable, or malformed config; a non-dict v4 block; a
        # resolver failure. Every one of them means "off", silently.
        return False


def is_enabled(flag: str) -> bool:
    """Return True iff the v4 sub-flag is set to ``{"enabled": true}``.

    Unknown flag names always return False — fail-closed so a typo in a
    config file can't accidentally turn things on.
    """
    if flag not in ALL_V4_FLAGS:
        return False
    cfg = _load_v4_block()
    if not _flag_is_on(cfg, flag):
        return False
    require_implemented(flag)
    return True


def is_kill_switch_active(flag: str) -> bool:
    """Default-ON read: True unless config says ``{"enabled": false}``.

    The mirror of :func:`is_enabled_quiet`, for a flag the registry
    declares ``KILL_SWITCH`` — a feature that already ships ungated, where
    the operative setting is turning it OFF. With the key absent the answer
    is True, so adding a kill switch to a shipping feature is additive by
    construction and the flag-off build stays byte-identical.

    The fail direction is inverted on purpose, and this is the whole point
    of having a second resolver rather than a ``default=True`` argument on
    the first. :func:`is_enabled` fails **closed** — an unknown name, an
    unreadable config, or a malformed section must never switch a surface
    on. A kill switch fails **ON** for the same reason: a typo in a flag
    name, or a config that stops parsing, must never silently disable a
    feature that is running today.

    Quiet, like every probe: reads only, logs nothing, raises nothing, and
    answers from the stat-keyed cache so a per-event caller does not pay a
    parse per call.

    Calling this on a flag the registry does not declare ``KILL_SWITCH``
    inverts that flag's meaning with nothing at runtime able to notice, so
    ``tests/test_flag_registry.py`` walks every call site in ``src/`` by
    AST and fails the build on a mismatch — a check that costs nothing here.
    """
    if flag not in ALL_V4_FLAGS:
        # An undeclared name is a typo, and a typo must never be the thing
        # that disables a shipping feature. Same guard as ``is_enabled``,
        # opposite answer, for the same reason.
        return True
    try:
        path = _config_path()
        st = path.stat()
        block = _quiet_block(path, st.st_mtime_ns, st.st_size)
        sub = block.get(flag) if isinstance(block, dict) else None
    except Exception:
        # Missing, unreadable, or malformed config; a non-dict v4 block; a
        # resolver failure. None of them is an operator asking for OFF.
        return True
    if not isinstance(sub, dict):
        return True
    return sub.get("enabled") is not False


def require_enabled(flag: str) -> None:
    """Raise :class:`FeatureDisabledError` if the flag is OFF.

    Surfaces should call this at the public-API entry point so callers
    get a clear, structured error instead of silent fallback.

    When the config exists but could not be parsed, the error says so
    instead of telling the operator to add a flag that is already sitting
    in the file — the flag is not the problem, the trailing comma is, and
    a message that names the wrong cause sends the diagnosis the wrong way.
    """
    require_implemented(flag)
    if is_enabled(flag):
        return
    _block, error = _read_v4_block()
    if error:
        raise FeatureDisabledError(
            f"mind-mem v4 surface '{flag}' is off because the active config could not be read ({error}). "
            "Every v4 surface is off until it parses; fix the file rather than the flag."
        )
    raise FeatureDisabledError(
        f'mind-mem v4 surface \'{flag}\' is disabled. Enable via mind-mem.json: "v4": {{ "{flag}": {{ "enabled": true }} }}'
    )


def flag_config(flag: str, *, quiet: bool = False) -> dict:
    """Return the full sub-config dict for a flag (e.g.
    ``{"enabled": true, "max_tokens": 32000}``), or ``{}`` if unset.

    Surfaces use this to read their own tunables alongside the enable
    bit. Always returns a dict; never raises for missing flags.

    ``quiet=True`` suppresses the ``v4_config_unreadable`` warning and the
    warning-dedup bookkeeping — see :func:`_read_v4_block`. Use it when the
    call is the probe that decides whether an OFF-by-default surface runs at
    all, so answering "off" stays unobservable.

    The enable bit is NOT interpreted here: the result may be any JSON value
    the config holds under *flag*. Callers deciding whether a surface is on
    must apply the canonical ``isinstance(sub, dict) and sub.get("enabled")
    is True`` test themselves (or call :func:`is_enabled`), so a bare
    ``true`` still cannot switch a surface on.
    """
    if flag not in ALL_V4_FLAGS:
        return {}
    return _load_v4_block(quiet=quiet).get(flag, {}) or {}


def is_enabled_for_workspace(workspace: str, flag: str) -> bool:
    """Quiet, workspace-first probe: is *flag* on for *workspace*?

    The workspace's own ``mind-mem.json`` wins over the ambient config,
    because a caller holding one explicit workspace directory means that
    one — not whatever ``MIND_MEM_CONFIG`` or the cwd happens to resolve
    to. When the workspace config says nothing about *flag*, the ambient
    resolver answers (:func:`is_enabled_quiet`).

    Reads only, logs nothing, raises nothing. That is a hard requirement,
    not politeness: with the flag off this build must be indistinguishable
    from the one that never had the feature, and a probe that logged
    ``v4_config_unreadable`` on a malformed config would break exactly
    that.

    This is the hoist ``multi_modal.flag_enabled``'s deferred note asked
    for — one shared implementation of a shape that had been copied into
    three modules. New callers use this one; the copies migrate as slices
    touch them for other reasons.
    """
    if flag not in ALL_V4_FLAGS:
        return False
    if workspace:
        try:
            data = json.loads(settings_text(Path(workspace) / "mind-mem.json"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            block = data.get("v4")
            if isinstance(block, dict) and flag in block:
                sub = block.get(flag)
                return isinstance(sub, dict) and sub.get("enabled") is True
    return is_enabled_quiet(flag)


def require_enabled_for_workspace(workspace: str, flag: str) -> None:
    """Require *flag* in the explicit workspace's current configuration.

    This is the raising counterpart to :func:`is_enabled_for_workspace` for
    APIs whose workspace argument is the policy boundary.  It deliberately
    keeps the existing ambient fallback when the workspace has no override,
    while an explicit ``enabled: false`` remains authoritative.
    """
    require_implemented(flag)
    if is_enabled_for_workspace(workspace, flag):
        return
    raise FeatureDisabledError(f"mind-mem v4 surface '{flag}' is disabled for workspace {workspace_label(workspace)}")


def flag_config_for_workspace(workspace: str, flag: str) -> dict:
    """The sub-config dict for *flag*, workspace-first. Quiet, like the probe.

    The enable bit is not interpreted here — see :func:`flag_config`.
    """
    if flag not in ALL_V4_FLAGS:
        return {}
    if workspace:
        try:
            data = json.loads(settings_text(Path(workspace) / "mind-mem.json"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            block = data.get("v4")
            if isinstance(block, dict) and flag in block:
                sub = block.get(flag)
                return sub if isinstance(sub, dict) else {}
    return flag_config(flag, quiet=True)


def flag_section_for_workspace(workspace: str, flag: str) -> object:
    """The value under *flag* as the config holds it, workspace-first and quiet; ``None`` when no config names it.

    For a policy that has to tell "not set" from "set to something that is no section": the two readers above answer
    "off" for both. A settings file that is there and cannot be read or parsed, and a ``v4`` that is no object, give
    :data:`UNREADABLE`: nobody knows what they ask for. A workspace with no settings file has none.
    """
    if flag not in ALL_V4_FLAGS:
        return None
    if workspace:
        own = _raw_section(Path(workspace) / "mind-mem.json", flag)
        if own is not _NOT_NAMED:
            return own
    try:
        path = _config_path()
    except Exception:  # as in is_enabled_quiet: no config can be found
        return None
    ambient = _raw_section(path, flag)
    return None if ambient is _NOT_NAMED else ambient


#: What a settings file that nobody can read holds under each flag, and what one that does not name the flag holds.
UNREADABLE, _NOT_NAMED = "a settings file that does not parse", object()


@lru_cache(maxsize=32)
def _raw_block(path: str, _changed: tuple[int, ...]) -> object:
    """The ``v4`` value of the settings file *path*, kept while its times and its size stay the same. A read that fails is not kept."""
    text = settings_text(path)
    try:
        data = json.loads(text)
    except ValueError:
        return UNREADABLE
    return data.get("v4") if isinstance(data, dict) else UNREADABLE


def _raw_section(path: Path, flag: str) -> object:
    try:
        st = path.stat()
        block = _raw_block(str(path), (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_mode, st.st_ino))
    except FileNotFoundError:
        return _NOT_NAMED
    except (OSError, UnicodeError):
        return UNREADABLE
    if block is None:
        return _NOT_NAMED
    return block.get(flag, _NOT_NAMED) if isinstance(block, dict) else UNREADABLE


def config_error() -> str:
    """Describe why the active config could not be read — ``""`` when it can.

    Health probes and diagnostics use this to distinguish "every v4 flag
    is off" from "the config that holds every v4 flag does not parse".
    """
    return _read_v4_block()[1]


__all__ = [
    "ALL_V4_FLAGS",
    "FLAG_STATES",
    "KILL_SWITCH",
    "SHIPS_UNGATED",
    "UNIMPLEMENTED",
    "FeatureDisabledError",
    "FlagState",
    "UNREADABLE",
    "UnimplementedCapabilityError",
    "config_error",
    "enabled_unimplemented_flags",
    "is_enabled",
    "is_enabled_quiet",
    "is_kill_switch_active",
    "require_enabled",
    "require_implemented",
    "require_valid_flag_config",
    "ships_ungated_module",
    "state_of",
    "flag_config",
    "flag_config_for_workspace",
    "flag_section_for_workspace",
    "is_enabled_for_workspace",
    "require_enabled_for_workspace",
]

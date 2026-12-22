# Copyright 2026 STARGA, Inc.
"""Models a recall may load come from the local cache only; a recall never downloads one.

A reranker that turns on by itself, a configured cross-encoder, an ensemble
member, the fastembed and sentence-transformers embedders and the
transformers extraction backend each load through here during a recall,
with ``local_files_only``. A model that is not on the disk is remembered for
:data:`RECHECK_SECONDS` (then the disk is looked at again), logged once per
process and model, and raised as :class:`ModelNotCached`; the recall answers
without that model. A configured model's miss is the result's ``degraded``
marker; a reranker that turned on by itself is only a note
(:func:`not_cached_report`, the ``models_not_cached`` diagnostic). Only
``mm doctor --fetch-models`` (:func:`fetch_configured`) loads with a fetch.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from .observability import get_logger

_log = get_logger("model_cache")

#: The command that fetches every model the configuration can use.
FETCH_COMMAND = "mm doctor --fetch-models"

#: How long a miss is remembered before the disk is looked at again (a model fetched by another process).
RECHECK_SECONDS = 600.0
#: What the doctor says of a running server after a fetch.
RELOAD_NOTE = "a running server looks at the disk again within 10 minutes of its last miss and then uses the fetched model"
#: The clock of the recheck; monotonic, and a test can set it.
_clock: Callable[[], float] = time.monotonic
#: Misses, keyed by kind, model and the loading class (a stand-in library is another key): (detail, when seen).
_NOT_CACHED: dict[tuple[str, str, object], tuple[str, float]] = {}
_LOGGED: set[tuple[str, str, object]] = set()  # one log line per miss, also across rechecks
_MISSES: contextvars.ContextVar[list[dict[str, object]] | None] = contextvars.ContextVar("mind_mem_misses", default=None)
_LOCK = threading.Lock()
_OFFLINE_LOCK = threading.RLock()
_IN_RECALL: contextvars.ContextVar[bool] = contextvars.ContextVar("mind_mem_in_recall", default=False)


class ModelNotCached(OSError):
    """A model the recall may not fetch is not in the local cache (or the library cannot promise cache-only)."""

    def __init__(self, kind: str, model: str, detail: str) -> None:
        why = f"{kind} model {model!r} is not in the local cache; a recall does not download it"
        super().__init__(f"{why} ({detail}); run `{FETCH_COMMAND}`")
        self.kind, self.model, self.detail = kind, model, detail

    @property
    def marker(self) -> dict[str, object]:
        """The ``degraded`` marker of a result that was answered without this model."""
        leg = "reranker" if self.kind == "cross-encoder" else self.kind
        return {"leg": leg, "reason": "model_not_cached", "model": self.model, "fetch": FETCH_COMMAND}


def looks_like_cache_miss(exc: BaseException) -> bool:
    """Whether *exc* is "the model is not on disk" rather than a real hub fault.

    Prefers huggingface_hub's own exception type over reading the message; the
    string check is the fallback for builds that do not expose it. Anything
    this does NOT recognise propagates unchanged, so a gated repo or a corrupt
    cache entry keeps its own error instead of being reported as a cache miss.
    """
    if isinstance(exc, ModelNotCached):
        return True
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError

        if isinstance(exc, LocalEntryNotFoundError):
            return True
    except ImportError:
        pass
    text = str(exc).lower()
    # A mention of offline mode is not evidence of a missing model: corrupt
    # files and permission errors can mention the same loader setting.
    return any(
        phrase in text
        for phrase in (
            "not cached",
            "not in the local cache",
            "cannot find the requested files in the disk cache",
            "couldn't find them in the cached files",
            "cannot find an appropriate cached snapshot",
        )
    )


@contextlib.contextmanager
def _hub_offline() -> Iterator[None]:
    """The hub library in offline mode for one load.

    ``local_files_only`` alone is not enough: huggingface_hub still builds its
    request headers on a cache-only load, and that fetches a registry from the
    hub (measured: one request per load with huggingface_hub 2.8). Offline
    mode turns that off too, so a cache-only load opens no connection.
    """
    try:
        from huggingface_hub import constants
    except ImportError:
        yield
        return
    with _OFFLINE_LOCK:
        before = constants.HF_HUB_OFFLINE
        constants.HF_HUB_OFFLINE = True
        try:
            yield
        finally:
            constants.HF_HUB_OFFLINE = before


def _miss(kind: str, model: str, detail: str) -> ModelNotCached:
    exc = ModelNotCached(kind, model, detail)
    misses = _MISSES.get()
    if misses is not None:
        misses.append(exc.marker)
    return exc


@contextlib.contextmanager
def collect_misses() -> Iterator[list[dict[str, object]]]:
    """Gather the markers of the misses raised inside, also those a caller below catches."""
    found: list[dict[str, object]] = []
    token = _MISSES.set(found)
    try:
        yield found
    finally:
        _MISSES.reset(token)


def _load(kind: str, model: str, factory: Callable[[bool], Any], allow_fetch: bool, library: object) -> Any:
    key = (kind, model, library)
    if not allow_fetch:
        with _LOCK:
            seen = _NOT_CACHED.get(key)
        if seen is not None and _clock() - seen[1] < RECHECK_SECONDS:
            raise _miss(kind, model, seen[0])  # remembered: no new attempt per query
    try:
        if allow_fetch:
            loaded = factory(False)
        else:
            with _hub_offline():
                loaded = factory(True)
    except TypeError as exc:
        if allow_fetch or "local_files_only" not in str(exc):
            raise
        detail = "this library version cannot load from the cache only"
    except (OSError, ValueError) as exc:
        if allow_fetch or not looks_like_cache_miss(exc):
            raise
        detail = "not on the disk"
    else:
        with _LOCK:
            _NOT_CACHED.pop(key, None)
            _LOGGED.discard(key)
        return loaded
    with _LOCK:
        _NOT_CACHED[key] = (detail, _clock())
        first = key not in _LOGGED
        _LOGGED.add(key)
    if first:
        _log.warning("model_not_cached", kind=kind, model=model, detail=detail, fetch=FETCH_COMMAND)
    raise _miss(kind, model, detail)


def load_cross_encoder(model: str, device: str = "cpu", *, allow_fetch: bool = False) -> Any:
    from sentence_transformers import CrossEncoder

    def build(local: bool) -> Any:
        return CrossEncoder(model, device=device, local_files_only=local)

    return _load("cross-encoder", model, build, allow_fetch, CrossEncoder)


def load_fastembed(model: str, *, allow_fetch: bool = False) -> Any:
    from fastembed import TextEmbedding

    return _load("fastembed", model, lambda local: TextEmbedding(model, local_files_only=local), allow_fetch, TextEmbedding)


def load_sentence_transformer(model: str, *, allow_fetch: bool = False, **kwargs: Any) -> Any:
    from sentence_transformers import SentenceTransformer

    def build(local: bool) -> Any:
        return SentenceTransformer(model, local_files_only=local, **kwargs)

    return _load("sentence-transformers", model, build, allow_fetch, SentenceTransformer)


def load_transformers(model: str, loader: Callable[[bool], Any]) -> Any:
    """A transformers checkpoint; cache-only while a recall runs (:func:`recall_scope`), as before otherwise."""
    if not _IN_RECALL.get():
        return loader(False)
    return _load("transformers", model, loader, False, loader.__code__)


@contextlib.contextmanager
def recall_scope() -> Iterator[None]:
    """Mark the current call as part of a recall, so a shared loader does not fetch."""
    token = _IN_RECALL.set(True)
    try:
        yield
    finally:
        _IN_RECALL.reset(token)


def forget() -> None:
    """Drop the remembered misses (after a fetch, and for tests)."""
    with _LOCK:
        _NOT_CACHED.clear()
        _LOGGED.clear()


def not_cached_report() -> list[dict[str, object]]:
    """The models this process found missing, for the diagnostics: each with its fetch and next look at the disk."""
    now = _clock()
    with _LOCK:
        rows = [(k, d, w) for k, (d, w) in _NOT_CACHED.items()]
    return sorted(
        (
            {
                "kind": k[0],
                "model": k[1],
                "detail": d,
                "fetch": FETCH_COMMAND,
                "recheck_in_seconds": round(max(0.0, RECHECK_SECONDS - (now - w)), 1),
            }
            for k, d, w in rows
        ),
        key=lambda r: (str(r["kind"]), str(r["model"])),
    )


def _attempt(out: list[dict[str, str]], kind: str, model: str, load: Callable[[], Any]) -> None:
    try:
        load()
    except ImportError as exc:
        out.append({"kind": kind, "model": model, "status": "library_not_installed", "detail": str(exc)})
    except Exception as exc:  # a fetch that fails is reported, never raised: the doctor reports every model
        out.append({"kind": kind, "model": model, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"})
    else:
        out.append({"kind": kind, "model": model, "status": "ready"})


def _section(parent: Any, key: str) -> dict[str, Any]:
    found = parent.get(key) if isinstance(parent, dict) else None
    return found if isinstance(found, dict) else {}


def fetch_configured(config: dict[str, Any]) -> list[dict[str, str]]:
    """Fetch every model this configuration can load during a recall; ``mm doctor --fetch-models``.

    The cross-encoder when it is enabled or can turn on by itself (the
    default), the ensemble's cross-encoder members, and the embedding model
    of a vector or hybrid recall, for each installed library. A model already
    on the disk is not fetched again. Each model gets one line: ``ready``,
    ``library_not_installed`` or ``failed`` with the reason.
    """
    recall = _section(config, "recall")
    out: list[dict[str, str]] = []
    ce = _section(recall, "cross_encoder")
    if ce.get("enabled", False) or ce.get("auto_enable", True):
        from .cross_encoder_reranker import ce_model_args

        args = {"model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "device": "cpu", **ce_model_args(ce)}
        _attempt(out, "cross-encoder", args["model"], lambda: load_cross_encoder(args["model"], args["device"], allow_fetch=True))
    ens = _section(_section(recall, "retrieval"), "reranker_ensemble")
    if ens.get("enabled", False) and "bge" in list(ens.get("rerankers", [])):
        from .rerank_ensemble import _BGE_MODEL_NAME

        _attempt(out, "cross-encoder", _BGE_MODEL_NAME, lambda: load_cross_encoder(_BGE_MODEL_NAME, allow_fetch=True))
    if recall.get("backend") in ("vector", "hybrid") or recall.get("vector_enabled"):
        model = str(recall.get("model", "all-MiniLM-L6-v2"))
        _attempt(out, "sentence-transformers", model, lambda: load_sentence_transformer(model, allow_fetch=True))
        _attempt(out, "fastembed", model, lambda: load_fastembed(model, allow_fetch=True))
    forget()
    return out

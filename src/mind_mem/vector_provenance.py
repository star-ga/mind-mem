# Copyright 2026 STARGA, Inc.
"""Which embedder made the vectors of an index, and how a query is embedded for that index.

The provider chain (ollama, llama.cpp, fastembed, sentence-transformers) can answer with another model than the
configured one, and two models give vectors that must never be compared. So a build records the provider and the
model that made its vectors, and a query is embedded by a provider of that model or not at all.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .observability import get_logger

__all__ = [
    "IncompleteEmbeddings",
    "IndexBuildError",
    "LesserIndexRefused",
    "VectorIndexStale",
    "configured_model",
    "embed_all",
    "identity",
    "producer_model",
    "query_vector",
]

_log = get_logger("vector_provenance")

_PROVIDERS = ("ollama", "llama_cpp", "fastembed", "sentence-transformers")
#: Providers that take a model by its name, so one name is one model. A llama.cpp server runs what it was started with.
_BY_NAME = ("ollama", "fastembed", "sentence-transformers")


class IndexBuildError(RuntimeError):
    """A vector index build that must not replace the live index. The live index is unchanged."""

    #: What a tool answers: fixed words, never the text of an exception.
    reply = "Vector index rebuild failed. The old index is kept."


class IncompleteEmbeddings(IndexBuildError):
    """The embedders gave no vector, or not one vector of one width for each block."""

    reply = "Vector index rebuild failed: the embedding was incomplete. The old index is kept."


class LesserIndexRefused(IndexBuildError):
    """The new index would cover fewer blocks, or its vectors come from a fallback model."""

    reply = (
        "Vector index rebuild refused: fewer blocks or a fallback model. The old index is kept. "
        "To build it anyway: python3 -m mind_mem.recall_vector --index --force"
    )


class VectorIndexStale(ValueError):
    """The index cannot be compared with this query. ``leg_reason`` is the tag of the degraded vector leg."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"vector index cannot serve this query: {reason}. Rebuild the index.")
        self.leg_reason = reason


def _name(model: str) -> str:
    """``mxbai-embed-large:latest`` and ``mxbai-embed-large`` are one model."""
    return model.removesuffix(":latest")


def identity(provider: str, model: str) -> str:
    """What two vectors must share to be compared: the model name, and the server when it chooses the model."""
    return f"llama_cpp:{_name(model)}" if provider == "llama_cpp" else _name(model)


def _ollama_model(backend: Any) -> str:
    """The name that ``embed_ollama`` sends: ``ollama_embed_model`` when set, else ``model``."""
    config = getattr(backend, "config", None) or {}
    return str(config.get("ollama_embed_model") or getattr(backend, "model_name", ""))


def configured_model(backend: Any) -> str:
    """The model that the configuration asks for; ``ollama_embed_model`` does not name a llama.cpp model."""
    if str(getattr(backend, "provider", "")).lower() == "llama_cpp":
        return str(getattr(backend, "model_name", ""))
    return _ollama_model(backend)


def producer_model(backend: Any, provider: str) -> str:
    """The model that *provider* embeds with for *backend*."""
    return _ollama_model(backend) if provider == "ollama" else str(getattr(backend, "model_name", ""))


def embed_all(backend: Any, chain: Callable[[list[str]], list[list[float]]], texts: list[str]) -> tuple[list[list[float]], str]:
    """One vector for each of *texts* through *chain*, all or nothing, and the provider that answered.

    The provider is ``""`` when *chain* does not name one.

    Raises:
        IncompleteEmbeddings: every provider failed, or the answer is not one vector of one width per text.
    """
    backend._producer = ""
    try:
        raw = chain(texts)
    except Exception as exc:
        raise IncompleteEmbeddings(f"no vector: every embedding provider failed ({type(exc).__name__}: {exc})") from exc
    vectors = [list(v.tolist() if hasattr(v, "tolist") else v) for v in (raw if raw is not None else [])]
    usable = sum(1 for v in vectors if v)
    if len(vectors) != len(texts) or usable != len(texts):
        raise IncompleteEmbeddings(f"the embedder gave {usable} usable vectors for {len(texts)} blocks")
    if len({len(v) for v in vectors}) > 1:
        raise IncompleteEmbeddings("the embedder gave vectors of more than one width")
    return vectors, str(getattr(backend, "_producer", ""))


def query_vector(backend: Any, query: str, record: Mapping[str, Any], unrecorded: Callable[[str], list[float]]) -> list[float]:
    """The query vector for the index that *record* describes.

    *record* holds what the build stored: ``model``, ``provider`` and ``dimension``. An index with no model is
    queried by *unrecorded*, the method that was used before. An index with a model and no provider was built
    before the provider was stored: its model name must still be the configured one.

    Raises:
        VectorIndexStale: the query cannot be embedded with the model that made the index.
    """
    model = record.get("model")
    if not model:
        return unrecorded(query)
    provider = str(record.get("provider") or "")
    if not provider:
        if _name(str(model)) not in {_name(str(backend.model_name)), _name(configured_model(backend))}:
            raise VectorIndexStale("index_model_mismatch")
        vector = unrecorded(query)
    else:
        want = identity(provider, str(model))
        vector = _same_model_vector(backend, query, provider, want)
    dimension = record.get("dimension")
    if dimension and len(vector) != int(dimension):
        raise VectorIndexStale("index_dimension_mismatch")
    return vector


def _same_model_vector(backend: Any, query: str, provider: str, want: str) -> list[float]:
    """Embed *query* with the provider of the build, else with another provider of the same model."""
    others = () if provider == "llama_cpp" else _BY_NAME
    candidates = [n for n in dict.fromkeys((provider, *others)) if n in _PROVIDERS and identity(n, producer_model(backend, n)) == want]
    if not candidates:
        raise VectorIndexStale("index_model_mismatch")
    for name in candidates:
        try:
            vector = _one(backend, name, query)
        except Exception as exc:
            _log.warning("vector_query_embed_failed", provider=name, error=str(exc))
            continue
        if vector:
            return vector
    raise VectorIndexStale("index_model_unavailable")


def _one(backend: Any, name: str, query: str) -> list[float]:
    """One query through one provider, under its circuit breaker; the last resort never downloads."""
    if name == "sentence-transformers":
        previous = getattr(backend, "_st_cache_only", False)
        backend._st_cache_only = True
        try:
            return list(backend.embed([query])[0])
        finally:
            backend._st_cache_only = previous
    embedders = {"ollama": backend.embed_ollama, "llama_cpp": backend.embed_llama_cpp, "fastembed": backend.embed_fastembed}
    return list(backend._provider_breaker(name).guarded_call(embedders[name], [query])[0])

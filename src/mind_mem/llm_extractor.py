#!/usr/bin/env python3
"""mind-mem LLM Entity & Fact Extractor (Optional, config-gated).

Provides LLM-powered extraction of entities and factual claims from text,
using local LLMs via ollama (HTTP API) or llama-cpp-python.  This module
is entirely optional — when no LLM backend is available or extraction is
disabled in config, every function returns empty/passthrough results.

Zero external dependencies by default.  ollama and llama-cpp-python are
detected at runtime; neither is required.

Config (mind-mem.json):
    "extraction": {
        "enabled": false,
        "model": "qwen3.5:9b",
        "backend": "auto",
        "ollama_url": ""          # optional; overrides OLLAMA_HOST env
    }

Backends (tried in order when backend="auto"):
    1. ollama
    2. the local STARGA model server
    3. vllm
    4. openai-compatible
    5. llama-cpp
    6. transformers
    The ollama endpoint resolves extraction.ollama_url, then OLLAMA_HOST,
    then http://localhost:11434. An empty answer tries the next backend.

Usage:
    from .llm_extractor import is_available, extract_entities, extract_facts, enrich_block
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
import unicodedata
from http.client import HTTPException
from typing import Any, NamedTuple

from .data_marking import DATA_PREAMBLE, mark
from .file_share import read_text
from .path_redact import config_value

_log = logging.getLogger("mind_mem.llm_extractor")

#: Ledger tag for calls made through this module. Mirrors
#: :data:`mind_mem.usage_meter.OP_EXTRACTION`, spelled out rather than
#: imported so this module keeps its "zero imports until a backend is
#: actually used" property; ``tests/test_usage_meter_wiring.py`` asserts the
#: two stay equal by reading the ledger a real call writes.
_USAGE_OPERATION = "extraction"

#: Bytes read from a ``/v1/models`` probe response. A real model list is
#: small; the cap keeps a misconfigured endpoint from streaming into the
#: availability check.
_PROBE_READ_LIMIT = 64 * 1024

_ENTITY_TYPES = frozenset({"person", "place", "date", "organization", "decision", "tool", "project"})
_FACT_CATEGORIES = frozenset({"identity", "event", "preference", "relation", "negation", "plan", "state"})
_MAX_EXTRACTION_ITEMS = 32


def validate_extraction_output(rows: object, kind: str, *, source: str | None = None) -> list[dict]:
    """Validate model proposals; optional source binding admits literal spans only.

    Closed vocabularies and a source span do not prove a claim's truth, its
    classification, or semantic entailment. The serving consumer labels those
    properties unverified. Standalone extraction returns proposals, never writes.
    """
    if kind not in {"entities", "facts"} or not isinstance(rows, list):
        return []

    def bounded(value: object, limit: int, *, empty: bool = False) -> bool:
        return (
            isinstance(value, str)
            and (empty or bool(value.strip()))
            and len(value) <= limit
            and not any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in value)
        )

    out: list[dict] = []
    for row in rows[:_MAX_EXTRACTION_ITEMS]:
        if not isinstance(row, dict):
            continue
        field = "name" if kind == "entities" else "claim"
        value = row.get(field)
        label = row.get("type" if kind == "entities" else "category")
        vocabulary = _ENTITY_TYPES if kind == "entities" else _FACT_CATEGORIES
        if (
            not isinstance(value, str)
            or not bounded(value, 512 if kind == "entities" else 2000)
            or not isinstance(label, str)
            or label not in vocabulary
        ):
            continue
        if source is not None and value not in source:
            continue
        if kind == "entities":
            context = row.get("context", "")
            if not bounded(context, 512, empty=True):
                continue
            if source is not None and context and context not in source:
                context = ""
            item: dict[str, Any] = {"name": value, "type": label, "context": context}
        else:
            confidence = row.get("confidence", 0.5)
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                continue
            if not 0.0 <= confidence <= 1.0 or not math.isfinite(confidence):
                continue
            item = {"claim": value, "confidence": float(confidence), "category": label}
        if source is not None:
            start = source.index(value)
            item["source_span"] = {"start": start, "end": start + len(value), "unit": "unicode-codepoints"}
        if item not in out:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "model": "qwen3.5:9b",
    "backend": "auto",
    # Optional ollama endpoint override for this section; empty string
    # falls through to the OLLAMA_HOST env var, then localhost:11434
    # (precedence documented in ollama_host.ollama_base_url).
    "ollama_url": "",
    # Read-path gate: even with extraction enabled, per-recall
    # enrichment stays off unless explicitly requested — the
    # extraction budget funds the write-path backfill instead of
    # per-query calls whose output the recall caller discards.
    "enrich_on_recall": False,
}


def load_config(workspace: str = ".") -> dict[str, Any]:
    """Load extraction config from mind-mem.json.

    Returns the extraction section merged with defaults.
    """
    config = dict(_DEFAULT_CONFIG)
    # THE THIRD LOADER. ``_recall_core`` imports ``enrich_results`` from this module, so this read
    # happens DURING a ranked recall — measured: one open of mind-mem.json while a request context
    # was bound, the only such bypass left after the other two loaders were bound. It matters because
    # the section it reads, ``extraction``, is part of ``current_pipeline_hash``: it is exactly the
    # section whose change moved the hash 4b586a38 -> 734aaf80 in the review's reproduction. A row
    # committing to the captured hash while the extraction actually used came from a later config is
    # the same incoherence, one layer out.
    from .request_context import context_config_for

    _bound = context_config_for(workspace)
    if _bound is not None:
        extraction = _bound.get("extraction", {})
        if isinstance(extraction, dict):
            for key in _DEFAULT_CONFIG:
                if key in extraction:
                    config[key] = extraction[key]
        return config

    config_path = os.path.join(workspace, "mind-mem.json")
    if os.path.isfile(config_path):
        try:
            extraction = json.loads(read_text(config_path)).get("extraction", {})
            if isinstance(extraction, dict):
                for key in _DEFAULT_CONFIG:
                    if key in extraction:
                        config[key] = extraction[key]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
    return config


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


def _ollama_available(model: str = "", base_url: str | None = None) -> bool:
    """Check if ollama is running and reachable.

    ``base_url`` defaults through :func:`~mind_mem.ollama_host.ollama_base_url`
    (``OLLAMA_HOST`` env, else ``http://localhost:11434``).
    """
    try:
        import urllib.request

        from . import outbound_http
        from .ollama_host import ollama_base_url

        resolved = base_url if base_url else ollama_base_url()
        req = urllib.request.Request(
            f"{resolved.rstrip('/')}/api/tags",
            method="GET",
        )
        with outbound_http.open_url(req, timeout=2) as resp:  # nosec B310 — base URL from operator-controlled config/env only (ollama_base_url enforces http/https), never user input
            if resp.status == 200:
                return True
    except (OSError, ValueError, HTTPException):
        pass
    return False


def _llama_cpp_available() -> bool:
    """Check if llama-cpp-python is importable."""
    try:
        import llama_cpp  # noqa: F401

        return True
    except ImportError:
        return False


def is_available(backend: str = "auto", *, ollama_url: str | None = None) -> bool:
    """Check if the requested LLM backend is reachable.

    ``ollama_url`` (optional) pins the ollama endpoint for the probe —
    callers pass ``extraction.ollama_url`` when configured; otherwise the
    endpoint resolves via ``OLLAMA_HOST`` env, then ``localhost:11434``.

    Backends:
        ``ollama``              ollama daemon (default :11434)
        ``llama-cpp``           in-process llama-cpp-python
        ``vllm``                local vLLM OpenAI-compatible server
        ``mindllm``             local MindLLM server (STARGA's pure-MIND
                                deterministic-inference OpenAI-compatible
                                endpoint; defaults to :8080/v1; see
                                ``docs/companion-tools.md``)
        ``openai-compatible``   any OpenAI-compatible HTTP endpoint
        ``transformers``        in-process HF transformers (slowest)
        ``auto``                tries each in order until one answers

    Endpoint and base-url defaults read from env vars
    (``MIND_MEM_LLM_BASE_URL``, ``MIND_MEM_VLLM_URL``,
    ``MIND_MEM_MINDLLM_URL``).
    """
    if backend == "ollama":
        # Zero-arg call when no explicit URL — keeps monkeypatch-style
        # test doubles (``lambda: False``) and the legacy path intact.
        return _ollama_available(base_url=ollama_url) if ollama_url else _ollama_available()
    if backend in ("llama-cpp", "llama_cpp"):
        return _llama_cpp_available()
    if backend == "vllm":
        return _openai_compatible_available(_vllm_url())
    if backend in ("mindllm", "mind-llm", "mind_llm"):
        return _openai_compatible_available(_mindllm_url())
    if backend in ("openai-compatible", "openai_compatible"):
        return _openai_compatible_available(_oai_url())
    if backend == "transformers":
        return _transformers_available()
    if backend == "auto":
        return (
            (_ollama_available(base_url=ollama_url) if ollama_url else _ollama_available())
            or _openai_compatible_available(_mindllm_url())
            or _openai_compatible_available(_vllm_url())
            or _openai_compatible_available(_oai_url())
            or _llama_cpp_available()
            or _transformers_available()
        )
    return False


def _vllm_url() -> str:
    return os.environ.get("MIND_MEM_VLLM_URL", "http://localhost:8000/v1").rstrip("/")


def _mindllm_url() -> str:
    """Default endpoint of the model project server.

    The model project is STARGA's pure-MIND deterministic-inference HTTP server
    exposing OpenAI-compatible endpoints (``/v1/chat/completions``,
    ``/v1/completions``, ``/v1/models``, ``/health``) plus a first-party
    RFN classifier endpoint (``/v1/rfn/classify``). Default port 8080
    matches the upstream model-project convention; override with
    ``MIND_MEM_MINDLLM_URL`` for non-default deployments.

    Differentiator vs Ollama / vLLM: bit-identical output across runs
    (Q16.16 evidence path + deterministic-reduction kernels) and a
    per-token cryptographic evidence chain. See the model project README for
    the full positioning table; mind-mem treats it as just another
    OpenAI-compatible backend at the wire level.
    """
    return os.environ.get("MIND_MEM_MINDLLM_URL", "http://localhost:8080/v1").rstrip("/")


def _oai_url() -> str:
    return os.environ.get("MIND_MEM_LLM_BASE_URL", _vllm_url()).rstrip("/")


def _openai_compatible_available(base_url: str) -> bool:
    """Probe ``GET {base_url}/models`` — works for vLLM, LM Studio,
    text-generation-inference's OpenAI shim, and llama.cpp's
    ``llama-server`` exposed with ``--api`` flag."""
    import urllib.error
    import urllib.request

    from . import outbound_http

    if not base_url.startswith(("http://", "https://")):
        return False
    try:
        req = urllib.request.Request(f"{base_url}/models", method="GET")
        with outbound_http.open_url(req, timeout=2) as resp:  # nosec B310 — scheme validated above to http/https only
            if resp.status != 200:
                return False
            # A bare 200 is not proof of an OpenAI-compatible server. The default vLLM port (8000) is a popular port
            # generally, and any unrelated web app there answers /v1/models with 200 and HTML -- which used to select
            # this backend under `backend: "auto"` and POST prompts carrying memory content to whatever was listening.
            # Require the documented shape instead: JSON with a "data" list.
            body = resp.read(_PROBE_READ_LIMIT)
        payload = json.loads(body)
    except (OSError, ValueError, HTTPException):
        return False
    return isinstance(payload, dict) and isinstance(payload.get("data"), list)


def _transformers_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# LLM query helpers
# ---------------------------------------------------------------------------


class _ModelResponse(NamedTuple):
    """One backend answer plus whatever the provider said it cost.

    ``prompt_tokens`` / ``completion_tokens`` are ``None`` when the backend
    reports no usage of its own; :func:`mind_mem.usage_meter.record_model_call`
    then falls back to the char estimator. Reported counts are always
    preferred — they are what the provider actually billed.
    """

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _reported(value: Any) -> int | None:
    """Coerce a provider-reported token count, or ``None`` if it isn't one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _ollama_call(prompt: str, model: str, base_url: str | None = None) -> _ModelResponse:
    """Send a prompt to ollama; return the text and ollama's own token counts.

    ``base_url`` defaults through :func:`~mind_mem.ollama_host.ollama_base_url`
    (``OLLAMA_HOST`` env, else ``http://localhost:11434``); callers with an
    ``extraction.ollama_url`` config value pass it explicitly.
    """
    import urllib.request

    from . import outbound_http
    from .ollama_host import ollama_base_url

    resolved = base_url if base_url else ollama_base_url()
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 512},
        }
    ).encode()
    req = urllib.request.Request(
        f"{resolved.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with outbound_http.open_url(req, timeout=30) as resp:  # nosec B310 — base URL from operator-controlled config/env only (ollama_base_url enforces http/https), never user input
        body = json.loads(resp.read().decode())
    return _ModelResponse(
        str(body.get("response", "")),
        _reported(body.get("prompt_eval_count")),
        _reported(body.get("eval_count")),
    )


def _query_ollama(prompt: str, model: str, base_url: str | None = None) -> str:
    """Text-only view of :func:`_ollama_call` (unchanged legacy signature)."""
    return _ollama_call(prompt, model, base_url).text


def _llama_cpp_call(prompt: str, model: str) -> _ModelResponse:
    """Send a prompt via llama-cpp-python; return text + its usage block."""
    import llama_cpp

    # Use a cached model instance per model name
    if not hasattr(_llama_cpp_call, "_models"):
        _llama_cpp_call._models = {}  # type: ignore[attr-defined]
    if model not in _llama_cpp_call._models:  # type: ignore[attr-defined]
        _llama_cpp_call._models[model] = llama_cpp.Llama(model_path=model, n_ctx=2048)  # type: ignore[attr-defined]
    llm = _llama_cpp_call._models[model]  # type: ignore[attr-defined]
    output = llm(prompt, max_tokens=512, temperature=0.1)
    usage = output.get("usage") or {}
    prompt_tokens = _reported(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
    completion_tokens = _reported(usage.get("completion_tokens")) if isinstance(usage, dict) else None
    choices = output.get("choices", [])
    text = str(choices[0].get("text", "")) if choices else ""
    return _ModelResponse(text, prompt_tokens, completion_tokens)


def _query_llama_cpp(prompt: str, model: str) -> str:
    """Text-only view of :func:`_llama_cpp_call` (unchanged legacy signature)."""
    return _llama_cpp_call(prompt, model).text


def _openai_compatible_call(prompt: str, model: str, base_url: str) -> _ModelResponse:
    """POST ``{base_url}/chat/completions`` with a single user turn.

    Works against vLLM, LM Studio, llama.cpp's ``llama-server --api``,
    text-generation-inference's OpenAI shim, OpenAI itself if
    ``MIND_MEM_LLM_API_KEY`` is set, etc. The response's ``usage`` block is
    returned alongside the text when the server sends one.
    """
    import urllib.request

    from . import outbound_http

    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid URL scheme for LLM base_url: {config_value(base_url)!r}")

    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 512,
            "stream": False,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("MIND_MEM_LLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers=headers,
        method="POST",
    )
    with outbound_http.open_url(req, timeout=60) as resp:  # nosec B310 — base_url from env/config, validated by _validate_base_url (http/https only)
        body = json.loads(resp.read().decode())
    usage = body.get("usage") or {}
    prompt_tokens = _reported(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
    completion_tokens = _reported(usage.get("completion_tokens")) if isinstance(usage, dict) else None
    choices = body.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = str(msg.get("content", ""))
    return _ModelResponse(text, prompt_tokens, completion_tokens)


def _query_openai_compatible(prompt: str, model: str, base_url: str) -> str:
    """Text-only view of :func:`_openai_compatible_call` (legacy signature)."""
    return _openai_compatible_call(prompt, model, base_url).text


def _gate_check_local(model: str, *, label: str = "transformers") -> None:
    """Run :func:`mind_mem.model_gate.gate_check` before consuming a local
    checkpoint directory.

    Bypassed when:

      * ``MIND_MEM_SKIP_GATE=1`` is set (operator escape hatch).
      * ``model`` is not an existing path (HF hub IDs like
        ``"Qwen/Qwen3-8B"`` are not local checkpoints).
      * ``model`` resolves to a file rather than a directory
        (e.g. a single ``.gguf``); the gate audits HF-style directory
        checkpoints — single-file binaries fall outside its scope.

    Honours ``MIND_MEM_TRUST_WITHOUT_AUDIT=1`` to forward the same flag
    to :func:`gate_check` (still recorded in the registry as an
    auditable override). Raises ``RuntimeError`` when the gate refuses
    the load — mind-mem's contract is fail-closed, not warn-and-load.
    """
    if os.environ.get("MIND_MEM_SKIP_GATE") == "1":
        _log.debug("gate skipped via MIND_MEM_SKIP_GATE for %s", model)
        return
    from pathlib import Path

    p = Path(model).expanduser()
    if not p.exists():
        # Hub ID or otherwise non-local — gate doesn't apply. The backend will resolve via the HF cache; first-time
        # fetches are trusted to the existing transformers cache (if a future release wants to gate post-fetch, that's
        # a separate change).
        return
    if not p.is_dir():
        # Single-file binaries (.gguf, .bin) — not in scope for the
        # current gate, which manifests directories.
        return

    from mind_mem.model_gate import gate_check

    trust = os.environ.get("MIND_MEM_TRUST_WITHOUT_AUDIT") == "1"
    decision = gate_check(p, trust_without_audit=trust)
    if not decision.passed:
        raise RuntimeError(
            f"mind-mem gate refused load of {label} checkpoint at {config_value(model)!r}: "
            f"reason={decision.reason}; "
            f"set MIND_MEM_TRUST_WITHOUT_AUDIT=1 to override "
            f"(records an auditable entry in the gate ledger), "
            f"or MIND_MEM_SKIP_GATE=1 to bypass entirely."
        )
    _log.info(
        "gate %s for %s (%s)",
        "ALLOW" if decision.passed else "BLOCK",
        model,
        decision.reason,
    )


def _runs_model_code(model: str) -> bool:
    """True when the loader may run code files of *model*: a local folder under the audited override, nothing else.

    A hub name never does: its files can change between two loads, and the gate reads only folders of this disk.
    ``MIND_MEM_TRUST_WITHOUT_AUDIT`` is a variable of the operator, so no workspace file can switch this on.
    """
    return os.environ.get("MIND_MEM_TRUST_WITHOUT_AUDIT") == "1" and os.path.isdir(os.path.expanduser(model))


def _transformers_call(prompt: str, model: str) -> _ModelResponse:
    """Load the model in-process and run a single generate call.

    Caches the loaded model + tokenizer per *model* path so subsequent
    calls don't pay the load cost. Use only when no daemon is running;
    much slower than vLLM/Ollama for sustained workloads.

    Local directory checkpoints clear ``mind_mem.model_gate.gate_check``
    before the first load (per cached entry). HF hub IDs and single-file
    binaries pass that gate unread (:func:`_gate_check_local`), so they load
    weights and settings only, never code: see :func:`_runs_model_code`.

    Token counts come straight off the tensors, so this backend never needs
    the char estimator.
    """
    import torch  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    from mind_mem.causal_lm_loader import load_causal_lm

    cache = getattr(_transformers_call, "_cache", None)
    if cache is None:
        cache = {}
        _transformers_call._cache = cache  # type: ignore[attr-defined]
    if model not in cache:
        _gate_check_local(model, label="transformers")
        own_code = _runs_model_code(model)
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=own_code)  # nosec B615 — weights and settings only: see _runs_model_code; revision pinning is the operator's responsibility
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = load_causal_lm(  # nosec B615 — same justification as above
            model,
            auto_config=AutoConfig,
            auto_model=AutoModelForCausalLM,
            config_kwargs={"trust_remote_code": own_code},
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=own_code,
        )
        m.eval()
        cache[model] = (tok, m)
    tok, m = cache[model]
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    if hasattr(enc, "to"):
        enc = enc.to(m.device)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=512, do_sample=False)
    prompt_len = int(enc["input_ids"].shape[1])
    new_tokens = out[0][prompt_len:]
    return _ModelResponse(
        str(tok.decode(new_tokens, skip_special_tokens=True)),
        prompt_len,
        int(new_tokens.shape[0]),
    )


def _query_transformers(prompt: str, model: str) -> str:
    """Text-only view of :func:`_transformers_call` (legacy signature)."""
    return _transformers_call(prompt, model).text


def _query_llm(
    prompt: str,
    model: str,
    backend: str = "auto",
    *,
    ollama_url: str | None = None,
    workspace: str | None = None,
    operation: str = _USAGE_OPERATION,
) -> str:
    """Dispatch to the named backend. Returns empty string on failure.

    ``auto`` tries each backend of the list below in its order, until one
    returns a non-empty string.
    ``ollama_url`` pins the ollama endpoint (``extraction.ollama_url``);
    when ``None`` it resolves via ``OLLAMA_HOST`` env → ``localhost:11434``.

    This is the single chokepoint through which every extraction-side model
    call passes, so it is where token metering lives. Pass ``workspace`` and
    the call is counted into that workspace's ledger under ``operation``
    (see :mod:`mind_mem.usage_meter`); with ``workspace=None`` — the default,
    and what a caller that has no workspace gets — nothing is read, nothing
    is written, and the answer is byte-identical.

    An optional daily token cap (``mind-mem.json`` ->
    ``{"usage": {"daily_token_cap": N}}``) is checked **once, before any
    backend is touched**, and its
    :class:`~mind_mem.usage_meter.DailyTokenCapExceeded` is deliberately
    raised outside the per-backend ``except`` below: the cap is a refusal,
    not a backend failure, and must never decay into "try the next provider"
    or into an empty answer the caller reads as "the model had nothing".

    Every completed backend call is counted, including one that answered with
    an empty string and sent the loop on to the next provider — the provider
    charged for it either way.
    """
    if workspace is not None:
        from . import usage_meter

        usage_meter.check_cap(workspace)

    backends = [backend] if backend != "auto" else ["ollama", "mindllm", "vllm", "openai-compatible", "llama-cpp", "transformers"]
    for b in backends:
        try:
            if b == "ollama":
                res = _ollama_call(prompt, model, base_url=ollama_url)
            elif b in ("llama-cpp", "llama_cpp"):
                res = _llama_cpp_call(prompt, model)
            elif b == "vllm":
                res = _openai_compatible_call(prompt, model, _vllm_url())
            elif b in ("mindllm", "mind-llm", "mind_llm"):
                res = _openai_compatible_call(prompt, model, _mindllm_url())
            elif b in ("openai-compatible", "openai_compatible"):
                res = _openai_compatible_call(prompt, model, _oai_url())
            elif b == "transformers":
                res = _transformers_call(prompt, model)
            else:
                continue
        except (OSError, ValueError, RuntimeError, ImportError, HTTPException):
            continue
        if workspace is not None:
            _record_model_call(workspace, operation, prompt, res)
        if res.text:
            return res.text
    return ""


def _record_model_call(workspace: str, operation: str, prompt: str, res: _ModelResponse) -> None:
    """Post one completed backend call to the workspace token ledger.

    Metering is bookkeeping about a call that already happened — it must not
    be able to turn a good answer into an exception. A ledger that cannot be
    written is logged and dropped, exactly as the read path degrades.
    """
    from . import usage_meter

    try:
        usage_meter.record_model_call(
            workspace,
            operation=operation,
            prompt=prompt,
            response=res.text,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
        )
    except (OSError, ValueError, HTTPException) as exc:
        _log.warning("usage_meter_record_failed: %s", type(exc).__name__)


# ---------------------------------------------------------------------------
# JSON extraction from LLM output
# ---------------------------------------------------------------------------


def _parse_json_from_response(text: str) -> list[dict]:
    """Extract a JSON array from LLM output, tolerating markdown fences."""
    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    # Find the JSON array
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except (json.JSONDecodeError, TypeError):
            pass
    return []


def _framed_prompt(template: str, text: str, **fields: str) -> str:
    """*template* over the first 2000 characters of *text*, which stand inside of the data frame, under its note."""
    return f"{DATA_PREAMBLE}\n\n{template.format(text=mark(text[:2000]), **fields)}"


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

_ENTITY_PROMPT = """\
Extract entities from the following text. Return a JSON array of objects, \
each with keys: "name" (string), "type" (one of: person, place, date, \
organization, decision, tool, project), "context" (short phrase).

Only return the JSON array, no explanation.
Copy each name and context verbatim from the text; do not add outside facts.

Text: {text}

JSON:"""


def extract_entities(
    text: str,
    model: str = "qwen3.5:9b",
    backend: str = "auto",
    *,
    workspace: str | None = None,
    ollama_url: str | None = None,
) -> list[dict]:
    """Extract entities (people, places, dates, decisions) from text.

    Args:
        text: Input text to extract entities from.
        model: LLM model name (default: qwen3.5:9b).
        backend: Backend to use ("auto", "ollama", "llama-cpp").
        workspace: Workspace root — anchors extraction-feedback telemetry.
        ollama_url: Optional ollama endpoint (``extraction.ollama_url``);
            defaults via ``OLLAMA_HOST`` env → ``localhost:11434``.

    Returns:
        List of entity dicts with keys: name, type, context.
        Returns empty list if no LLM backend is available.
    """
    if not text or not text.strip():
        return []
    if not is_available(backend, ollama_url=ollama_url):
        return []
    prompt = _framed_prompt(_ENTITY_PROMPT, text)
    _start = time.monotonic()
    response = _query_llm(prompt, model, backend, ollama_url=ollama_url, workspace=workspace)
    _latency_ms = (time.monotonic() - _start) * 1000.0
    if not response:
        _record_extraction_feedback(model, "entities", len(text), 0, _latency_ms, workspace=workspace)
        return []
    entities = _parse_json_from_response(response)
    validated = validate_extraction_output(entities, "entities")
    _record_extraction_feedback(model, "entities", len(text), len(validated), _latency_ms, workspace=workspace)
    return validated


# ---------------------------------------------------------------------------
# Fact extraction
# ---------------------------------------------------------------------------

_FACT_PROMPT = """\
Extract factual claims from the following text. Return a JSON array of \
objects, each with keys: "claim" (string, one sentence), "confidence" \
(float 0-1), "category" (one of: identity, event, preference, relation, \
negation, plan, state).

Only return the JSON array, no explanation.
Copy each claim verbatim from the text; do not paraphrase or add outside facts.

Text: {text}

JSON:"""


def extract_facts(
    text: str,
    model: str = "qwen3.5:9b",
    backend: str = "auto",
    *,
    workspace: str | None = None,
    ollama_url: str | None = None,
) -> list[dict]:
    """Extract factual claims from text.

    Args:
        text: Input text to extract facts from.
        model: LLM model name (default: qwen3.5:9b).
        backend: Backend to use ("auto", "ollama", "llama-cpp").
        workspace: Workspace root — anchors extraction-feedback telemetry.
        ollama_url: Optional ollama endpoint (``extraction.ollama_url``);
            defaults via ``OLLAMA_HOST`` env → ``localhost:11434``.

    Returns:
        List of fact dicts with keys: claim, confidence, category.
        Returns empty list if no LLM backend is available.
    """
    if not text or not text.strip():
        return []
    if not is_available(backend, ollama_url=ollama_url):
        return []
    prompt = _framed_prompt(_FACT_PROMPT, text)
    _start = time.monotonic()
    response = _query_llm(prompt, model, backend, ollama_url=ollama_url, workspace=workspace)
    _latency_ms = (time.monotonic() - _start) * 1000.0
    if not response:
        _record_extraction_feedback(model, "facts", len(text), 0, _latency_ms, workspace=workspace)
        return []
    facts = _parse_json_from_response(response)
    validated = validate_extraction_output(facts, "facts")
    _record_extraction_feedback(model, "facts", len(text), len(validated), _latency_ms, workspace=workspace)
    return validated


def _record_extraction_feedback(
    model: str,
    operation: str,
    input_length: int,
    output_count: int,
    latency_ms: float,
    workspace: str | None = None,
) -> None:
    """Best-effort ExtractionFeedback.record wrapper. Never raises."""
    try:
        from .extraction_feedback import ExtractionFeedback

        ExtractionFeedback(workspace=workspace).record(
            model=model,
            operation=operation,
            input_length=input_length,
            output_count=output_count,
            latency_ms=latency_ms,
        )
    except Exception as exc:  # pragma: no cover — best-effort telemetry
        _log.debug("extraction_feedback_skipped: %s", exc)


# ---------------------------------------------------------------------------
# Relation extraction — typed triples for the knowledge graph
# ---------------------------------------------------------------------------

_RELATION_PROMPT = """\
Extract typed relationships from the following text. Return a JSON array \
of objects, each with keys: "subject" (string), "predicate" (one of: \
{predicates}), "object" (string), "confidence" (float 0-1).

Only use predicates from the list above. Only return the JSON array, no \
explanation.

Text: {text}

JSON:"""

_MAX_ENTITY_NAME_LEN = 512


def extract_relations(
    text: str,
    model: str = "qwen3.5:9b",
    backend: str = "auto",
    *,
    workspace: str | None = None,
    ollama_url: str | None = None,
) -> list[dict]:
    """Extract typed relation triples from text.

    The prompt is constrained to the :class:`~mind_mem.knowledge_graph.Predicate`
    vocabulary; triples whose predicate falls outside it (or whose
    subject/object is empty or oversized) are dropped at validation.
    The extractor model is whatever the extraction config names — no
    training happens here; poor yield is surfaced by the backfill
    metrics, not patched in code.

    Returns:
        List of dicts with keys: subject, predicate, object, confidence.
        Empty list when no LLM backend is available.
    """
    from .knowledge_graph import Predicate

    if not text or not text.strip():
        return []
    if not is_available(backend, ollama_url=ollama_url):
        return []
    vocabulary = ", ".join(p.value for p in Predicate)
    prompt = _framed_prompt(_RELATION_PROMPT, text, predicates=vocabulary)
    _start = time.monotonic()
    response = _query_llm(prompt, model, backend, ollama_url=ollama_url, workspace=workspace)
    _latency_ms = (time.monotonic() - _start) * 1000.0
    if not response:
        _record_extraction_feedback(model, "relations", len(text), 0, _latency_ms, workspace=workspace)
        return []
    triples = _parse_json_from_response(response)
    validated: list[dict] = []
    for tri in triples:
        subject = str(tri.get("subject", "")).strip()
        obj = str(tri.get("object", "")).strip()
        if not subject or not obj:
            continue
        if len(subject) > _MAX_ENTITY_NAME_LEN or len(obj) > _MAX_ENTITY_NAME_LEN:
            continue
        try:
            pred = Predicate.from_str(str(tri.get("predicate", "")))
        except ValueError:
            continue
        conf = tri.get("confidence", 0.5)
        try:
            conf = float(conf)
        except OverflowError:
            continue
        except (ValueError, TypeError):
            conf = 0.5
        if not math.isfinite(conf):
            continue
        conf = max(0.0, min(1.0, conf))
        validated.append(
            {
                "subject": subject,
                "predicate": pred.value,
                "object": obj,
                "confidence": conf,
            }
        )
    _record_extraction_feedback(model, "relations", len(text), len(validated), _latency_ms, workspace=workspace)
    return validated


# ---------------------------------------------------------------------------
# Block enrichment
# ---------------------------------------------------------------------------


def enrich_block(
    block: dict,
    model: str = "qwen3.5:9b",
    backend: str = "auto",
    enabled: bool = False,
    *,
    workspace: str | None = None,
    ollama_url: str | None = None,
) -> dict:
    """Add LLM-extracted metadata to a memory block.

    When disabled, returns the block unchanged. When enabled, clears previous
    optional model annotations before regeneration, including on backend
    unavailability or refusal. Ranked source fields remain unchanged.

    Args:
        block: A recall result dict (must have "excerpt" or "content" key).
        model: LLM model name.
        backend: Backend to use.
        enabled: Whether LLM extraction is enabled.
        workspace: Workspace root — anchors extraction-feedback telemetry.

    Returns:
        The block dict, potentially with added "llm_entities" and "llm_facts" keys.
    """
    if not enabled:
        return block
    text = block.get("excerpt", block.get("content", ""))
    if not isinstance(text, str) or not text:
        return block
    # Clear only our optional annotations before attempting regeneration, so a
    # failed/refused model call cannot retain a previous unvalidated answer.
    for field in ("llm_entities", "llm_facts", "llm_enrichment"):
        block.pop(field, None)
    from .compliance.redaction import MODE_OFF, redact, redaction_chain_for_workspace, resolve_mode

    mode = resolve_mode(workspace) if workspace is not None else MODE_OFF
    detectors = redaction_chain_for_workspace(workspace) if workspace is not None and mode != MODE_OFF else ()
    # The source supplied to the optional model is screened as well as its
    # returned annotations. This does not alter the ranked excerpt itself.
    text = redact(text[:2000], mode=mode, detectors=detectors).text
    if not is_available(backend, ollama_url=ollama_url):
        return block
    entities = extract_entities(text, model=model, backend=backend, workspace=workspace, ollama_url=ollama_url)
    facts = extract_facts(text, model=model, backend=backend, workspace=workspace, ollama_url=ollama_url)
    entities = validate_extraction_output(entities, "entities", source=text)
    facts = validate_extraction_output(facts, "facts", source=text)
    # A new detector match in model output is a refusal, never an unchecked
    # rewrite after source-span validation. Publish both lists atomically.
    for item in entities + facts:
        for value in item.values():
            if isinstance(value, str) and redact(value, mode=mode, detectors=detectors).changed:
                raise ValueError("llm enrichment output requires redaction; refusing annotations")
    if entities:
        block["llm_entities"] = entities
    if facts:
        block["llm_facts"] = facts
    block["llm_enrichment"] = {
        "status": "source_spans_validated" if entities or facts else "no_admissible_annotations",
        "source_block_id": block.get("_id", block.get("id")),
        "source_file": block.get("file", block.get("_source_file")),
        "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "input_scope": "first_2000_characters_after_configured_redaction",
        "semantic_verification": "not_established",
        "classification": "model_proposed",
        "evidence_status": "unproven_supplement",
    }
    return block


def enrich_results(
    results: list[dict],
    workspace: str = ".",
) -> list[dict]:
    """Enrich a list of recall results using LLM extraction per config.

    Reads extraction config from mind-mem.json.  When disabled (default),
    returns results unchanged with zero overhead.

    Two gates apply: ``extraction.enabled`` AND
    ``extraction.enrich_on_recall`` (default false). The second gate
    exists because this function sits on the recall hot path — with it
    off, ``extraction.enabled: true`` powers write-path ingestion
    (relation backfill) without taxing every query.

    Args:
        results: List of recall result dicts.
        workspace: Workspace root path for config loading.

    Returns:
        The same list, potentially with LLM metadata added to each block.
    """
    config = load_config(workspace)
    if not config.get("enabled", False):
        return results
    if not config.get("enrich_on_recall", False):
        return results
    from .ollama_host import ollama_base_url

    model = config.get("model", "qwen3.5:9b")
    backend = config.get("backend", "auto")
    # Fully resolved here (extraction.ollama_url > OLLAMA_HOST > default)
    # so every per-block call below hits one consistent endpoint.
    ollama_url = ollama_base_url(config)
    for block in results:
        enrich_block(block, model=model, backend=backend, enabled=True, workspace=workspace, ollama_url=ollama_url)
    return results

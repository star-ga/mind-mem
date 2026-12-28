#!/usr/bin/env python3
"""Real `Compressor` implementations for mind_mem.recompaction. Zero new deps.

`recompaction.py` defines the fixed-point re-compression loop and injects a
``Compressor = Callable[[str, list[dict]], str]``. This module supplies the
concrete compressors that satisfy that contract:

* :class:`EchoCompressor` — returns its input verbatim. The trivially-
  converging control: any harness measuring recompaction quality must score
  this compressor at perfect convergence and perfect fact retention, or the
  harness itself (not the model) is broken.
* :class:`OllamaCompressor` — calls a local ollama model over HTTP.

Purity is load-bearing here, not a nicety. ``recompact_cluster`` stops when a
pass returns bytes identical to its input; a compressor that is not pure
w.r.t. its inputs (uses the wall clock, real randomness, or non-zero sampling
temperature) can never legitimately reach that fixed point — the same
discipline the module docstring in ``recompaction.py`` names for
evidence-chain preimages. :class:`OllamaCompressor` therefore pins
``temperature=0`` and a fixed integer ``seed`` in the ollama request options
on every call.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from . import outbound_http
from .data_marking import DATA_PREAMBLE, mark, may_stand_outside, strip_markers
from .ollama_host import ollama_base_url as _ollama_base_url
from .path_redact import config_value

_DEFAULT_TIMEOUT_S = 60.0
_ALLOWED_SCHEMES = ("http", "https")

_PROMPT_TEMPLATE = """{note}

You are re-compressing a cluster of related memory blocks into a single \
tight summary. Re-read the sibling blocks below together with the current \
summary, then emit a TIGHTER summary that PRESERVES EVERY FACT (every \
number, identifier, date, name, and decision) — do not drop or generalize \
any fact. If the current summary is already minimal and complete, return it \
VERBATIM, unchanged. Return ONLY the summary text: no preamble, no \
markdown code fences, no explanation of what you did.

Current summary:
{current}

Sibling blocks:
{siblings}

Tighter summary:"""


class CompressorError(RuntimeError):
    """A compressor call failed. Never swallowed into a silent input echo.

    Returning the input on error would look, byte-for-byte, exactly like a
    real fixed point to `recompact_cluster` — that would fake convergence
    rather than report the outage. Every failure path here raises instead.
    """


def _echo(current_text: str, blocks: list[dict[str, Any]]) -> str:
    return current_text


def EchoCompressor() -> Callable[[str, list[dict[str, Any]]], str]:  # noqa: N802 - factory named like the type it returns
    """Return a `Compressor` that returns its input verbatim.

    The trivially-converging control for benchmark baselining: it converges
    on the first pass (``recompact_cluster`` sees ``rewritten == current``
    immediately) and loses zero facts, so a benchmark run against it must
    score ``convergence_rate == 1.0`` and ``fact_retention == 1.0``.
    """
    return _echo


def _render_siblings(blocks: list[dict[str, Any]]) -> str:
    """Render sibling blocks as scannable text for the prompt.

    Mirrors the `_block_body` convention in `recompaction.py`: prefer an
    explicit ``body`` field, else join public (non ``_``) field values.
    """
    lines: list[str] = []
    for block in blocks:
        bid = str(block.get("_id", "?"))
        if "body" in block and isinstance(block["body"], str):
            text = block["body"]
        else:
            parts = [str(v) for k, v in block.items() if not k.startswith("_") and isinstance(v, (str, int, float))]
            text = " ".join(parts)
        if may_stand_outside("id", bid) or bid == "?":
            lines.append(f"[{bid}] {mark(text)}")
        else:
            lines.append(f"[?] {mark(f'id: {bid} {text}')}")
    return "\n".join(lines)


# Preamble sentences a chat-tuned model tends to prepend before the actual
# summary. Stripped deterministically — a paraphrasing preamble that varies
# call to call would prevent the fixed point from ever being reached.
_PREAMBLE_RE = re.compile(
    r"^\s*(here'?s?\s+(is\s+)?the\s+.*?:|sure[,.]?\s*here'?s?\s+.*?:|summary:|tighter summary:)\s*",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\n(.*)\n```$", re.DOTALL)


def _clean_response(raw: str) -> str:
    """Deterministically strip markdown fences and LLM preamble.

    Idempotent by construction (each sub-step only removes a fixed prefix or
    fence wrapper) — cleaning an already-clean string is a no-op, which is
    required for the fixed point: `recompact_cluster` compares cleaned output
    to the previous cleaned output, not raw model text.
    """
    text = strip_markers(raw).strip()  # a model that copies the frame back must not put it into the store
    fence_match = _FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    text = _PREAMBLE_RE.sub("", text).strip()
    return text


class OllamaCompressor:
    """Compressor backed by a local ollama model over HTTP.

    Calls ``POST {host}/api/generate`` with ``stream=false`` and
    ``options.temperature=0`` / ``options.seed={seed}`` pinned so repeated
    calls with identical inputs are byte-identical (see module docstring).
    Uses only ``urllib.request`` + ``json`` from the stdlib — no new
    dependency.
    """

    def __init__(
        self,
        model: str,
        host: str | None = None,
        temperature: float = 0.0,
        seed: int = 0,
        timeout: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        if not model:
            raise ValueError("model must be a non-empty string")
        if temperature != 0.0:
            # Non-zero sampling temperature breaks purity w.r.t. inputs —
            # the whole fixed-point argument depends on temperature=0.
            raise ValueError("OllamaCompressor requires temperature=0.0 for a well-defined fixed point")
        if host is None:
            # OLLAMA_HOST env > http://localhost:11434 (legacy default) —
            # see ollama_host.ollama_base_url for the full precedence.
            host = _ollama_base_url()
        scheme = urllib.parse.urlparse(host).scheme.lower()
        if scheme not in _ALLOWED_SCHEMES:
            # Reject file:/ and custom schemes up front (B310) — the host is
            # an operator config value, but a misconfiguration must never let
            # urlopen touch the local filesystem or an unexpected transport.
            raise ValueError(f"OllamaCompressor host scheme must be one of {_ALLOWED_SCHEMES}, got {scheme!r}")
        self._model = model
        self._host = host.rstrip("/")
        self._temperature = temperature
        self._seed = seed
        self._timeout = timeout

    def __call__(self, current_text: str, blocks: list[dict[str, Any]]) -> str:
        prompt = _PROMPT_TEMPLATE.format(note=DATA_PREAMBLE, current=mark(current_text), siblings=_render_siblings(blocks))
        body = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self._temperature, "seed": self._seed},
        }
        raw_response = self._post(body)
        return _clean_response(raw_response)

    def _post(self, body: dict[str, Any]) -> str:
        url = f"{self._host}/api/generate"
        # Defense-in-depth scheme guard at the call site (B310): _host is
        # validated in __init__, but re-check here so the urlopen can never
        # be reached with a non-http(s) scheme.
        if urllib.parse.urlparse(url).scheme.lower() not in _ALLOWED_SCHEMES:
            raise CompressorError(f"refusing non-http(s) ollama url: {config_value(url)!r}")
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with outbound_http.open_url(req, timeout=self._timeout) as resp:  # nosec B310 — scheme validated to http/https only by __init__ and the _post guard above
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise CompressorError(f"ollama returned HTTP {status} for model {config_value(self._model)!r}")
                raw = resp.read()
        except urllib.error.URLError as exc:
            raise CompressorError(f"ollama request failed: {exc}") from exc
        except TimeoutError as exc:
            raise CompressorError(f"ollama request timed out after {self._timeout}s: {exc}") from exc

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CompressorError(f"ollama returned malformed json: {exc}") from exc

        if not isinstance(payload, dict) or "response" not in payload:
            raise CompressorError(f"ollama response missing 'response' field: {payload!r}")
        response_text = payload["response"]
        if not isinstance(response_text, str):
            raise CompressorError(f"ollama 'response' field is not a string: {type(response_text)!r}")
        return response_text


__all__ = ["CompressorError", "EchoCompressor", "OllamaCompressor"]

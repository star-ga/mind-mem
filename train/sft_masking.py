"""Answer-only loss for supervised fine-tuning.

Only the tokens the model itself writes (assistant turns, including their
end-of-turn marker) carry a training label. Every other position carries
``IGNORE`` (-100), the value the causal-LM loss skips.

Assistant spans are found from the chat template itself, so the method works
for any template: for each assistant turn ``i`` the span runs from the end of
``template(messages[:i], add_generation_prompt=True)`` to the end of
``template(messages[:i + 1])``. That only holds when every rendered prefix is
a token prefix of the full render; a template that rewrites earlier turns
(for example by dropping reasoning from history) is refused rather than
masked wrongly.

Pure Python, no framework import: the training scripts feed the features to
their trainer, and ``check_batch`` is the gate they run on the first batch.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

IGNORE = -100


class TemplateMaskError(ValueError):
    """The chat template does not render prefixes as token prefixes."""


class MaskGateError(AssertionError):
    """A batch carries labels outside the assistant spans."""


def _render(tokenizer: Any, messages: Sequence[Mapping[str, str]], *, generation: bool) -> list[int]:
    out = tokenizer.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=generation)
    if isinstance(out, Mapping):
        out = out["input_ids"]
    if out and isinstance(out[0], list):  # a batch of one
        out = out[0]
    return [int(t) for t in out]


def _require_prefix(prefix: list[int], full: list[int], where: str) -> None:
    if full[: len(prefix)] != prefix:
        raise TemplateMaskError(f"chat template rewrites earlier tokens at {where}; cannot mask by prefix")


def assistant_spans(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> tuple[list[int], list[tuple[int, int]]]:
    """Return the full token ids and the ``[start, end)`` span of each assistant turn."""
    full = _render(tokenizer, messages, generation=False)
    spans: list[tuple[int, int]] = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        before = _render(tokenizer, messages[:i], generation=True)
        upto = _render(tokenizer, messages[: i + 1], generation=False)
        _require_prefix(before, upto, f"assistant turn {i}")
        _require_prefix(upto, full, f"assistant turn {i}")
        if spans and before[: spans[-1][1]] != full[: spans[-1][1]]:
            raise TemplateMaskError(f"chat template rewrites earlier tokens before assistant turn {i}")
        spans.append((len(before), len(upto)))
    return full, spans


def encode_chat(tokenizer: Any, messages: Sequence[Mapping[str, str]], *, max_length: int) -> dict[str, Any]:
    """Tokenize one chat; labels are the token ids inside assistant spans, ``IGNORE`` elsewhere."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    full, spans = assistant_spans(tokenizer, messages)
    labels = [IGNORE] * len(full)
    for start, end in spans:
        labels[start:end] = full[start:end]
    ids = full[:max_length]
    labels = labels[:max_length]
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
        "n_assistant": sum(1 for lab in labels if lab != IGNORE),
    }


def prepare_rows(
    tokenizer: Any, rows: Iterable[Mapping[str, Any]], *, max_length: int
) -> tuple[list[dict[str, Any]], list[int]]:
    """Encode rows; return the features and the indices of rows left with no assistant token."""
    feats: list[dict[str, Any]] = []
    dropped: list[int] = []
    for index, row in enumerate(rows):
        feat = encode_chat(tokenizer, row["messages"], max_length=max_length)
        if feat["n_assistant"] == 0:
            dropped.append(index)
            continue
        feat["row"] = index
        feats.append(feat)
    return feats, dropped


def pad_collate(features: Sequence[Mapping[str, Any]], *, pad_id: int) -> dict[str, list[Any]]:
    """Right-pad a batch; padded labels are ``IGNORE`` and padded attention is 0."""
    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, list[Any]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = width - len(f["input_ids"])
        batch["input_ids"].append(list(f["input_ids"]) + [pad_id] * pad)
        batch["attention_mask"].append(list(f["attention_mask"]) + [0] * pad)
        batch["labels"].append(list(f["labels"]) + [IGNORE] * pad)
    if all("weight" in f for f in features):
        batch["weight"] = [float(f["weight"]) for f in features]
    return batch


def check_batch(
    tokenizer: Any, rows: Sequence[Mapping[str, Any]], features: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    """Gate: trainable tokens equal assistant tokens, and system-prompt tokens carry ``IGNORE``.

    ``rows`` are the source rows of ``features`` (matched by each feature's
    ``row`` index when present, else by position).
    """
    trainable = sum(sum(1 for lab in f["labels"] if lab != IGNORE) for f in features)
    expected = 0
    system_checked = 0
    for pos, f in enumerate(features):
        messages = rows[f.get("row", pos)]["messages"]
        full, spans = assistant_spans(tokenizer, messages)
        in_span = sum(min(end, len(f["labels"])) - min(start, len(f["labels"])) for start, end in spans)
        expected += in_span
        if messages and messages[0].get("role") == "system":
            sys_ids = _render(tokenizer, messages[:1], generation=False)
            _require_prefix(sys_ids, full, "system prompt")
            labels = f["labels"][: len(sys_ids)]
            if not labels or any(lab != IGNORE for lab in labels):
                raise MaskGateError("a system-prompt token carries a training label")
            system_checked += len(sys_ids)
        if f.get("n_assistant") is not None and f["n_assistant"] != in_span:
            raise MaskGateError(f"row {f.get('row', pos)}: recorded assistant count differs from the template spans")
    if trainable != expected:
        raise MaskGateError(f"trainable tokens {trainable} != assistant tokens {expected}")
    return {"trainable": trainable, "assistant": expected, "system_tokens_checked": system_checked}

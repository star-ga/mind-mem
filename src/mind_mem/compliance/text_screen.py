# Copyright 2026 STARGA, Inc.
"""The redaction policy at a door that lands text without a proposal: a message, an inbox file, a tool output, an import.

``v4.redaction`` decides, as it does for ``propose_update``: ``off`` returns
the text at the cost of one look at the config, ``flag`` records what was
found, ``redact`` replaces each finding, ``reject`` refuses the write before
anything is stored. One pass over the texts of one record leaves one entry in
the audit ledger, also when it found nothing. A policy that does not parse, a
detector that fails and a ledger that takes no entry refuse the write too.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from .audit import record_redaction
from .detectors import DetectorSpecError
from .reason_screen import CONFIG_INVALID, DETECTOR_FAILED, REFUSED
from .redaction import MODE_OFF, MODE_REDACT, RedactionConfigError, RedactionRefused, redact, redaction_chain_for_workspace, resolve_mode

__all__ = ["TextRefused", "TextScreen"]

#: Fields of a block that the program itself writes: ids, states, dates and hashes.
_PROGRAM_FIELDS = frozenset(
    {"type", "Type", "Status", "IngestTier", "Date", "Timestamp", "ContentHash", "TransformHash", "TranscriptHash", "ThumbnailHash"}
    | {"DocumentHash", "ChunkerConfigDigest", "ChunkerId", "ChunkerVersion", "DocumentEncoding", "ImportBatch", "DerivedFrom"}
)


class TextRefused(ValueError):
    """The policy refuses to store the text. The message names the detectors and the way out, never a value."""

    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"{key}: {message}")
        self.key = key


class TextScreen:
    """The policy of one workspace, read once for a run of records."""

    def __init__(self, workspace: str) -> None:
        self._workspace = workspace
        try:
            self._mode = resolve_mode(workspace)
            self._chain = () if self._mode == MODE_OFF else redaction_chain_for_workspace(workspace)
        except RedactionConfigError as exc:
            raise TextRefused(CONFIG_INVALID, f"the redaction policy is malformed: {exc}") from exc

    @property
    def is_off(self) -> bool:
        return self._mode == MODE_OFF

    def texts(self, values: Mapping[str, str], *, target: str, fixed: Collection[str] = ()) -> dict[str, str]:
        """*values* as the policy lets them reach disk. A name in *fixed* says who or where: it is refused, never rewritten."""
        if self._mode == MODE_OFF:
            return dict(values)
        try:
            whole = redact("\n".join(values.values()), mode=self._mode, detectors=self._chain)
            out = {name: redact(text, mode=self._mode, detectors=self._chain).text for name, text in values.items()}
        except RedactionRefused as exc:
            self._record(exc.result, target)
            raise TextRefused(REFUSED, f"{target}: {exc}. Take the value out, or set v4.redaction.mode to 'redact'") from None
        except DetectorSpecError:  # no plugin text and no input text in the message
            raise TextRefused(DETECTOR_FAILED, f"{target}: a configured detector could not complete valid screening") from None
        if any(name.endswith(_KEY) and out[name] != values[name] for name in values):
            raise TextRefused(REFUSED, f"{target}: the name of a field holds a finding, and a name is never rewritten")
        if changed := [name for name in fixed if name in values and out[name] != values[name]]:
            raise TextRefused(
                REFUSED, f"{target}: {', '.join(name.lstrip('.') for name in changed)} holds a finding, and a name is never rewritten"
            )
        self._record(whole, target)
        return out if self._mode == MODE_REDACT else dict(values)

    def structure(self, value: Any, *, target: str) -> Any:
        """A copy of the JSON-shaped *value* with each text in it, at any depth, through :meth:`texts`."""
        if self._mode == MODE_OFF:
            return value
        return _with_texts(value, "", self.texts(dict(_texts_in(value, "")), target=target))

    def each(self, values: Sequence[Any], *, target: str) -> list[Any]:
        """The *values* that the policy lets reach disk, each one as :meth:`structure` gives it, under one entry in the ledger."""
        if self._mode == MODE_OFF:
            return list(values)
        kept, looked_at = [], list[str]()
        for value in values:
            given = dict(_texts_in(value, ""))
            looked_at += given.values()
            try:
                out = {name: redact(text, mode=self._mode, detectors=self._chain).text for name, text in given.items()}
            except (RedactionRefused, DetectorSpecError):
                continue
            if not any(name.endswith(_KEY) and out[name] != given[name] for name in given):
                kept.append(_with_texts(value, "", out if self._mode == MODE_REDACT else given))
        try:
            whole = redact("\n".join(looked_at), mode=self._mode, detectors=self._chain)
        except RedactionRefused as exc:
            whole = exc.result
        except DetectorSpecError:
            return []
        self._record(whole, target)
        return kept

    def block(self, block: Mapping[str, Any], *, target: str, fixed: Collection[str] = ()) -> dict[str, Any]:
        """A copy of *block* with each text that the program did not write itself through :meth:`texts`."""
        if self._mode == MODE_OFF:
            return dict(block)
        given = {name: value for name, value in block.items() if not name.startswith("_") and name not in _PROGRAM_FIELDS}
        screened = self.texts(dict(_texts_in(given, "")), target=target, fixed=[f".{name}" for name in fixed])
        return {**block, **_with_texts(given, "", screened)}

    def _record(self, result: Any, target: str) -> None:
        try:
            record_redaction(self._workspace, result, target=target)
        except Exception as exc:  # whatever stopped it, a pass with no entry stores nothing
            message = f"{target}: the audit ledger did not take the entry of the screen, so the text is not stored"
            raise TextRefused(REFUSED, message) from exc


#: The end of the place of a field's own name, beside the place of its value.
_KEY = " (its name)"


def _inner(place: str, name: object) -> str:
    """The place of the field *name* below *place*: a dot inside of a name is written so that no two fields share a place."""
    return f"{place}." + str(name).replace("\\", "\\\\").replace(".", "\\.")


def is_field_name(place: str, known: Collection[str] = ()) -> bool:
    """True for the place of a name that the program gives itself: one of *known*."""
    return place.endswith(_KEY) and place[: -len(_KEY)] in known


def _texts_in(value: Any, place: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield place, value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            if not str(name).isidentifier() or len(str(name)) > 16:  # a short plain word is no finding
                yield _inner(place, name) + _KEY, str(name)
            yield from _texts_in(item, _inner(place, name))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _texts_in(item, f"{place}[{index}]")


def _with_texts(value: Any, place: str, texts: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return texts[place]
    if isinstance(value, Mapping):
        return {name: _with_texts(item, _inner(place, name), texts) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_with_texts(item, f"{place}[{index}]", texts) for index, item in enumerate(value)]
    return value

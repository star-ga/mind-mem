# Copyright 2026 STARGA, Inc.
"""A field of a block as text: a file that a person edits by hand can hold a list where a text belongs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["FieldTypeError", "tags_of", "text_of_field"]


class FieldTypeError(ValueError):
    """A field of a block holds another type than its reader needs. The text names the block, the field and the type, no value."""

    def __init__(self, block: Mapping[str, Any], name: str, value: object) -> None:
        #: What a reply and a report may show.
        self.words = f"{block.get('_id', '?')}: {name} is a {type(value).__name__}, not a text"
        super().__init__(self.words)


def text_of_field(block: Mapping[str, Any], name: str, default: str = "") -> str:
    """The text of field *name*; *default* when the field is absent or empty (a bare ``Date:`` parses as an empty list).

    Raises:
        FieldTypeError: the field holds a list, a mapping or a number.
    """
    value = block.get(name)
    if value is None or value == "" or value == []:
        return default
    if not isinstance(value, str):
        raise FieldTypeError(block, name, value)
    return value


def tags_of(block: Mapping[str, Any]) -> list[str]:
    """The tags of *block* in lower case, written on one line with commas or as a list of texts.

    Raises:
        FieldTypeError: the field holds something else.
    """
    value = block.get("Tags")
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        items = [part for item in value for part in item.split(",")]
    else:
        items = text_of_field(block, "Tags").split(",")
    return [tag.strip().lower() for tag in items if tag.strip()]

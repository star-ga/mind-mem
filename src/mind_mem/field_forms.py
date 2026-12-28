# Copyright 2026 STARGA, Inc.
"""The form of a field in a block that a person wrote by hand, for the validator.

The parser gives a list where the lines below a field are list items. A list in a field of one value is a
finding that the validator names. It is not an error of the validator, which would refuse every approval.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

from .derivation_closure import is_tombstoned


def one_of(value: Any, allowed: Collection[str]) -> bool:
    """True for one text of *allowed*."""
    return isinstance(value, str) and value in allowed


def status_ok(value: Any, allowed: Collection[str]) -> bool:
    """True for no status, one of *allowed*, or the tombstone, which an erase can write in every corpus."""
    return not value or is_tombstoned(value) or one_of(value, allowed)


def ids_or_none(value: Any, id_re: re.Pattern[str]) -> bool:
    """True for ``none``, one id, or a list of ids."""
    ids = value if isinstance(value, list) else [value]
    return value == "none" or all(isinstance(one, str) and id_re.match(one) is not None for one in ids)


def tags_of(value: Any) -> set[str]:
    """The tags of a ``Tags`` field: a text with commas, or a list."""
    text = value if isinstance(value, str) else ",".join(map(str, value or ()))
    return {tag.strip() for tag in text.split(",") if tag.strip()}

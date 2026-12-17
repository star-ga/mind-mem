# Copyright 2026 STARGA, Inc.
"""Bounded, read-only Weaviate export for migration imports.

Weaviate objects carry caller-defined properties, so a record's text comes
from one declared property, never a guess. The export walks one collection
with the REST cursor (``GET /v1/objects?class=<name>&limit=<n>&after=<uuid>``):
each page starts after the last object id of the page before, and a short or
empty page ends the walk. Vectors are not requested. Nothing is written to
the source; records land quarantined, like every import.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ._endpoint_http import Bounds, EndpointReader, api_key_from_env
from ._shared import MAX_METADATA_VALUE_LEN, clean_text, flatten_metadata
from .records import ImportParseError, ImportRecord

__all__ = ["parse_weaviate", "read_weaviate"]

MAX_COLLECTION_LENGTH = 255


def _page_objects(page: Mapping[str, Any], number: int, collection: str, seen: set[str]) -> list[Mapping[str, Any]]:
    objects = page.get("objects", [])
    if not isinstance(objects, list):
        raise ImportParseError(f"weaviate page {number} is missing an objects array")
    for obj in objects:
        oid = obj.get("id") if isinstance(obj, Mapping) else None
        if not isinstance(oid, str) or not oid.strip():
            raise ImportParseError(f"weaviate page {number} holds an object without an id")
        if obj.get("class", collection) != collection:
            raise ImportParseError(f"weaviate page {number} returned an object of another collection")
        if oid in seen:
            raise ImportParseError(f"weaviate cursor repeated object {oid!r}; refusing a non-progressing export")
        seen.add(oid)
    return objects


def read_weaviate(
    endpoint: str, collection: str, *, api_key_env: str | None = None, bounds: Bounds | None = None
) -> tuple[Mapping[str, Any], ...]:
    """Read every object of *collection* from the Weaviate at *endpoint*, within *bounds*."""
    if not isinstance(collection, str) or not collection.strip() or len(collection) > MAX_COLLECTION_LENGTH:
        raise ImportParseError("weaviate imports require a collection name (--collection) of at most 255 characters")
    bounds = bounds or Bounds("weaviate")
    key = api_key_from_env(api_key_env, "weaviate")
    reader = EndpointReader(endpoint, bounds, {"Authorization": f"Bearer {key}"} if key is not None else {})
    objects: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    after: str | None = None
    while True:
        query = [("class", collection), ("limit", str(bounds.page_size))]
        if after is not None:
            query.append(("after", after))
        page = _page_objects(reader.get("/v1/objects", query), reader.requests, collection, seen)
        if len(objects) + len(page) > bounds.max_records:
            raise ImportParseError(f"weaviate result exceeds {bounds.max_records} records")
        objects.extend(page)
        if len(page) < bounds.page_size:
            return tuple(objects)
        after = str(page[-1]["id"])


def _created_at(raw: Any) -> str:
    """``creationTimeUnix`` (milliseconds since the epoch) as an ISO-8601 UTC timestamp, or ``""``."""
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return ""
    try:
        moment = datetime.fromtimestamp(raw / 1000, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return ""
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{raw % 1000:03d}Z"


def parse_weaviate(objects: Any, *, text_field: str = "text", collection: str = "") -> tuple[ImportRecord, ...]:
    """Map Weaviate objects to import records using a declared property text field."""
    if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > MAX_METADATA_VALUE_LEN:
        raise ImportParseError("weaviate text field must be a non-empty bounded string")
    if not isinstance(objects, (list, tuple)):
        raise ImportParseError("weaviate payload must be a list of objects")
    out: list[ImportRecord] = []
    seen: set[str] = set()
    for index, obj in enumerate(objects):
        oid = obj.get("id") if isinstance(obj, Mapping) else None
        if not isinstance(oid, str) or not oid.strip() or oid in seen:
            raise ImportParseError(f"weaviate object #{index} has a missing or repeated id")
        seen.add(oid)
        properties = obj.get("properties")
        if not isinstance(properties, Mapping):
            raise ImportParseError(f"weaviate object #{index} is missing object properties")
        text = clean_text(properties.get(text_field))
        if not text:
            raise ImportParseError(f"weaviate object #{index} property {text_field!r} is not non-empty text")
        flattened = flatten_metadata(properties)
        if collection:
            flattened = {**flattened, "weaviate_class": collection}
        out.append(
            ImportRecord(
                system="weaviate",
                external_id=oid,
                text=text,
                metadata=dict(sorted(flattened.items())),
                created_at=_created_at(obj.get("creationTimeUnix")),
            )
        )
    return tuple(out)

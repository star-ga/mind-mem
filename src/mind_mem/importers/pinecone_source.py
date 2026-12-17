# Copyright 2026 STARGA, Inc.
"""Bounded, read-only Pinecone export for migration imports.

Pinecone keeps embeddings plus caller-defined metadata, so a record's text
comes from one declared metadata field, never a guess. The export walks the
data-plane ``GET /vectors/list`` pages of one namespace and reads each page's
records with ``GET /vectors/fetch``; nothing is written to the index. The
vector values a fetch returns are dropped on read: a migration carries text
and metadata, not another system's embeddings.

API version pinned: ``X-Pinecone-Api-Version: 2025-04`` (list is offered for
serverless indexes). Records land quarantined, like every import.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._endpoint_http import Bounds, EndpointReader, api_key_from_env
from ._shared import MAX_METADATA_VALUE_LEN, clean_text, flatten_metadata
from .records import ImportParseError, ImportRecord

__all__ = ["API_VERSION", "parse_pinecone", "read_pinecone"]

API_VERSION = "2025-04"
MAX_ID_LENGTH = 512  # Pinecone record ids are 1 to 512 characters


def _page_ids(page: Mapping[str, Any], number: int, seen: set[str]) -> list[str]:
    listed = page.get("vectors", [])
    if not isinstance(listed, list):
        raise ImportParseError(f"pinecone list page {number} is missing a vectors array")
    ids: list[str] = []
    for entry in listed:
        vid = entry.get("id") if isinstance(entry, Mapping) else None
        if not isinstance(vid, str) or not 1 <= len(vid) <= MAX_ID_LENGTH or not vid.strip():
            raise ImportParseError(f"pinecone list page {number} holds an entry without a valid id")
        if vid in seen:
            raise ImportParseError(f"pinecone list repeated id {vid!r}; refusing a non-progressing export")
        seen.add(vid)
        ids.append(vid)
    return ids


def _fetched(payload: Mapping[str, Any], ids: list[str]) -> list[dict[str, Any]]:
    vectors = payload.get("vectors")
    if not isinstance(vectors, Mapping):
        raise ImportParseError("pinecone fetch response is missing a vectors object")
    out: list[dict[str, Any]] = []
    for vid in ids:
        entry = vectors.get(vid)
        if not isinstance(entry, Mapping):
            raise ImportParseError(f"pinecone fetch did not return listed id {vid!r}")
        metadata = entry.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ImportParseError(f"pinecone record {vid!r} has non-object metadata")
        out.append({"id": vid, "metadata": dict(metadata)})
    return out


def read_pinecone(
    endpoint: str, namespace: str, *, api_key_env: str | None = None, bounds: Bounds | None = None
) -> tuple[dict[str, Any], ...]:
    """Read every record of one namespace as ``{"id", "metadata"}`` dicts, within *bounds*.

    *endpoint* is the index host (``https://<index-host>``); *namespace* is
    the namespace to read (``__default__`` for the default namespace). The
    request bound counts list and fetch requests together.
    """
    if not isinstance(namespace, str) or not namespace.strip():
        raise ImportParseError("pinecone imports require a namespace (--collection); use __default__ for the default one")
    bounds = bounds or Bounds("pinecone")
    headers = {"X-Pinecone-Api-Version": API_VERSION}
    key = api_key_from_env(api_key_env, "pinecone")
    if key is not None:
        headers["Api-Key"] = key
    reader = EndpointReader(endpoint, bounds, headers)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_tokens: set[str] = set()
    token: str | None = None
    while True:
        query = [("namespace", namespace), ("limit", str(bounds.page_size))]
        if token is not None:
            query.append(("paginationToken", token))
        page = reader.get("/vectors/list", query)
        ids = _page_ids(page, reader.requests, seen_ids)
        if len(records) + len(ids) > bounds.max_records:
            raise ImportParseError(f"pinecone result exceeds {bounds.max_records} records")
        if ids:
            records.extend(_fetched(reader.get("/vectors/fetch", [("namespace", namespace)] + [("ids", i) for i in ids]), ids))
        pagination = page.get("pagination")
        following = pagination.get("next") if isinstance(pagination, Mapping) else None
        if following is None or following == "":
            return tuple(records)
        if not isinstance(following, str) or following in seen_tokens:
            raise ImportParseError("pinecone pagination token is invalid or repeated; refusing a non-progressing export")
        seen_tokens.add(following)
        token = following


def parse_pinecone(records: Any, *, text_field: str = "text", namespace: str = "") -> tuple[ImportRecord, ...]:
    """Map Pinecone records to import records using a declared metadata text field."""
    if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > MAX_METADATA_VALUE_LEN:
        raise ImportParseError("pinecone text field must be a non-empty bounded string")
    if not isinstance(records, (list, tuple)):
        raise ImportParseError("pinecone payload must be a list of records")
    out: list[ImportRecord] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        vid = record.get("id") if isinstance(record, Mapping) else None
        if not isinstance(vid, str) or not vid.strip() or vid in seen:
            raise ImportParseError(f"pinecone record #{index} has a missing or repeated id")
        seen.add(vid)
        metadata = record.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ImportParseError(f"pinecone record #{index} is missing object metadata")
        text = clean_text(metadata.get(text_field))
        if not text:
            raise ImportParseError(f"pinecone record #{index} metadata field {text_field!r} is not non-empty text")
        flattened = flatten_metadata(metadata)
        if namespace:
            flattened = {**flattened, "pinecone_namespace": namespace}
        out.append(ImportRecord(system="pinecone", external_id=vid, text=text, metadata=dict(sorted(flattened.items()))))
    return tuple(out)

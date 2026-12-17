# Copyright 2026 STARGA, Inc.
"""Dispatch an explicit endpoint-mode import to its bounded, read-only reader.

Qdrant, Pinecone and Weaviate are endpoint-backed: their data is read from a
live service, never from a local file. Each is reachable only when the caller
names an endpoint and a collection (a Qdrant collection, a Pinecone
namespace, a Weaviate collection), so a plain file import can never open a
network connection.
"""

from __future__ import annotations

from ._endpoint_http import Bounds
from .records import ImportParseError, ImportRecord

__all__ = ["read_endpoint"]


def read_endpoint(
    system: str,
    path: str,
    *,
    endpoint: str | None,
    collection: str | None,
    api_key_env: str | None,
    text_field: str,
    page_size: int,
    max_pages: int,
    max_records: int,
    max_response_bytes: int,
    max_total_response_bytes: int,
    timeout: float,
) -> tuple[tuple[ImportRecord, ...], str]:
    """Read the records of an endpoint-backed *system*; returns (records, source label)."""
    if isinstance(path, str) and path.strip():
        raise ImportParseError(f"{system} endpoint imports do not accept a local path")
    if not endpoint or not collection:
        raise ImportParseError(f"{system} imports require --endpoint and --collection")
    if system == "qdrant":
        from .parsers import parse_qdrant
        from .qdrant_source import scroll_qdrant

        points = scroll_qdrant(
            endpoint,
            collection,
            api_key_env=api_key_env,
            page_size=page_size,
            max_pages=max_pages,
            max_records=max_records,
            max_response_bytes=max_response_bytes,
            max_total_response_bytes=max_total_response_bytes,
            timeout=timeout,
        )
        return parse_qdrant(list(points), text_field=text_field, collection=collection), endpoint
    bounds = Bounds(system, page_size, max_pages, max_records, max_response_bytes, max_total_response_bytes, timeout)
    if system == "pinecone":
        from .pinecone_source import parse_pinecone, read_pinecone

        vectors = read_pinecone(endpoint, collection, api_key_env=api_key_env, bounds=bounds)
        return parse_pinecone(list(vectors), text_field=text_field, namespace=collection), endpoint
    if system == "weaviate":
        from .weaviate_source import parse_weaviate, read_weaviate

        objects = read_weaviate(endpoint, collection, api_key_env=api_key_env, bounds=bounds)
        return parse_weaviate(list(objects), text_field=text_field, collection=collection), endpoint
    raise ImportParseError(f"{system!r} has no endpoint reader")

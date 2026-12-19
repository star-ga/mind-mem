# Endpoint migration imports (Qdrant, Pinecone, Weaviate)

Three endpoint-backed migration paths are implemented. Each is explicitly
invoked with an endpoint and a collection; the endpoint must be `http` or
`https`, a redirect is refused, and an API key is read only from the named
environment variable. Records are read with bounded, read-only requests, the
declared text field is mapped to quarantined `IMP-` blocks, and the normal
release approval remains required:

```bash
mm import --from qdrant --endpoint https://qdrant.example \
  --collection agent_memory --api-key-env QDRANT_API_KEY
mm import --from pinecone --endpoint https://agent-memory.index-host.example \
  --collection __default__ --api-key-env PINECONE_API_KEY
mm import --from weaviate --endpoint http://localhost:8080 \
  --collection AgentMemory --api-key-env WEAVIATE_API_KEY
```

- Qdrant reads `points/scroll` pages of the collection without vectors.
- Pinecone walks `GET /vectors/list` for one namespace (`--collection`;
  `__default__` is the default namespace) and reads each page with
  `GET /vectors/fetch`, pinned to API version `2025-04`. Listing is offered
  for serverless indexes. Vector values are dropped on read.
- Weaviate walks `GET /v1/objects?class=<collection>` with the `after`
  cursor; a short page ends the walk. Vectors are not requested, and
  `creationTimeUnix` becomes the block date.

Use `--text-field` when the store keeps text under a different payload,
metadata or property key. `--page-size`, `--max-pages` (a request bound),
`--max-records`, `--max-response-bytes`, and `--max-total-response-bytes`
bound the export; `--timeout` bounds each HTTP request. The Pinecone and
Weaviate adapters are tested offline against responses shaped from their
public API documentation; a run against a live service is still open.

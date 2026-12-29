[Back to the configuration reference](../configuration.md)

## Auth Settings (v3.2.0)

Environment variables control how the REST API authenticates requests. No
section of `mind-mem.json` does.

### Auth Mode

Each way is on when its variables are set, and more than one can be on:

| Way | Turned on by |
| --- | --- |
| Bearer token | `MIND_MEM_TOKEN` or `MIND_MEM_TOKENS` (user), `MIND_MEM_ADMIN_TOKEN` (admin) |
| API keys (`mmk_live_*`) | `MIND_MEM_API_KEY_DB` |
| OIDC (JWT SSO) | `OIDC_ISSUER` and `OIDC_AUDIENCE` together |

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `api.auth.mode` | string | not set | Nothing reads it: the variables above decide. |

### MCP Static-token Namespace Identity

The MCP HTTP server's built-in static verifier assigns the user and admin
credentials the verified principals `mind-mem-user` and `mind-mem-admin`; REST
and the stdlib HTTP transport give the same credentials the same principals.
An ACL entry named `user` or `admin` (the older REST names) applies to the
static token when the file has no entry for its canonical principal.
Their `client_id` values identify rate-limit buckets; `client_id` alone is
never a namespace identity. A custom token verifier must provide a verified
`sub` (or `agent_id`) claim for a namespaced call. A present token without a
verified principal is refused rather than treated as an unbound operator.

Namespace visibility remains an explicit workspace policy. For example, a
deployment that gives the static user shared read access and the static admin
shared plus agent read/write access can use:

```json
{
  "default_policy": "read",
  "agents": {
    "mind-mem-user": {
      "namespaces": ["shared"],
      "read": ["shared"],
      "write": []
    },
    "mind-mem-admin": {
      "namespaces": ["shared", "agents/*"],
      "read": ["shared", "agents/*"],
      "write": ["shared", "agents/*"]
    }
  }
}
```

When migrating from a verifier that used an arbitrary `client_id` as an
agent name, add the verified subject and an explicit matching entry to
`mind-mem-acl.json`; do not rely on the client id fallback. Existing root-level
corpus paths also need explicit read coverage if the deployment intends the
static principals to see them. Calls with no token and no pre-bound transport
identity remain the legacy unbound stdio/operator path. Each observed tool
call captures its authentication metadata once, so nested calls cannot switch
principal partway through a request.

`default_policy: "deny"` gives an unmatched principal no namespace access.
The `"read"` default permits shared reads. Exact, pattern, and `"*"` entries
take precedence over that fallback; explicit empty `read` grants deny reads.
Authenticated consolidation previews, staleness expansion, and project profiles
use the same admitted namespace corpus as recall, including live source status.
Consolidation suggestions and profile text are rebuilt from canonical source
blocks rather than cached index content.

### OIDC Configuration

OIDC is on when `OIDC_ISSUER` and `OIDC_AUDIENCE` are both set. Its **environment variables**:

| Variable | Description |
| --- | --- |
| `OIDC_ISSUER` | Issuer URL, e.g. `https://dev-123.okta.com/oauth2/default` |
| `OIDC_CLIENT_ID` | Application client ID from your identity provider |
| `OIDC_CLIENT_SECRET` | Application client secret (server-side only) |
| `OIDC_AUDIENCE` | Expected `aud` claim, e.g. `api://mind-mem` |
| `MIND_MEM_OIDC_ADMIN_SCOPES` (v3.2.1) | Space/comma-separated list of JWT scope names that grant admin access. Default: `"mind-mem.admin admin"`. Override when your IdP uses a different scope convention — e.g. set to `"roles:platform-admin"` for an Okta custom scope, or `"prod:mindmem:admin"` for an Auth0 namespaced permission. |

When OIDC is configured (both `OIDC_ISSUER` and `OIDC_AUDIENCE` are
set), every bearer token is first probed as a JWT:

- Valid JWT → agent authenticates; scopes drive the admin gate.
- JWT that fails signature / audience / expiry validation → 401.
- Non-JWT token → falls through to the `MIND_MEM_TOKEN` /
  `MIND_MEM_ADMIN_TOKEN` static-token path.

JWT `iat` handling follows PyJWT's issuance-time validation. When `iat` is
present it is converted to an integer timestamp and checked against the current time;
future timestamps are rejected with zero configured clock leeway. A missing
`iat` remains accepted for compatibility. Malformed `iat` values are rejected
as invalid tokens.

Supported providers via preset factories in `OIDCProvider`:

| Provider | Factory method |
| --- | --- |
| Okta | `OIDCProvider.for_okta(domain, client_id, client_secret, audience)` |
| Auth0 | `OIDCProvider.for_auth0(domain, client_id, client_secret, audience)` |
| Google Workspace | `OIDCProvider.for_google_workspace(client_id, client_secret, audience)` |
| Azure AD / Entra ID | `OIDCProvider.for_azure_ad(tenant_id, client_id, client_secret, audience)` |

### Per-Agent API Keys

| Variable | Description |
| --- | --- |
| `MIND_MEM_API_KEY_DB` | Filesystem path for the SQLite key store. Required to enable mmk_* keys. |
| `MIND_MEM_ENV` | `"production"` (default) issues `mmk_live_*` keys; any other value issues `mmk_test_*` keys. |

Keys are created via the admin REST endpoints:

```
POST   /v1/admin/api_keys               → create (returns raw key once)
GET    /v1/admin/api_keys               → list (key_hash never exposed)
DELETE /v1/admin/api_keys/{key_id}      → revoke
POST   /v1/admin/api_keys/{key_id}/rotate → rotate (revoke old, issue new)
```

All admin endpoints require an admin credential. A revoked key cannot be
rotated (`409`). The names `mind-mem-admin`, `mind-mem-user`, `admin`, `user`,
`anonymous` and `oidc-user` are reserved and get no key.

A key created or rotated over REST belongs to the party of the caller that asked
for it, and that party does not approve its own proposals
([Separation of duties](../governance.md#separation-of-duties)). To give a person or
an agent a key that approves for others, issue it from a shell:

```bash
MIND_MEM_API_KEY_DB=/path/to/keys.db python3 -m mind_mem.api.issue_key --agent-id alice --scope admin
```

### Audit Attribution

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `observability.audit_agent_attribution` | bool | not set | Accepted, but nothing reads it: every governance audit record carries the authenticated `agent_id` in its metadata and `actor` field, whatever its value. The identity is set via the `current_agent_id` contextvar in `mind_mem.audit_context` (re-exported from `mind_mem.api.rest`, which sets it but no longer owns it). Any transport can bind the same identity with `audit_context.bind_current_agent()` at its entry point. |

---

## Block Store Settings (v3.2.0)

The `block_store` section selects the storage backend for block persistence.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `backend` | string | `"markdown"` | Storage backend. Valid values: `"markdown"`, `"encrypted"`, `"postgres"`. |
| `dsn` | string | `""` | PostgreSQL connection string. Required when `backend = "postgres"`. |

### Postgres Backend

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://user:password@localhost:5432/mind_mem"
  }
}
```

Install the optional dependency before enabling the Postgres backend:

```bash
pip install "mind-mem[postgres]"
```

See `docs/storage-backends.md` for a full setup guide including Docker Compose and schema details.

---

# MIND-Mem Go SDK

Go client for the [MIND-Mem](https://github.com/star-ga/mind-mem) REST API.
Stdlib-only — no external dependencies.

## Install

```sh
go get github.com/star-ga/mind-mem/sdk/go/v5@latest
```

```go
import mindmem "github.com/star-ga/mind-mem/sdk/go/v5"
```

The `/v5` suffix is required by Go, not decoration: this is a subdirectory
module in a repository whose releases are v5.x. Version 5.0.7 of the module
requires the tag `sdk/go/v5.0.7`. Until that tag is published, `@latest` may resolve to a source pseudo-version. Go rejects a
v2-or-higher version for a module path with no matching major-version suffix.
The suffix is derived from the package version by `sdk/release/version.py`, so it cannot be left behind at the next
major.

## Quick start

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    mindmem "github.com/star-ga/mind-mem/sdk/go/v5"
)

func main() {
    client := mindmem.NewClient(
        "http://localhost:8080",
        mindmem.WithToken(os.Getenv("MIND_MEM_TOKEN")),
    )

    result, err := client.Recall(context.Background(), "what did we decide?",
        mindmem.RecallOptions{Limit: 5},
    )
    if err != nil {
        log.Fatal(err)
    }
    for _, item := range result.Results {
        fmt.Printf("[%.2f] %s\n", item.Score, item.Excerpt)
    }
}
```

## API

### Construction

```go
// Defaults: 30 s timeout, no auth token.
client := mindmem.NewClient("http://localhost:8080")

// With options:
client := mindmem.NewClient("http://localhost:8080",
    mindmem.WithToken("secret"),
    mindmem.WithTimeout(10 * time.Second),
    mindmem.WithHTTPClient(myHTTPClient),
)
```

### Methods

| Method | Endpoint |
|---|---|
| `Recall(ctx, query, RecallOptions)` | `POST /v1/recall` |
| `GetBlock(ctx, blockID)` | `GET /v1/block/{block_id}` |
| `ListContradictions(ctx)` | `GET /v1/contradictions` |
| `Health(ctx)` | `GET /v1/health` |
| `Scan(ctx)` | `GET /v1/scan` |

### Error handling

A time limit is the same error before the response and while its body is read: `errors.Is(err, context.DeadlineExceeded)`
holds, and the text starts with `mind-mem: request failed`. All API errors are returned as `*APIError`. Use the provided sentinels with
`errors.Is`:

```go
result, err := client.Recall(ctx, "query", mindmem.RecallOptions{})
if err != nil {
    switch {
    case errors.Is(err, mindmem.ErrUnauthorized):
        // token missing or invalid
    case errors.Is(err, mindmem.ErrRateLimit):
        var apiErr *mindmem.APIError
        errors.As(err, &apiErr)
        time.Sleep(time.Duration(apiErr.RetryAfter) * time.Second)
    case errors.Is(err, mindmem.ErrServer):
        // transient server error
    }
    if mindmem.IsRetryable(err) {
        // safe to retry after back-off
    }
}
```

## Requirements

- Go 1.21+

## Route table

The endpoint each method calls is declared in `routes.go` and checked against
`sdk/spec/openapi.json` by `tests/test_sdk_route_conformance.py`, so a client
that calls something the server does not serve fails in CI rather than at a
user's first request.

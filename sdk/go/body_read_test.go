package mindmem_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"syscall"
	"testing"
	"time"

	mindmem "github.com/star-ga/mind-mem/sdk/go/v5"
)

// stallingServer answers with status and part (none for status 0), and then sends nothing more.
func stallingServer(t *testing.T, status int, part string) *httptest.Server {
	t.Helper()
	blocked := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if status != 0 {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(part))
			w.(http.Flusher).Flush()
		}
		<-blocked
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(blocked) })
	return srv
}

func TestTimeLimitInTheBodyIsTheErrorOfTheRequest(t *testing.T) {
	for name, tc := range map[string]struct {
		status int
		part   string
	}{
		"before the response":  {0, ""},
		"in the body":          {200, `{"status": `},
		"in an error response": {401, `{"error": `},
	} {
		t.Run(name, func(t *testing.T) {
			srv := stallingServer(t, tc.status, tc.part)
			limited := mindmem.NewClient(srv.URL, mindmem.WithTimeout(100*time.Millisecond))
			_, byClient := limited.Health(context.Background())

			ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
			defer cancel()
			_, byContext := mindmem.NewClient(srv.URL).Health(ctx)

			for limit, err := range map[string]error{"client": byClient, "context": byContext} {
				if err == nil || !strings.HasPrefix(err.Error(), "mind-mem: request failed: ") {
					t.Errorf("%s limit: got %v, want a failed request", limit, err)
				}
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Errorf("%s limit: %v is no context.DeadlineExceeded", limit, err)
				}
				if mindmem.IsRetryable(err) {
					t.Errorf("%s limit: %v is retryable, before the response it is not", limit, err)
				}
			}
		})
	}
}

func TestStatusNamesTheErrorWhenItsBodyIsCut(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error": `))
	}))
	defer srv.Close()
	_, err := mindmem.NewClient(srv.URL).Health(context.Background())
	if !errors.Is(err, mindmem.ErrUnauthorized) {
		t.Fatalf("got %v, want ErrUnauthorized", err)
	}
}

type failing struct{ err error }

func (f failing) RoundTrip(*http.Request) (*http.Response, error) { return nil, f.err }

func TestConnectionThatTheSystemGaveUpIsRetryable(t *testing.T) {
	c := mindmem.NewClient("http://127.0.0.1:1", mindmem.WithHTTPClient(&http.Client{Transport: failing{syscall.ETIMEDOUT}}))
	_, err := c.Health(context.Background())
	if !errors.Is(err, syscall.ETIMEDOUT) || errors.Is(err, context.DeadlineExceeded) || !mindmem.IsRetryable(err) {
		t.Errorf("%v: want a network error that can be tried again", err)
	}
}

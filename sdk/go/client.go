package mindmem

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"syscall"
	"time"
)

const defaultTimeout = 30 * time.Second

// Option is a functional option for NewClient.
type Option func(*Client)

// WithToken sets the Bearer token sent on every request as both the
// Authorization and X-MindMem-Token headers.
func WithToken(t string) Option {
	return func(c *Client) {
		c.Token = t
	}
}

// WithHTTPClient replaces the default *http.Client used for requests.
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) {
		c.HTTPClient = hc
	}
}

// WithTimeout sets the per-request timeout. Defaults to 30 s.
func WithTimeout(d time.Duration) Option {
	return func(c *Client) {
		c.Timeout = d
		// Propagate to the embedded http.Client when using the default one.
		if c.HTTPClient != nil {
			c.HTTPClient.Timeout = d
		}
	}
}

// Client is an HTTP client for the mind-mem REST API.
//
//	client := mindmem.NewClient("http://localhost:8080",
//	    mindmem.WithToken(os.Getenv("MIND_MEM_TOKEN")),
//	)
type Client struct {
	// BaseURL is the scheme+host (and optional port) of the mind-mem server,
	// with no trailing slash.
	BaseURL string
	// HTTPClient is the underlying transport. Override with WithHTTPClient to
	// inject a custom transport (e.g. for testing).
	HTTPClient *http.Client
	// Token is the bearer token sent on every request. May be empty.
	Token string
	// Timeout is the per-request deadline.
	Timeout time.Duration
}

// NewClient constructs a Client pointed at baseURL.
// Trailing slashes on baseURL are stripped so path joining is consistent.
func NewClient(baseURL string, opts ...Option) *Client {
	c := &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		Timeout: defaultTimeout,
	}
	c.HTTPClient = &http.Client{Timeout: c.Timeout}

	for _, o := range opts {
		o(c)
	}
	return c
}

// buildURL joins the client's BaseURL with path and appends query pairs.
func (c *Client) buildURL(path string, params map[string]string) string {
	u := c.BaseURL + path
	if len(params) == 0 {
		return u
	}
	first := true
	for k, v := range params {
		if first {
			u += "?" + k + "=" + v
			first = false
		} else {
			u += "&" + k + "=" + v
		}
	}
	return u
}

// addHeaders sets the standard request headers including the auth token.
func (c *Client) addHeaders(req *http.Request) {
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
		req.Header.Set("X-MindMem-Token", c.Token)
	}
}

// get performs a GET request and decodes the JSON response into dst.
func (c *Client) get(ctx context.Context, path string, params map[string]string, dst interface{}) error {
	return c.do(ctx, http.MethodGet, path, params, nil, dst)
}

// post performs a POST request with a JSON body and decodes the JSON response
// into dst. A nil body sends no payload.
func (c *Client) post(ctx context.Context, path string, body interface{}, dst interface{}) error {
	return c.do(ctx, http.MethodPost, path, nil, body, dst)
}

// do issues one request and decodes the JSON response into dst.
func (c *Client) do(ctx context.Context, method, path string, params map[string]string, body interface{}, dst interface{}) error {
	var payload io.Reader
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("mind-mem: encode request body: %w", err)
		}
		payload = bytes.NewReader(encoded)
	}

	req, err := http.NewRequestWithContext(ctx, method, c.buildURL(path, params), payload)
	if err != nil {
		return fmt.Errorf("mind-mem: build request: %w", err)
	}
	c.addHeaders(req)

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return requestFailed(err)
	}
	defer resp.Body.Close()

	ok := resp.StatusCode >= 200 && resp.StatusCode < 300
	raw, err := io.ReadAll(resp.Body)
	// The body of an error status may be cut: the status still names the error. The time limit is an error of the request.
	if err != nil && (ok || isTimeLimit(err) || errors.Is(err, context.Canceled)) {
		return requestFailed(err)
	}

	if ok {
		raw = bytes.TrimSpace(raw)
		if err := json.Unmarshal(raw, dst); err != nil {
			return fmt.Errorf("mind-mem: decode response: %w", err)
		}
		if result, ok := dst.(interface{ captureJSON(json.RawMessage) }); ok {
			result.captureJSON(raw)
		}
		return nil
	}

	return errorFromResponse(resp, raw)
}

// isTimeLimit reports whether err comes from a time limit of the client or of its context. A connection that the
// system gave up (ETIMEDOUT) is a network error: trying again can help there.
func isTimeLimit(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var system syscall.Errno
	if errors.As(err, &system) {
		return false
	}
	var limit net.Error
	return errors.As(err, &limit) && limit.Timeout()
}

// requestFailed names an error of the exchange. Before Go 1.23 the limit of an http.Client does not match
// context.DeadlineExceeded by itself, so it is joined here.
func requestFailed(err error) error {
	if isTimeLimit(err) && !errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf("mind-mem: request failed: %w: %w", err, context.DeadlineExceeded)
	}
	return fmt.Errorf("mind-mem: request failed: %w", err)
}

// errorFromResponse converts a non-2xx response into a typed *APIError.
func errorFromResponse(resp *http.Response, body []byte) error {
	message := fmt.Sprintf("HTTP %d", resp.StatusCode)
	var envelope struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(body, &envelope) == nil && envelope.Error != "" {
		message = envelope.Error
	}

	apiErr := &APIError{
		StatusCode: resp.StatusCode,
		Message:    message,
		RequestID:  resp.Header.Get("X-Request-ID"),
	}

	if resp.StatusCode == 429 {
		if ra := resp.Header.Get("Retry-After"); ra != "" {
			var secs int
			if _, scanErr := fmt.Sscanf(ra, "%d", &secs); scanErr == nil {
				apiErr.RetryAfter = secs
			}
		}
	}

	return apiErr
}

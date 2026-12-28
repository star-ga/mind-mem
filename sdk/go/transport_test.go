package mindmem

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
)

func request(t *testing.T, address string) *http.Request {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, address, nil)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func TestALocalAddressIsAskedWithNoProxy(t *testing.T) {
	proxy, _ := url.Parse("http://127.0.0.1:9")
	rule := directToLocal(func(*http.Request) (*url.URL, error) { return proxy, nil })
	local := []string{"http://10.1.2.3:8080", "http://192.168.1.9", "http://172.20.0.4", "http://169.254.1.1", "http://100.64.3.2"}
	local = append(local, "http://[fd00::5]:80", "http://[fe80::1]", "http://[::ffff:10.0.0.1]", "http://127.0.0.1", "http://memory", "http://box.lan", "http://[fec0::1]", "http://[::10.0.0.1]")
	for _, address := range local {
		if got, err := rule(request(t, address)); got != nil || err != nil {
			t.Errorf("%s: asked over %v (%v)", address, got, err)
		}
	}
	for _, address := range []string{"http://93.184.216.34", "http://100.128.0.1", "http://[2606:4700::1111]", "http://[::93.184.216.34]"} {
		if got, _ := rule(request(t, address)); got != proxy {
			t.Errorf("%s: a public address keeps the proxy, got %v", address, got)
		}
	}
}

func TestALocalServerCannotSendTheRequestOn(t *testing.T) {
	reached := false
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { reached = true }))
	defer other.Close()
	first := httptest.NewServer(http.RedirectHandler(other.URL, http.StatusFound))
	defer first.Close()
	if answer, err := NewClient(first.URL).HTTPClient.Get(first.URL); err == nil {
		answer.Body.Close()
		t.Error("the redirect was followed")
	}
	if reached {
		t.Error("the other host got a request")
	}
}

func TestAGivenClientStaysAsItIs(t *testing.T) {
	given := &http.Client{}
	if c := NewClient("http://10.0.0.1", WithHTTPClient(given)); c.HTTPClient != given || given.Transport != nil || given.CheckRedirect != nil {
		t.Error("the client of the caller was changed")
	}
}

func TestTheDefaultClientHasTheRule(t *testing.T) {
	proxy, _ := url.Parse("http://127.0.0.1:9")
	before := http.DefaultTransport
	defer func() { http.DefaultTransport = before }()
	http.DefaultTransport = &http.Transport{Proxy: func(*http.Request) (*url.URL, error) { return proxy, nil }}
	rule := NewClient("http://10.1.2.3").HTTPClient.Transport.(*http.Transport).Proxy
	if got, _ := rule(request(t, "http://10.1.2.3")); got != nil {
		t.Errorf("a private address is asked over %v", got)
	}
	if got, _ := rule(request(t, "http://93.184.216.34")); got != proxy {
		t.Errorf("a public address keeps the proxy, got %v", got)
	}
}

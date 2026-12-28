package mindmem

import (
	"errors"
	"net"
	"net/http"
	"net/url"
	"strings"
)

// localEndings are name endings that are kept for one machine or one private network.
var localEndings = []string{".localhost", ".local", ".localdomain", ".lan", ".home", ".home.arpa", ".internal", ".intranet", ".corp", ".private"}

var _, sharedAddresses, _ = net.ParseCIDR("100.64.0.0/10")
var _, siteAddresses, _ = net.ParseCIDR("fec0::/10")
var _, oldIPv4Form, _ = net.ParseCIDR("::/96")

func isPrivate(ip net.IP) bool {
	if ip.To4() == nil && oldIPv4Form.Contains(ip) && !ip.IsLoopback() && !ip.IsUnspecified() {
		ip = net.IPv4(ip[12], ip[13], ip[14], ip[15]) // "::10.0.0.1"
	}
	if siteAddresses.Contains(ip) {
		return true
	}
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsUnspecified() || sharedAddresses.Contains(ip)
}

// isLocal reports whether host is this machine or is in a private network. An
// address is judged as it is. A name with no dot, or with an ending that is
// kept for private networks, is local. Any other name is local when it resolves
// to such an address.
func isLocal(host string) bool {
	host = strings.ToLower(strings.TrimRight(host, "."))
	if at := strings.IndexByte(host, '%'); at >= 0 {
		host = host[:at]
	}
	if host == "" {
		return false
	}
	if ip := net.ParseIP(host); ip != nil {
		return isPrivate(ip)
	}
	if !strings.Contains(host, ".") {
		return true
	}
	for _, ending := range localEndings {
		if strings.HasSuffix(host, ending) {
			return true
		}
	}
	addresses, err := net.LookupIP(host)
	if err != nil {
		return false
	}
	for _, ip := range addresses {
		if isPrivate(ip) {
			return true
		}
	}
	return false
}

// directToLocal wraps a proxy rule: a local address is asked with no proxy.
// Nothing is looked up when the rule names no proxy.
func directToLocal(rule func(*http.Request) (*url.URL, error)) func(*http.Request) (*url.URL, error) {
	return func(req *http.Request) (*url.URL, error) {
		proxy, err := rule(req)
		if proxy != nil && err == nil && isLocal(req.URL.Hostname()) {
			return nil, nil
		}
		return proxy, err
	}
}

var errLeavesLocal = errors.New("mindmem: a local server answered with a redirect to another host")

// keepLocal refuses a redirect from a local address to another host, and
// follows any other one as net/http does.
func keepLocal(req *http.Request, via []*http.Request) error {
	first := via[0].URL
	if req.URL.Host != first.Host && isLocal(first.Hostname()) {
		return errLeavesLocal
	}
	if len(via) >= 10 {
		return errors.New("mindmem: stopped after 10 redirects")
	}
	return nil
}

// defaultHTTPClient is the client of NewClient when the caller gives none.
func defaultHTTPClient() *http.Client {
	transport := http.DefaultTransport
	if base, ok := transport.(*http.Transport); ok {
		own := base.Clone()
		if own.Proxy != nil {
			own.Proxy = directToLocal(own.Proxy)
		}
		transport = own
	}
	return &http.Client{Timeout: defaultTimeout, Transport: transport, CheckRedirect: keepLocal}
}

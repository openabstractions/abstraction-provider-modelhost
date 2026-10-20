package main

import (
	"testing"

	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
)

// TestScratchMessageEndpointRefusesEveryInstalledName decides, on every
// system, the macOS case: each service name the installed runtime publishes
// is refused, and only its isolated namespace twin is a scratch runtime's.
func TestScratchMessageEndpointRefusesEveryInstalledName(t *testing.T) {
	for _, service := range []string{"runtime-v1", "logging-v1", "config-v1", "job-acceptance-v1", "router-v1",
		"model-v1", "storage-content-v1", "asks-application-v1", "rights-authorization-v1", "credentials-v1",
		"inference-v1", "inference-remote-v1", "registry-v1", "applications-v1", "resource-table-v1", "lend-v1"} {
		installed := "xpc:com.openabstractions." + service
		if scratchMessageEndpoint(installed, "darwin") {
			t.Errorf("%s taken as a scratch runtime's endpoint", installed)
		}
		isolated, err := bootstrap.IsolatedXPCEndpoint("engine-check", service)
		if err != nil {
			t.Fatal(err)
		}
		if !scratchMessageEndpoint(isolated, "darwin") {
			t.Errorf("%s refused on macOS", isolated)
		}
		for _, system := range []string{"windows", "linux"} {
			if scratchMessageEndpoint(isolated, system) {
				t.Errorf("%s taken on %s", isolated, system)
			}
		}
	}
	for _, other := range []string{isolatedXPCPrefix, "xpc-handoff:com.openabstractions.runtime-v1:1", "xpc:com.example.isolated.x.runtime-v1"} {
		if scratchMessageEndpoint(other, "darwin") {
			t.Errorf("%s taken as a scratch runtime's endpoint", other)
		}
	}
}

// TestIsolatedPrefixIsBootstrapsNamespace compares modelhostd's isolated
// namespace prefix with what bootstrap.IsolatedXPCEndpoint produces: the
// endpoint is the prefix, the isolated name and the service, nothing else.
func TestIsolatedPrefixIsBootstrapsNamespace(t *testing.T) {
	for _, name := range []string{"engine-check", "a", "oa-test-1"} {
		endpoint, err := bootstrap.IsolatedXPCEndpoint(name, "runtime-v1")
		if err != nil {
			t.Fatal(err)
		}
		if want := isolatedXPCPrefix + name + ".runtime-v1"; endpoint != want {
			t.Errorf("bootstrap names %q; modelhostd's prefix gives %q", endpoint, want)
		}
	}
}

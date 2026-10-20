package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
)

// check-share refuses incomplete arguments with usage status 2 and a
// runtime named without its process with status 2, before it installs
// anything, dials the runtime or writes a picture.
func TestCheckShareRefusesBeforeItInstalls(t *testing.T) {
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	picture := filepath.Join(dir, "picture.png")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	full := []string{"check-share", "--runtime", "fixture-runtime", "--runtime-program", self,
		"--package", filepath.Join(dir, "package"), "--state", state, "--resource", "card:0", "--amount", "1024", "--picture", picture}
	for _, tc := range []struct {
		name       string
		args       []string
		status     int
		diagnostic string
	}{
		{name: "no runtime", args: []string{"check-share", "--package", dir}, status: 2, diagnostic: "are required"},
		{name: "relative state", args: slicesWith(full, "--state", "relative"), status: 2, diagnostic: "absolute paths"},
		{name: "no amount", args: slicesWith(full, "--amount", "0"), status: 2, diagnostic: "positive number"},
		{name: "no runtime process", args: full, status: 2, diagnostic: "--runtime-pid"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, errs bytes.Buffer
			status := runCheckShare(context.Background(), tc.args[1:], strings.NewReader(""), &out, &errs)
			if status != tc.status || out.Len() != 0 || !strings.Contains(errs.String(), tc.diagnostic) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d, empty stdout and %q", status, out.String(), errs.String(), tc.status, tc.diagnostic)
			}
			for _, path := range []string{state, picture} {
				if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("%s: %v; want nothing written", path, err)
				}
			}
		})
	}
}

// slicesWith is args with flag's value replaced by value.
func slicesWith(args []string, flag, value string) []string {
	out := append([]string(nil), args...)
	for i := range out[:len(out)-1] {
		if out[i] == flag {
			out[i+1] = value
		}
	}
	return out
}

// standInRuntime serves an endpoint from this test process, which stands in
// for a runtime; it accepts and closes every connection.
func standInRuntime(t *testing.T, name string) string {
	t.Helper()
	address := explicitFixtureEndpoint(t, name)
	listener, err := listen.Listen(address)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			conn.Close()
		}
	}()
	return address
}

// check-share leases only from the runtime process its starter named, never
// from the account's installed runtime however its endpoint is written, and
// only a device resource.
// requirePeerBinding skips a test whose runtime must bind the connecting
// process when this machine has no primitive to bind one.
func requirePeerBinding(t *testing.T) {
	t.Helper()
	if limits := identity.Ceiling(); !limits.Bindable {
		t.Skip("not run: this machine binds no peer to a connection: " + limits.Binding)
	}
}

func TestCheckShareLeasesOnlyFromTheNamedScratchRuntime(t *testing.T) {
	requirePeerBinding(t)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	me, err := identity.SelfProcess()
	if err != nil {
		t.Fatal(err)
	}
	named := standInRuntime(t, "scratch")
	installed := standInRuntime(t, "installed")
	absent := explicitFixtureEndpoint(t, "absent")
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	args := func(resource string, process identity.Process) []string {
		a := []string{"--runtime", named, "--runtime-program", self, "--runtime-pid", strconv.Itoa(process.PID),
			"--package", filepath.Join(dir, "package"), "--state", state, "--resource", resource, "--amount", "1024",
			"--picture", filepath.Join(dir, "picture.png")}
		if process.Generation != 0 {
			return append(a, "--runtime-generation", strconv.FormatUint(uint64(process.Generation), 10))
		}
		return append(a, "--runtime-started", process.StartTime.Format(time.RFC3339Nano))
	}
	later := me
	later.StartTime, later.Generation = me.StartTime.Add(time.Second), me.Generation+1
	if me.Generation == 0 {
		later.Generation = 0
	}
	for _, tc := range []struct {
		name, named, installed, resource string
		process                          identity.Process
		status                           int
		diagnostic                       string
	}{
		{name: "installed runtime under another endpoint", installed: installed, resource: "card:0", process: me, status: checkShareIncomplete, diagnostic: errInstalledRuntime.Error()},
		{name: "another process instance", installed: absent, resource: "card:0", process: later, status: checkShareIncomplete, diagnostic: "not the process its starter named"},
		{name: "installed message endpoint", named: "xpc:com.openabstractions.runtime-v1", installed: absent, resource: "card:0", process: me, status: checkShareIncomplete, diagnostic: errInstalledRuntime.Error()},
		{name: "awake", installed: absent, resource: "awake", process: me, status: 2, diagnostic: "not a device resource"},
		{name: "the named scratch runtime", installed: absent, resource: "card:0", process: me, status: 1, diagnostic: "oa-engine.json"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			previous := installedLeaseEndpoint
			installedLeaseEndpoint = func() (string, error) { return tc.installed, nil }
			t.Cleanup(func() { installedLeaseEndpoint = previous })
			var out, errs bytes.Buffer
			a := args(tc.resource, tc.process)
			if tc.named != "" {
				a = slicesWith(a, "--runtime", tc.named)
			}
			status := runCheckShare(context.Background(), a, strings.NewReader(""), &out, &errs)
			if status != tc.status || out.Len() != 0 || !strings.Contains(errs.String(), tc.diagnostic) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d and %q", status, out.String(), errs.String(), tc.status, tc.diagnostic)
			}
			if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("state folder: %v; want nothing written", err)
			}
		})
	}
}

// serve-package leases from the runtime that started it when that runtime is
// the account's installed one: the installed runtime starts every package
// the engine installer declares. Its check passes and the package reaches
// its install.
func TestServePackageLeasesFromTheInstalledRuntimeThatStartedIt(t *testing.T) {
	requirePeerBinding(t)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	me, err := identity.SelfProcess()
	if err != nil {
		t.Fatal(err)
	}
	principal, err := identity.Self()
	if err != nil {
		t.Fatal(err)
	}
	starter := standInRuntime(t, "installed-starter")
	savedInstalled, savedStarting := installedLeaseEndpoint, startingRuntime
	installedLeaseEndpoint = func() (string, error) { return starter, nil }
	startingRuntime = func(func(string) string) *listen.ServerExpectation {
		return &listen.ServerExpectation{Principal: principal, Program: self, Process: &me}
	}
	t.Cleanup(func() { installedLeaseEndpoint, startingRuntime = savedInstalled, savedStarting })
	system, arch := runtime.GOOS, runtime.GOARCH
	if system == "darwin" {
		system = "macos"
	}
	if arch == "amd64" {
		arch = "x64"
	}
	const program = "inert fixture bytes"
	dir := t.TempDir()
	manifest := fmt.Sprintf(`{"name":"fixture","version":"1","publisher":"test","serves":["abstraction.inference/chat@3"],
		"binding":{"kind":"oa-ipc"},"builds":[{"os":%q,"arch":%q,"backend":"cpu","program":"inert.exe",
		"files":[{"path":"inert.exe","size":%d,"sha256":"%x"}]}],"parts":[],"resources":{"device":"cpu","base":8}}`,
		system, arch, len(program), sha256.Sum256([]byte(program)))
	if err := os.WriteFile(filepath.Join(dir, "oa-engine.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	args := []string{"serve-package", "--endpoint", filepath.Join(dir, "relay.sock"), "--package", dir,
		"--state", filepath.Join(dir, "state"), "--runtime-program", self, "--resource-endpoint", starter}
	var out, errs bytes.Buffer
	status := run(args, &out, &errs, func(key string) string {
		if key == "ABSTRACTION_CONTENT_ENDPOINT" {
			return filepath.Join(dir, "content.sock")
		}
		return ""
	})
	if strings.Contains(errs.String(), "resource endpoint") || !strings.Contains(errs.String(), "install:") {
		t.Fatalf("status %d, stderr %q; want the lease check passed and the install reached", status, errs.String())
	}
	if _, err := (leaseRuntime{endpoint: starter, program: self, process: me}).verify(true); !errors.Is(err, errInstalledRuntime) {
		t.Fatalf("check-share's check: %v; want %v", err, errInstalledRuntime)
	}
}

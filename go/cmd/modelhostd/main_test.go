package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	"github.com/openabstractions/abstraction-identity/listen"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/go/privatedir/privatetest"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
	resource "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

func TestServeStartupKeepsUnprovenMissingEngineVisible(t *testing.T) {
	for _, variant := range []string{"missing-record", "foreign-record"} {
		t.Run(variant, func(t *testing.T) {
			skipElevatedInstall(t)
			parent, state := t.TempDir(), t.TempDir()
			dir := filepath.Join(parent, "managed")
			pin := host.EnginePin{Release: "inert", Program: "llama-server.exe"}
			var recordBytes []byte
			record := host.EngineRecord(state, pin)
			if variant == "foreign-record" {
				recordBytes = []byte("root\t" + filepath.Join(t.TempDir(), "foreign") + "\n")
				if err := os.WriteFile(record, recordBytes, 0600); err != nil {
					t.Fatal(err)
				}
			}
			var diagnostics bytes.Buffer
			check, _, status := prepareServeStartup(t.Context(), pin, filepath.Join(dir, pin.Program), state, filepath.Join(t.TempDir(), "modelhostd.exe"), dir, programfiles.NewVerifier(programfiles.Options{}), &diagnostics, programfiles.RefuseElevated)
			if status != 0 || check.State != service.EngineUnverified || check.Reason != "engine:custom_path" || diagnostics.Len() != 0 {
				t.Fatalf("startup status %d, check %#v, diagnostics %q", status, check, diagnostics.String())
			}
			if _, err := os.Lstat(dir); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unproven missing target changed: %v", err)
			}
			got, err := os.ReadFile(record)
			if recordBytes == nil {
				if !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("missing record changed: %v", err)
				}
			} else if err != nil || !bytes.Equal(got, recordBytes) {
				t.Fatalf("foreign record changed: %v", err)
			}
		})
	}
}

type failedWriter struct{}

func (failedWriter) Write([]byte) (int, error) { return 0, errors.New("output unavailable") }

func TestHelpOutputFailureIsNotSuccess(t *testing.T) {
	if status := run([]string{"help"}, failedWriter{}, &bytes.Buffer{}, func(string) string { return "" }); status == 0 {
		t.Fatal("failed help output reported success")
	}
}

func TestServePackageRequiresResourceEndpoint(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	base := []string{"serve-package", "--endpoint", filepath.Join(dir, "relay.sock"),
		"--package", filepath.Join(dir, "package"), "--state", state, "--runtime-program", self}
	const resourceEndpoint = "ABSTRACTION_RESOURCE_ENDPOINT"
	for _, tc := range []struct {
		name, flag, env string
		status          int
		diagnostic      string
	}{
		{name: "missing", status: 1, diagnostic: "resource endpoint: " + bootstrap.ErrNoTrustedInstallation.Error()},
		{name: "flag", flag: "fixture-resource", status: 2, diagnostic: "oa-engine.json"},
		{name: "environment", env: "fixture-resource", status: 2, diagnostic: "oa-engine.json"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := base
			if tc.flag != "" {
				args = append(args, "--resource-endpoint", tc.flag)
			}
			var out, errs bytes.Buffer
			status := run(args, &out, &errs, func(key string) string {
				if key == resourceEndpoint {
					return tc.env
				}
				return ""
			})
			if status != tc.status || out.Len() != 0 || !strings.Contains(errs.String(), tc.diagnostic) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d, empty stdout and %q", status, out.String(), errs.String(), tc.status, tc.diagnostic)
			}
			if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("state folder readback: %v; want no directory", err)
			}
		})
	}
}

func TestServeRequiresResourceEndpointBeforeProviderState(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	base := []string{"serve", "--endpoint", filepath.Join(dir, "modelhost.sock"),
		"--model", "fixture=oa-test/object", "--home", dir, "--runtime-program", self}
	for _, kind := range []string{"missing", "flag", "environment"} {
		t.Run(kind, func(t *testing.T) {
			args := append(slices.Clone(base), "--state", state)
			wantStatus, wantText := 1, "resource endpoint: "+bootstrap.ErrNoTrustedInstallation.Error()
			if kind != "missing" {
				args[len(args)-1] = "relative"
				wantStatus, wantText = 2, "--state relative is not an absolute path"
			}
			if kind == "flag" {
				args = append(args, "--resource-endpoint", "fixture-resource")
			}
			var out, diagnostics bytes.Buffer
			status := run(args, &out, &diagnostics, func(key string) string {
				if kind == "environment" && key == "ABSTRACTION_RESOURCE_ENDPOINT" {
					return "fixture-resource"
				}
				return ""
			})
			if status != wantStatus || out.Len() != 0 || !strings.Contains(diagnostics.String(), wantText) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d and %q", status, out.String(), diagnostics.String(), wantStatus, wantText)
			}
			if _, err := os.Lstat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("provider state path changed: %v", err)
			}
		})
	}
}

func TestServeHostShutdownReportsConfirmation(t *testing.T) {
	t.Run("joined", func(t *testing.T) {
		runDone := make(chan struct{})
		stopped := false
		err := joinServeHost(t.Context(), func() { stopped = true }, runDone, func() error {
			close(runDone)
			return nil
		})
		if !stopped || err != nil {
			t.Fatalf("confirmed shutdown not joined: stopped=%t, err=%v", stopped, err)
		}
	})
	t.Run("retained", func(t *testing.T) {
		runDone := make(chan struct{})
		close(runDone)
		held := errors.New("lease remains held")
		err := joinServeHost(t.Context(), func() {}, runDone, func() error { return held })
		if !errors.Is(err, held) {
			t.Fatalf("retained lease diagnostic lost: %v", err)
		}
	})
	t.Run("run unconfirmed", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		runDone := make(chan struct{})
		closed := make(chan struct{})
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			close(closed)
			cancel()
			return nil
		})
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "host shutdown unconfirmed") {
			t.Fatalf("unconfirmed shutdown reported incorrectly: %v", err)
		}
		select {
		case <-closed:
		default:
			t.Fatal("host cleanup was deferred while Run was still held")
		}
		close(runDone)
	})
	t.Run("close unconfirmed", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		runDone, release, joined := make(chan struct{}), make(chan struct{}), make(chan struct{})
		close(runDone)
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			cancel()
			<-release
			close(joined)
			return nil
		})
		close(release)
		<-joined
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "host shutdown unconfirmed") {
			t.Fatalf("unfinished cleanup reported as joined: %v", err)
		}
	})
}

type unusedServeGrant struct {
	serveLeaseService
	releaseErr error
	applied    bool
	releases   int
}

func (*unusedServeGrant) Acquire(string, int64, time.Duration) (resource.AcquireResult, error) {
	return resource.AcquireResult{Outcome: resource.AcquireOutcomeAcquired, Lease: &resource.Lease{ID: "fixture-grant"}}, nil
}

func (s *unusedServeGrant) Release(id string) (resource.LeaseChange, error) {
	if id != "fixture-grant" {
		return resource.LeaseChange{}, fmt.Errorf("unexpected grant %q", id)
	}
	s.releases++
	if s.releaseErr == nil && s.applied {
		return resource.LeaseChange{Applied: true, Lease: &resource.Lease{ID: id}}, nil
	}
	return resource.LeaseChange{}, s.releaseErr
}

func TestServeHostShutdownTracksAnUnusedGrant(t *testing.T) {
	ctx := t.Context()
	releaseErr := errors.New("fixture release unavailable")
	service := &unusedServeGrant{releaseErr: releaseErr}
	leases := &serveLeases{serveLeaseService: service}
	h, err := holder.New(holder.Options{Leases: leases, Resource: "memory"})
	if err != nil {
		t.Fatal(err)
	}
	startErr := errors.New("fixture start refused before spawning")
	if err := h.Ensure(ctx, "fixture", func() (holder.Component, error) {
		return holder.Component{Amount: 1, Start: func(context.Context) (holder.Owned, error) { return nil, startErr }}, nil
	}); !errors.Is(err, startErr) {
		t.Fatalf("the acquired grant did not reach the unused path: %v", err)
	}
	if lease, _ := h.Snapshot("fixture"); lease != "" || service.releases != 1 {
		t.Fatalf("the fixture must leave no resident and one failed release: lease=%q releases=%d", lease, service.releases)
	}
	runDone := make(chan struct{})
	close(runDone)
	shutdown := func() error {
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			h.Close()
			return nil
		})
		return errors.Join(err, leases.unsettledReleases())
	}
	if err := shutdown(); !errors.Is(err, releaseErr) || service.releases != 2 {
		t.Fatalf("unused grant release was unconfirmed: err=%v releases=%d", err, service.releases)
	}
	service.releaseErr = nil
	if err := shutdown(); !errors.Is(err, errServeReleaseUnconfirmed) || service.releases != 3 {
		t.Fatalf("non-applied retry did not retain the pending release: err=%v releases=%d", err, service.releases)
	}
	if err := shutdown(); !errors.Is(err, errServeReleaseUnconfirmed) || service.releases != 3 {
		t.Fatalf("the holder's native non-applied result changed: err=%v releases=%d", err, service.releases)
	}
	service.applied = true
	change, err := leases.Release("fixture-grant")
	if err != nil || !change.Applied {
		t.Fatalf("the caller did not receive the applied reply: %+v, %v", change, err)
	}
	if err := shutdown(); err != nil || service.releases != 4 {
		t.Fatalf("confirmed retry did not settle the earlier failure: err=%v releases=%d", err, service.releases)
	}
}

func TestServePackageRequiresAPositiveAmount(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	system, arch := runtime.GOOS, runtime.GOARCH
	if system == "darwin" {
		system = "macos"
	}
	if arch == "amd64" {
		arch = "x64"
	}
	const program = "inert fixture bytes"
	const positiveAmount = "the engine package fixture states no positive amount to lease"
	for _, tc := range []struct {
		name, resources string
		status          int
		diagnostic      string
	}{
		{name: "missing resources", status: 2, diagnostic: positiveAmount},
		{name: "missing base", resources: `,"resources":{"device":"cpu"}`, status: 2, diagnostic: positiveAmount},
		{name: "zero", resources: `,"resources":{"device":"cpu","base":0}`, status: 2, diagnostic: positiveAmount},
		{name: "negative", resources: `,"resources":{"device":"cpu","base":-1}`, status: 2, diagnostic: "oa-engine.json: refused: bad_value"},
		{name: "invalid type", resources: `,"resources":{"device":"cpu","base":"eight"}`, status: 2, diagnostic: "oa-engine.json: refused:"},
		{name: "positive", resources: `,"resources":{"device":"cpu","base":8}`, status: 1, diagnostic: "state folder: --state relative is not an absolute path"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			manifest := fmt.Sprintf(`{
				"name":"fixture","version":"1","publisher":"test","serves":["abstraction.inference/chat@3"],
				"binding":{"kind":"oa-ipc"},
				"builds":[{"os":%q,"arch":%q,"backend":"cpu","program":"inert.exe",
					"files":[{"path":"inert.exe","size":%d,"sha256":"%x"}]}],
				"parts":[]%s
			}`, system, arch, len(program), sha256.Sum256([]byte(program)), tc.resources)
			if err := os.WriteFile(filepath.Join(dir, "oa-engine.json"), []byte(manifest), 0600); err != nil {
				t.Fatal(err)
			}
			state := filepath.Join(dir, "state")
			stateArg := state
			if tc.name == "positive" {
				// Prove admission reaches the next validation without installing a package.
				stateArg = "relative"
			}
			args := []string{"serve-package", "--endpoint", filepath.Join(dir, "relay.sock"),
				"--resource-endpoint", filepath.Join(dir, "resource.sock"), "--package", dir,
				"--state", stateArg, "--runtime-program", self}
			var out, errs bytes.Buffer
			status := run(args, &out, &errs, func(string) string { return "" })
			if status != tc.status || out.Len() != 0 || !strings.Contains(errs.String(), tc.diagnostic) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d, empty stdout and %q", status, out.String(), errs.String(), tc.status, tc.diagnostic)
			}
			if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("state folder readback: %v; want no directory", err)
			}
		})
	}
}

// engine install refuses an archive other than the pinned release and writes
// no engine folder for it.
func TestEngineInstallRefusesAnUnpinnedArchive(t *testing.T) {
	archive := filepath.Join(t.TempDir(), "llama-b10825-bin-win-vulkan-x64.zip")
	if err := os.WriteFile(archive, []byte("not the release"), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "engine")
	var out, errs bytes.Buffer
	status := runEngine([]string{"install", "--archive", archive, "--dir", dir, "--state", t.TempDir()},
		&out, &errs, programfiles.RefuseElevated)
	// The pin carries an app-local Visual C++ runtime the build
	// ZIP lacks, so the --archive route refuses before reading it.
	want := "no reviewed llama.cpp release is pinned"
	if pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH); ok {
		if runtime.GOOS == "windows" && runtime.GOARCH == "amd64" {
			want = "--archive cannot stage llama.cpp b13171-oa.3: the build ZIP lacks the Microsoft Visual C++"
		} else {
			want = "is not the pinned " + pin.Archive
		}
	}
	if status != 1 || !bytes.Contains(errs.Bytes(), []byte(want)) {
		t.Fatalf("status %d, stderr %q; wanted 1 and %q", status, errs.String(), want)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("a refused archive left %s: %v", dir, err)
	}
}

func TestEnginePinJSONNamesTheSameReviewedFilesAndBundle(t *testing.T) {
	var out, errs bytes.Buffer
	status := run([]string{"engine", "pin", "--json"}, &out, &errs, func(string) string { return "" })
	pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		if status != 1 || !bytes.Contains(errs.Bytes(), []byte("no reviewed llama.cpp release")) {
			t.Fatalf("unreviewed platform: status %d, stderr %q", status, errs.String())
		}
		return
	}
	if status != 0 {
		t.Fatalf("status %d, stderr %q", status, errs.String())
	}
	var got host.EnginePinInfo
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	want := pin.Info()
	if got.Schema != 1 || got.Release != want.Release || got.Program != want.Program ||
		got.Archive != want.Archive || got.Bundle != want.Bundle || len(got.Files) != len(want.Files) {
		t.Fatalf("unexpected pin JSON: %s", out.String())
	}
	for i := range got.Files {
		if got.Files[i] != want.Files[i] {
			t.Fatalf("file %d differs from compiled pin", i)
		}
	}
}

func TestEngineInstallSelectsOneArchiveSource(t *testing.T) {
	var out, errs bytes.Buffer
	status := run([]string{"engine", "install", "--archive", "original.zip", "--bundle", "reduced.zip"},
		&out, &errs, func(string) string { return "" })
	if runtime.GOOS == "windows" && runtime.GOARCH == "amd64" {
		if status != 2 || !bytes.Contains(errs.Bytes(), []byte("give one of --archive")) {
			t.Fatalf("status %d, stderr %q", status, errs.String())
		}
	}
}

func TestEngineInstallRefusesAnUnpinnedBundle(t *testing.T) {
	skipElevatedInstall(t)
	bundle := filepath.Join(t.TempDir(), "llama-b10825-oa-win-vulkan-x64.zip")
	if err := os.WriteFile(bundle, []byte("wrong bundle"), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "engine")
	var out, errs bytes.Buffer
	status := runEngine([]string{"install", "--bundle", bundle, "--dir", dir, "--state", t.TempDir()},
		&out, &errs, programfiles.RefuseElevated)
	want := "no reviewed llama.cpp release is pinned"
	if _, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH); ok {
		want = "reduced engine bundle"
	}
	if status != 1 || !bytes.Contains(errs.Bytes(), []byte(want)) {
		t.Fatalf("status %d, stderr %q; wanted 1 and %q", status, errs.String(), want)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("a refused bundle left %s: %v", dir, err)
	}
}

func TestDirectEngineInstallChecksCallerBeforeCreatingState(t *testing.T) {
	if runtime.GOOS != "windows" || runtime.GOARCH != "amd64" {
		t.Skip("the direct chat and video archive routes require their Windows x64 pins")
	}
	video, videoOK := host.PinnedVideoEngine(runtime.GOOS, runtime.GOARCH)
	oaVideo, oaVideoOK := host.PinnedOAVideoEngine(runtime.GOOS, runtime.GOARCH)
	if !videoOK || !oaVideoOK || video.Archive == oaVideo.Archive {
		t.Fatal("the two reviewed video archives must have different names")
	}
	for _, route := range []struct {
		name, kind, inputFlag, inputName string
	}{
		{"chat bundle", kindLlamaCpp, "--bundle", "missing.zip"},
		{"video publisher archive", kindSdCpp, "--archive", video.Archive},
		{"video OA archive", kindSdCpp, "--archive", oaVideo.Archive},
	} {
		t.Run(route.name, func(t *testing.T) {
			base := t.TempDir()
			var out, diagnostics bytes.Buffer
			calls := 0
			status := runEngine([]string{"install", "--kind", route.kind, route.inputFlag, filepath.Join(base, route.inputName),
				"--dir", filepath.Join(base, "engine"), "--state", filepath.Join(base, "state")}, &out, &diagnostics, func() error {
				calls++
				entries, err := os.ReadDir(base)
				if err != nil || len(entries) != 0 {
					t.Fatalf("install effects before caller check: %v, %v", entries, err)
				}
				return programfiles.ErrArchive
			})
			if calls != 1 || status != 1 || out.Len() != 0 || !strings.Contains(diagnostics.String(), programfiles.ErrArchive.Error()) {
				t.Fatalf("caller checks %d, status %d, stdout %q, stderr %q", calls, status, out.String(), diagnostics.String())
			}
			entries, err := os.ReadDir(base)
			if err != nil || len(entries) != 0 {
				t.Fatalf("the refused install changed the fixture folder: %v, %v", entries, err)
			}
		})
	}
}

// engine unlock gives back only a folder this provider recorded; any other
// folder's ACL is left alone.
func TestEngineUnlockRefusesAFolderWithNoRecord(t *testing.T) {
	var out, errs bytes.Buffer
	status := run([]string{"engine", "unlock", "--dir", t.TempDir(), "--state", t.TempDir()},
		&out, &errs, func(string) string { return "" })
	if status != 1 || !bytes.Contains(errs.Bytes(), []byte("no engine record")) {
		t.Fatalf("status %d, stderr %q; wanted 1 and no engine record", status, errs.String())
	}
}

// engine unlock without --dir gives back the folder the engine record names,
// so an uninstaller needs no path; with no record it has nothing to unlock
// and creates no state.
func TestEngineUnlockWithoutDirUnlocksTheRecordedFolder(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state")
	var out, errs bytes.Buffer
	if status := run([]string{"engine", "unlock", "--state", state}, &out, &errs, func(string) string { return "" }); status != 0 ||
		!bytes.Contains(out.Bytes(), []byte("nothing to unlock")) {
		t.Fatalf("status %d, stdout %q, stderr %q; wanted 0 and nothing to unlock", status, out.String(), errs.String())
	}
	if _, err := os.Stat(state); !os.IsNotExist(err) {
		t.Fatalf("engine unlock created state: %v", err)
	}
	//unchecked: a platform with no pin names the record by an empty release, which this test writes too
	pin, _ := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
	dir := filepath.Join(t.TempDir(), "engine")
	if err := os.MkdirAll(filepath.Join(dir, "lib"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "lib", "llama-server.exe"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(state, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(host.EngineRecord(state, pin), []byte("root\t"+dir+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "windows" {
		sid, err := programfiles.AccountSID()
		if err != nil {
			t.Fatal(err)
		}
		if err := programfiles.SetFolderACL(dir, sid, programfiles.ReadOnly); err != nil {
			t.Fatal(err)
		}
		//unchecked: cleanup of a folder the test may already have removed
		t.Cleanup(func() { _ = programfiles.UnlockWithin(dir) })
	}
	out.Reset()
	errs.Reset()
	if status := run([]string{"engine", "unlock", "--state", state}, &out, &errs, func(string) string { return "" }); status != 0 ||
		!bytes.Contains(out.Bytes(), []byte(dir)) {
		t.Fatalf("status %d, stdout %q, stderr %q; wanted 0 naming %s", status, out.String(), errs.String(), dir)
	}
	if err := os.RemoveAll(dir); err != nil {
		t.Fatalf("the recorded folder is not removable after engine unlock: %v", err)
	}
}

// engine check is the proof a call makes, at configure time.
func TestEngineCheckRefusesAnUnpinnedEngine(t *testing.T) {
	program := filepath.Join(t.TempDir(), "llama-server.exe")
	if err := os.WriteFile(program, []byte("not the release"), 0o700); err != nil {
		t.Fatal(err)
	}
	var out, errs bytes.Buffer
	status := run([]string{"engine", "check", "--engine", program, "--state", t.TempDir()},
		&out, &errs, func(string) string { return "" })
	if status != 1 || !bytes.Contains(errs.Bytes(), []byte("pinned")) {
		t.Fatalf("status %d, stderr %q; wanted 1 naming the pin", status, errs.String())
	}
}

var fixtureEndpointSequence atomic.Int64

func explicitFixtureEndpoint(t *testing.T, name string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		return fmt.Sprintf(`\\.\pipe\oa-test-%s-%d-%d`, name, os.Getpid(), fixtureEndpointSequence.Add(1))
	}
	return filepath.Join(privatetest.SocketDir(t), name+".sock")
}

// serve and engine check refuse an engine argument outside the reviewed list
// by name, before anything starts (MODELHOST-L5).
func TestEngineArgumentOutsideTheListIsRefusedByName(t *testing.T) {
	commands := map[string][]string{
		"serve": {"serve", "--endpoint", explicitFixtureEndpoint(t, "modelhost-arg-test"), "--model", "tiny=fake/tiny",
			"--engine-arg", "--rpc", "--engine-arg", "10.0.0.2:50052"},
		"engine check": {"engine", "check", "--engine", filepath.Join(t.TempDir(), "llama-server.exe"),
			"--state", t.TempDir(), "--engine-arg", "--rpc", "--engine-arg", "10.0.0.2:50052"},
	}
	for name, args := range commands {
		var out, errs bytes.Buffer
		status := run(args, &out, &errs, func(string) string { return "" })
		if status != 2 || !bytes.Contains(errs.Bytes(), []byte("--rpc is not on the reviewed llama-server list")) {
			t.Fatalf("%s: status %d, stderr %q; wanted 2 naming --rpc", name, status, errs.String())
		}
	}
}

func TestRuntimeDesignationComesFromProviderInstallation(t *testing.T) {
	dir := t.TempDir()
	runtimeName := "openabstractions"
	if runtime.GOOS == "windows" {
		runtimeName += ".exe"
	}
	installed := filepath.Join(dir, runtimeName)
	if err := os.WriteFile(installed, []byte("runtime"), 0o600); err != nil {
		t.Fatal(err)
	}
	programs, err := runtimeProgramsAt(filepath.Join(dir, "modelhostd"), nil)
	if err != nil || len(programs) != 1 || programs[0] != identity.CanonicalProgramPath(installed) {
		t.Fatalf("installed programs = %v, %v", programs, err)
	}
	if runtime.GOOS == "windows" {
		windowless := filepath.Join(dir, "openabstractionsw.exe")
		if err := os.WriteFile(windowless, []byte("runtime"), 0o600); err != nil {
			t.Fatal(err)
		}
		programs, err = runtimeProgramsAt(filepath.Join(dir, "modelhostd.exe"), nil)
		if err != nil || len(programs) != 1 || programs[0] != identity.CanonicalProgramPath(installed) {
			t.Fatalf("the windowless stub is no runtime program: %v, %v", programs, err)
		}
	}
	explicit := filepath.Join(t.TempDir(), "custom-runtime")
	if err := os.WriteFile(explicit, []byte("runtime"), 0o600); err != nil {
		t.Fatal(err)
	}
	programs, err = runtimeProgramsAt(filepath.Join(dir, "modelhostd"), []string{explicit})
	if err != nil || len(programs) != 1 || programs[0] != identity.CanonicalProgramPath(explicit) {
		t.Fatalf("explicit program = %v, %v", programs, err)
	}
}

// Naming is exercised through a real owned socket/pipe; no provider engine runs.
func TestLeafEndpointNamingAndReceiving(t *testing.T) {
	parent, err := os.MkdirTemp("", "st5-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(parent); err != nil {
			t.Error(err)
		}
	})
	if runtime.GOOS != "windows" {
		t.Setenv("TMPDIR", parent)
	}
	t.Setenv("XDG_RUNTIME_DIR", "")
	name := fmt.Sprintf("st5-leaf-%d", os.Getpid())
	if address, err := serveEndpoint(name); address != "" || !errors.Is(err, bootstrap.ErrNoTrustedInstallation) {
		t.Fatalf("default name escaped test refusal: %q %v", address, err)
	}
	address := filepath.Join(parent, name+".sock")
	if runtime.GOOS == "windows" {
		address = `\\.\pipe\oa-test-` + name
	}

	if actual, err := serveEndpoint(address); err != nil || actual != address {
		t.Fatalf("explicit address changed: %q %v", actual, err)
	}
	for _, explicit := range []string{`/owned/path with spaces/name.sock`, `C:\owned\path with spaces\name.sock`, `\\.\pipe\owned.Name_test`} {
		if actual, err := serveEndpoint(explicit); err != nil || actual != explicit {
			t.Fatalf("explicit %q changed to %q: %v", explicit, actual, err)
		}
	}
	listener, err := listen.Listen(address)
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stopListener := context.AfterFunc(ctx, func() { listener.Close() })
	defer stopListener()
	answered := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			answered <- err
			return
		}
		defer conn.Close()
		stop := context.AfterFunc(ctx, func() { conn.Close() })
		defer stop()
		var request [1]byte
		if _, err = io.ReadFull(conn, request[:]); err == nil {
			if request[0] != 'q' {
				err = fmt.Errorf("unexpected request %q", request[0])
			} else {
				_, err = conn.Write([]byte{'r'})
			}
		}
		answered <- err
	}()
	conn, err := listen.Dial(address)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	stopConn := context.AfterFunc(ctx, func() { conn.Close() })
	defer stopConn()
	if _, err = conn.Write([]byte{'q'}); err != nil {
		t.Fatal(err)
	}
	var reply [1]byte
	if _, err = io.ReadFull(conn, reply[:]); err != nil || reply[0] != 'r' {
		t.Fatalf("reply %q: %v", reply, err)
	}
	if err := <-answered; err != nil {
		t.Fatal(err)
	}
}
func TestLeafEndpointRefusesBeforeProviderWork(t *testing.T) {
	for _, name := range []string{"model.v1", "model_v1", "Model", "model name"} {
		var output, diagnostics bytes.Buffer
		code := run([]string{"serve", "--endpoint", name}, &output, &diagnostics, func(string) string { return "" })
		if code != 2 || !strings.Contains(diagnostics.String(), "[a-z0-9-]+") || !strings.Contains(diagnostics.String(), "explicit absolute endpoint path") || output.Len() != 0 {
			t.Fatalf("%q: code %d, output %q, diagnostics %q", name, code, output.String(), diagnostics.String())
		}
	}
	if runtime.GOOS != "windows" {
		// A short name resolves in the runtime directory below; test binaries
		// need the opt-in to resolve installed endpoints at all.
		t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "1")
		dir := t.TempDir()
		if err := os.Chmod(dir, 0755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("XDG_RUNTIME_DIR", dir)
		var output, diagnostics bytes.Buffer
		code := run([]string{"serve", "--endpoint", "leaf-v1"}, &output, &diagnostics, func(string) string { return "" })
		if code != 2 || !strings.Contains(diagnostics.String(), "private") || output.Len() != 0 {
			t.Fatalf("namespace: code %d, output %q, diagnostics %q", code, output.String(), diagnostics.String())
		}
	}
}

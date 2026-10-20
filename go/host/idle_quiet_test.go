package host

import (
	"context"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// idleRenew is the host's Renew in the idle test, short so a pass on the
// clock would show many times. The load's own passes end within
// settlePasses of it (two measured, five for margin); idlePasses is the
// window in which nothing may happen.
const (
	idleRenew    = 20 * time.Millisecond
	settlePasses = 10
	idlePasses   = 50
	exitPoll     = 5 * time.Millisecond
)

// A loaded chat engine with no requests leaves the host idle: through the
// host's own Ensure and Run, as modelhostd serve runs them, a resident
// whose lease lives with its bound process is neither renewed nor swept,
// the engine receives no request, and the host reads no clock, for 50 renew
// intervals. Its exit alone then gives the lease back, with nothing ticking.
func TestLoadedEngineIdlesWithoutPollingAndReleasesOnExit(t *testing.T) {
	requireEnginePeer(t)
	leases := newFakeLeases()
	leases.lasting = true
	requests := filepath.Join(t.TempDir(), "requests")
	var clock atomic.Int64
	h := composed(t, leases, func(o *Options) {
		o.Renew = idleRenew
		o.Now = func() time.Time { clock.Add(1); return time.Now() }
		o.Engine.fixture = []string{"--fake-request-file", requests}
	})
	ctx, cancel := context.WithCancel(context.Background())
	ran := make(chan struct{})
	go func() { defer close(ran); h.Run(ctx) }()
	defer func() { cancel(); <-ran }()
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	lease, loaded := h.resources.Snapshot("tiny:1b")
	pid := h.resources.PID("tiny:1b")
	if !loaded || pid <= 0 {
		t.Fatalf("loaded %v pid %d", loaded, pid)
	}
	// The load's own passes settle within a few intervals.
	time.Sleep(settlePasses * idleRenew)
	leases.mu.Lock()
	renews := leases.renews
	leases.mu.Unlock()
	served := readRequests(t, requests)
	reads := clock.Load()
	time.Sleep(idlePasses * idleRenew)
	leases.mu.Lock()
	idleRenews := leases.renews - renews
	leases.mu.Unlock()
	if idleRenews != 0 {
		t.Errorf("%d lease renewals while idle", idleRenews)
	}
	if now := readRequests(t, requests); now != served {
		t.Errorf("the engine was asked while idle: %q after %q", now[len(served):], served)
	}
	if n := clock.Load() - reads; n != 0 {
		t.Errorf("the host read its clock %d times while idle", n)
	}
	engine, err := os.FindProcess(pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := engine.Kill(); err != nil {
		t.Fatal(err)
	}
	for deadline := testWaitEnd(t); ; time.Sleep(exitPoll) {
		_, released, _ := leases.counts()
		if len(released) == 1 && released[0] == lease && !h.Loaded("tiny:1b") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the engine's exit did not give its lease back: released %v, loaded %v", released, h.Loaded("tiny:1b"))
		}
	}
}

func readRequests(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	return string(data)
}

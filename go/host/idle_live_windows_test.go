//go:build windows

package host

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
	"time"
	"unsafe"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/go/privatedir"
	"golang.org/x/sys/windows"
)

// activity is one process's cumulative CPU time, I/O operation counts and
// thread context switches, read from the kernel's process table.
type activity struct {
	CPU                  time.Duration
	Reads, Writes, Other int64
	Switches             uint64
}

func (a activity) minus(b activity) activity {
	return activity{CPU: a.CPU - b.CPU, Reads: a.Reads - b.Reads, Writes: a.Writes - b.Writes,
		Other: a.Other - b.Other, Switches: a.Switches - b.Switches}
}

func (a activity) String() string {
	return fmt.Sprintf("cpu %v, reads %d, writes %d, other %d, context switches %d", a.CPU, a.Reads, a.Writes, a.Other, a.Switches)
}

// systemThreadInformation is SYSTEM_THREAD_INFORMATION on 64-bit Windows.
type systemThreadInformation struct {
	KernelTime, UserTime, CreateTime int64
	WaitTime                         uint32
	StartAddress                     uintptr
	ClientID                         [2]uintptr
	Priority, BasePriority           int32
	ContextSwitches                  uint32
	ThreadState, WaitReason          uint32
}

// processActivities reads every listed process's activity in one snapshot.
func processActivities(t *testing.T, pids ...int) map[int]activity {
	t.Helper()
	size := uint32(1 << 20)
	var buf []byte
	for {
		buf = make([]byte, size)
		var need uint32
		err := windows.NtQuerySystemInformation(windows.SystemProcessInformation, unsafe.Pointer(&buf[0]), size, &need)
		if err == nil {
			break
		}
		if err != windows.STATUS_INFO_LENGTH_MISMATCH {
			t.Fatalf("NtQuerySystemInformation: %v", err)
		}
		size = max(need, size) * 2
	}
	want := map[int]bool{}
	for _, pid := range pids {
		want[pid] = true
	}
	out := map[int]activity{}
	for off := 0; ; {
		p := (*windows.SYSTEM_PROCESS_INFORMATION)(unsafe.Pointer(&buf[off]))
		if pid := int(p.UniqueProcessID); want[pid] {
			a := activity{CPU: time.Duration(p.UserTime+p.KernelTime) * 100,
				Reads: p.ReadOperationCount, Writes: p.WriteOperationCount, Other: p.OtherOperationCount}
			threads := unsafe.Pointer(uintptr(unsafe.Pointer(p)) + unsafe.Sizeof(*p))
			for i := uint32(0); i < p.NumberOfThreads; i++ {
				th := (*systemThreadInformation)(unsafe.Add(threads, uintptr(i)*unsafe.Sizeof(systemThreadInformation{})))
				a.Switches += uint64(th.ContextSwitches)
			}
			out[pid] = a
		}
		if p.NextEntryOffset == 0 {
			break
		}
		off += int(p.NextEntryOffset)
	}
	return out
}

// liveSettle lets the engine's start and the load's own passes end before
// the idle window opens: the engine logs its last start line within a
// second of readiness on the owner's machine; five leaves the margin.
const liveSettle = 5 * time.Second

// TestLiveLoadedChatEngineIdlesQuietly loads a small chat model on the
// pinned engine through the host's own Ensure with Run going, as modelhostd
// serve does, with a lease service that answers as the resource service
// does for a bound lease, leaves it idle, and reads the host's and the
// engine's CPU, I/O and context switches over the idle window
// (OA_LIVE_IDLE_SECONDS, 60 by default). The host renews nothing and does
// no I/O in the window. The engine's own idle wakeups are llama-server's
// (its HTTP accept loop), reported and not judged. OA_LIVE_IDLE_OUT, when
// set, receives the numbers. The engine copy and the model are the test's
// own files (MODELHOST_LIVE_ENGINE, MODELHOST_LIVE_MODEL); one short
// CPU-only load.
func TestLiveLoadedChatEngineIdlesQuietly(t *testing.T) {
	if os.Getenv("OA_LIVE_IDLE") != "1" {
		t.Skip("set OA_LIVE_IDLE=1 with MODELHOST_LIVE_ENGINE and MODELHOST_LIVE_MODEL")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	program, model := need("MODELHOST_LIVE_ENGINE"), need("MODELHOST_LIVE_MODEL")
	state := testRecordState(t, t.TempDir())
	// An AF_UNIX address holds 107 bytes: the socket root is a short
	// private folder of its own.
	short, err := os.MkdirTemp("", "oai")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(short)
	sockets := filepath.Join(short, "s")
	if err := privatedir.Make(sockets); err != nil {
		t.Fatal(err)
	}
	window := 60 * time.Second
	if s := os.Getenv("OA_LIVE_IDLE_SECONDS"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil {
			t.Fatal(err)
		}
		window = time.Duration(n) * time.Second
	}
	info, err := os.Stat(model)
	if err != nil {
		t.Fatal(err)
	}
	pin, ok := PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		t.Fatal("no pinned engine for this platform")
	}
	if err := programfiles.NewVerifier(programfiles.Options{}).Install(context.Background(),
		Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin)}.tree()); err != nil {
		t.Fatalf("install the engine copy: %v", err)
	}
	output := &lockedBuffer{}
	leases := newFakeLeases()
	leases.lasting = true
	const name = "live:idle"
	h, err := newTestHost(Options{
		Models: []Model{{Name: name, Store: "live", Object: "small"}},
		Engine: Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin),
			Arguments: []string{"--ctx-size", "512", "--n-gpu-layers", "0", "--parallel", "1"},
			Sockets:   sockets, MemoryLimit: 8 << 30, Ready: 2 * time.Minute, tap: output},
		Source: fakeSource{objects: map[string]Object{"live/small": {Store: "live", ID: "small", Path: model,
			File: filepath.Base(model), Family: "smollm2", Size: info.Size()}}},
		Leases: leases, Idle: time.Hour,
		OnError: func(err error) { t.Logf("provider: %v", err) },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	ctx, cancel := context.WithCancel(context.Background())
	ran := make(chan struct{})
	go func() { defer close(ran); h.Run(ctx) }()
	defer func() { cancel(); <-ran }()
	loadCtx, endLoad := context.WithDeadline(ctx, testWaitEnd(t))
	defer endLoad()
	if _, err := h.Ensure(loadCtx, name); err != nil {
		t.Fatalf("load: %v\n%s", err, output.String())
	}
	engine := h.resources.PID(name)
	self := os.Getpid()
	// Let the load's own goroutines and the engine's start settle.
	time.Sleep(liveSettle)
	leases.mu.Lock()
	renews := leases.renews
	leases.mu.Unlock()
	before := processActivities(t, self, engine)
	time.Sleep(window)
	after := processActivities(t, self, engine)
	host, eng := after[self].minus(before[self]), after[engine].minus(before[engine])
	report := fmt.Sprintf("idle %v host (pid %d): %v\nidle %v engine (pid %d): %v\n", window, self, host, window, engine, eng)
	t.Log(report)
	if out := os.Getenv("OA_LIVE_IDLE_OUT"); out != "" {
		if err := os.WriteFile(out, []byte(report), 0o600); err != nil {
			t.Error(err)
		}
	}
	leases.mu.Lock()
	idleRenews := leases.renews - renews
	leases.mu.Unlock()
	if idleRenews != 0 {
		t.Errorf("%d lease renewals while idle", idleRenews)
	}
	if host.Reads != 0 || host.Writes != 0 {
		t.Errorf("the host did I/O while idle: %v", host)
	}
}

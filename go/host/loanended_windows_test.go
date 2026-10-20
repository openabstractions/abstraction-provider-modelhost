//go:build windows

package host

import (
	"strings"
	"sync/atomic"
	"testing"
	"time"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// The model host reads each loan's ended pipe on a
// waiting reader. A cause byte stops an engine in use at its next request,
// which reads unavailable with loan:ended, and stops an idle engine when it
// arrives. End of file alone leaves the engine serving, with one line.
func TestALoanItsLenderEndedStopsAtTheNextRequest(t *testing.T) {
	requireEnginePeer(t)
	const model = "tiny:1b"
	type rig struct {
		h      *Host
		writer windows.Handle
		lines  chan string
		busy   *atomic.Bool
	}
	start := func(t *testing.T) rig {
		t.Helper()
		section, lease, leaseReader := lentHandles(t)
		t.Cleanup(func() { windows.CloseHandle(leaseReader) })
		var reader, writer windows.Handle
		if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { windows.CloseHandle(writer) })
		backing := lend2.BackingSection
		ended := int64(reader)
		document := &lend2.Loan{ID: "ended-loan", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory,
			Proven: true, Lease: int64(lease), Parts: []lend2.Part{{Role: "weights", Digest: loanModel,
				Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(section)}}}
		borrowing := &fakeBorrowing{result: lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: document, Ended: &ended}}
		lines := make(chan string, 16)
		busy := &atomic.Bool{}
		h := composed(t, newFakeLeases(), func(options *Options) {
			options.Engine.Pin.Loans = true
			options.Engine.Borrowing = borrowing
			options.Engine.fixture = append(options.Engine.fixture, "--fake-loan-argument")
			options.Active = func(string) bool { return busy.Load() }
			options.OnError = func(err error) {
				if strings.Contains(err.Error(), "ended-loan") {
					lines <- err.Error()
				}
			}
		})
		// The holder's keep loop applies a stop kept until a call ends.
		go h.Run(t.Context())
		if _, err := h.Ensure(t.Context(), model); err != nil {
			t.Fatal(err)
		}
		// Later loads of the fixture lend no ended pipe of their own.
		borrowing.result.Ended = nil
		return rig{h: h, writer: writer, lines: lines, busy: busy}
	}
	end := func(t *testing.T, r rig, cause []byte) string {
		t.Helper()
		if len(cause) > 0 {
			var n uint32
			if err := windows.WriteFile(r.writer, cause, &n, nil); err != nil {
				t.Fatal(err)
			}
		}
		windows.CloseHandle(r.writer)
		return <-r.lines
	}
	t.Run("in use", func(t *testing.T) {
		r := start(t)
		r.busy.Store(true)
		pid := r.h.resources.PID(model)
		if line := end(t, r, []byte{'d'}); !strings.Contains(line, "stops at its next request") {
			t.Fatalf("the reader wrote %q", line)
		}
		if !r.h.Loaded(model) || r.h.resources.PID(model) != pid {
			t.Fatal("an engine in use stopped before its next request")
		}
		_, err := r.h.Ensure(t.Context(), model)
		if WordOf(err) != LoanEnded {
			t.Fatalf("the next request answered %v, want %s", err, LoanEnded)
		}
		if r.h.Loaded(model) {
			t.Fatal("the engine still runs after the request that found its loan ended")
		}
	})
	t.Run("in use until its call ends", func(t *testing.T) {
		r := start(t)
		r.busy.Store(true)
		end(t, r, []byte{'d'})
		if !r.h.Loaded(model) {
			t.Fatal("an engine in use stopped while its call ran")
		}
		r.busy.Store(false)
		ticker := time.NewTicker(time.Millisecond)
		defer ticker.Stop()
		for r.h.Loaded(model) {
			select {
			case <-ticker.C:
			case <-t.Context().Done():
				t.Fatal("an engine whose loan ended kept running after its call ended, with no further request")
			}
		}
	})
	t.Run("proven, then ended", func(t *testing.T) {
		// p says the loan's promise parts matched their digests and ends
		// nothing; the cause byte after it ends the loan.
		r := start(t)
		r.busy.Store(true)
		if line := end(t, r, []byte{'p', 'r'}); !strings.Contains(line, "cause 'r'") {
			t.Fatalf("the reader wrote %q", line)
		}
	})
	t.Run("idle", func(t *testing.T) {
		r := start(t)
		end(t, r, []byte{'d'})
		ticker := time.NewTicker(time.Millisecond)
		defer ticker.Stop()
		for r.h.Loaded(model) {
			select {
			case <-ticker.C:
			case <-t.Context().Done():
				t.Fatal("an idle engine kept running after its lender ended its loan")
			}
		}
	})
	t.Run("lender exited", func(t *testing.T) {
		r := start(t)
		pid := r.h.resources.PID(model)
		if line := end(t, r, nil); !strings.Contains(line, "keeps serving") {
			t.Fatalf("the reader wrote %q", line)
		}
		if _, err := r.h.Ensure(t.Context(), model); err != nil || r.h.resources.PID(model) != pid {
			t.Fatalf("after the lender exited the next request answered %v on engine %d, want engine %d serving", err, r.h.resources.PID(model), pid)
		}
	})
}

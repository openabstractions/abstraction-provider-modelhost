package host

import (
	"bytes"
	logwire "github.com/openabstractions/abstraction-logging/go/abstraction/logging"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"

	logging "github.com/openabstractions/abstraction-logging/go"
)

// Ordinary and live host fixtures own their diagnostics locally. Relocating
// per-user folders does not isolate the installed runtime's native endpoint.
func newTestHost(options Options) (*Host, error) {
	return newTestHostDiagnostics(options, io.Discard, nil)
}

func newTestHostDiagnostics(options Options, output io.Writer, resolved func(string)) (*Host, error) {
	return newHost(options, func(program string) (slog.Handler, func()) {
		if resolved != nil {
			resolved(program)
		}
		return slog.NewTextHandler(output, nil), func() {}
	})
}

func TestHostTestDiagnosticsStayLocal(t *testing.T) {
	var output bytes.Buffer
	resolutions := 0
	options := Options{Models: []Model{{Name: "fixture", Store: "store", Object: "object"}}, Source: fakeSource{}, Leases: newFakeLeases()}
	h, err := newTestHostDiagnostics(options, &output, func(program string) {
		resolutions++
		if program != "modelhostd" {
			t.Errorf("diagnostics program %q", program)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	h.loadLogger.Info("fixture-owned diagnostics", "result", "captured")
	h.Close()
	if resolutions != 1 || !strings.Contains(output.String(), "fixture-owned diagnostics") || !strings.Contains(output.String(), "result=captured") {
		t.Fatalf("local resolutions=%d captured=%q", resolutions, output.String())
	}
	ordinary, err := newTestHost(options)
	if err != nil {
		t.Fatal(err)
	}
	defer ordinary.Close()
	if _, ok := ordinary.loadLogger.Handler().(*slog.TextHandler); !ok {
		t.Fatal("ordinary fixture did not select its local text handler")
	}
}

// This regression inspects source only: its failing control never resolves or
// connects to the installed runtime. The explicit owned logging fixture uses
// newHost with an explicit-endpoint NewDefaultHandler and remains independently exercised.
func TestHostTestConstructorsUseOwnedDiagnostics(t *testing.T) {
	unsafe, err := parser.ParseFile(token.NewFileSet(), "control.go", `package host
func control() { New(Options{}); resolvedDiagnostics("fixture") }`, 0)
	if err != nil || len(ambientTestConstructorCalls(unsafe)) != 2 {
		t.Fatalf("inert source control did not expose ambient constructors: %v", err)
	}
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), entry.Name(), nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range ambientTestConstructorCalls(file) {
			t.Errorf("%s calls ambient %s; use the test-owned constructor", entry.Name(), name)
		}
	}
}

func ambientTestConstructorCalls(file *ast.File) []string {
	var names []string
	if file == nil {
		return names
	}
	ast.Inspect(file, func(node ast.Node) bool {
		call, ok := node.(*ast.CallExpr)
		if !ok {
			return true
		}
		name, ok := call.Fun.(*ast.Ident)
		if ok && (name.Name == "New" || name.Name == "resolvedDiagnostics") {
			names = append(names, name.Name)
		}
		return true
	})
	return names
}

// newRecordingHost is a host whose own records, the engines' output among
// them, are kept in records through the logging package's slog handler.
func newRecordingHost(options Options) (*Host, *loadRecords, error) {
	records := &loadRecords{}
	h, err := newHost(options, func(string) (slog.Handler, func()) {
		return logging.NewHandler(records, &logging.Options{Program: "modelhostd"}), func() {}
	})
	return h, records, err
}

// composedRecording is composed with its records kept.
func composedRecording(t *testing.T, leases *fakeLeases, adjust func(*Options)) (*Host, *loadRecords) {
	t.Helper()
	var records *loadRecords
	h := composedWith(t, leases, adjust, func(options Options) (*Host, error) {
		h, kept, err := newRecordingHost(options)
		records = kept
		return h, err
	})
	return h, records
}

// recordingHost is the fixture's host with its records kept.
func (f *videoFixture) recordingHost(t *testing.T, leases *fakeLeases, adjust func(*Options)) (*Host, *loadRecords) {
	t.Helper()
	options := Options{Leases: leases, Source: fakeSource{}, Idle: time.Hour, Renew: 50 * time.Millisecond, Wait: time.Second,
		Video: &VideoOptions{Model: testVideoModel, Engine: f.engine, Store: f.store, Poll: 20 * time.Millisecond}}
	if adjust != nil {
		adjust(&options)
	}
	h, records, err := newRecordingHost(options)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(h.Close)
	return h, records
}

// snapshot is the records written so far.
func (s *loadRecords) snapshot() []logwire.Record {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]logwire.Record(nil), s.records...)
}

// await is the first record match accepts, within ten seconds.
func (s *loadRecords) await(t *testing.T, match func(logwire.Record) bool) logwire.Record {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		for _, r := range s.snapshot() {
			if match(r) {
				return r
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("no matching record among %+v", s.snapshot())
		}
	}
}

// privateOnly fails when text is in any record outside an engine output
// record's output.private (KIT-P2, logging LOG-P12). The stand-in engine
// prints a line its arguments carry, and the launch record's args.private
// holds those.
func (s *loadRecords) privateOnly(t *testing.T, text string) {
	t.Helper()
	for _, r := range s.snapshot() {
		if strings.Contains(r.Msg, text) {
			t.Fatalf("%q in the message of %+v", text, r)
		}
		for k, v := range r.Attrs {
			engineLine := k == "output.private" && r.Msg == "engine output"
			launchArgs := k == "args.private" && r.Msg == "engine launch"
			if strings.Contains(v, text) && !engineLine && !launchArgs {
				t.Fatalf("%q under %s of %+v", text, k, r)
			}
		}
	}
}

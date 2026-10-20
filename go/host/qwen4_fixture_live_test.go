package host

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-identity/go/privatedir"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	router "github.com/openabstractions/abstraction-router/go"
)

// TestLiveQwen4FixtureChat runs one chat turn on a synthetic qwen4exp file
// through the modelhost provider's chat route and the pinned engine, staged
// as modelhostd engine install stages it. The file is the random-weight
// Qwen4 MoE model that llama.cpp's test-llama-archs writes with
// `-a '^qwen4exp$' -o DIR` (18 MB, per-layer n-gram table included). The
// engine reads that table with --lazy-mode on, as for the catalogue's file.
func TestLiveQwen4FixtureChat(t *testing.T) {
	if os.Getenv("OA_LIVE_QWEN4_FIXTURE") != "1" {
		t.Skip("set OA_LIVE_QWEN4_FIXTURE=1, MODELHOST_LIVE_ENGINE and MODELHOST_LIVE_QWEN4 for one Qwen4 fixture chat")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	program := need("MODELHOST_LIVE_ENGINE")
	model := need("MODELHOST_LIVE_QWEN4")
	info, err := os.Stat(model)
	if err != nil {
		t.Fatal(err)
	}
	state := t.TempDir()
	// The engine's endpoint folder is short and private to this account.
	short, err := os.MkdirTemp("", "oaq")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(short)
	sockets := filepath.Join(short, "s")
	if err := privatedir.Make(sockets); err != nil {
		t.Fatal(err)
	}
	log, err := os.Create(filepath.Join(state, "engine.log"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		log.Close()
		if t.Failed() {
			if tail, err := os.ReadFile(filepath.Join(state, "engine.log")); err == nil {
				if len(tail) > 8192 {
					tail = tail[len(tail)-8192:]
				}
				t.Logf("engine log tail:\n%s", tail)
			}
		}
	}()

	const name = "live:qwen4-fixture"
	pin, ok := PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		t.Fatal("no pinned engine for this platform")
	}
	if err := CheckEngine(context.Background(), program, EngineRecord(state, pin)); err != nil {
		t.Fatalf("engine folder: %v", err)
	}
	var provider *inference.Provider
	diagnostics := &lockedBuffer{}
	defer func() {
		if t.Failed() {
			t.Logf("provider diagnostics:\n%s", diagnostics.String())
		}
	}()
	h, err := newTestHostDiagnostics(Options{
		Models: []Model{{Name: name, Store: "live", Object: "qwen4"}},
		Engine: Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin),
			Arguments: []string{"--ctx-size", "4096", "--parallel", "1", "--load-mode", "none", "--lazy-mode", "on"},
			Sockets:   sockets, MemoryLimit: 8 << 30, Ready: 5 * time.Minute, tap: log},
		Source: fakeSource{objects: map[string]Object{"live/qwen4": {Store: "live", ID: "qwen4", Path: model,
			File: filepath.Base(model), Family: "qwen4exp", Size: info.Size()}}},
		Leases: newFakeLeases(), Idle: time.Hour,
		Active:  func(model string) bool { return provider != nil && provider.ActiveForModel(model) },
		OnError: func(err error) { t.Logf("provider: %v", err) },
	}, diagnostics, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()

	r := router.New()
	engine := router.OpenAICompatible("modelhost", h.Base(name), "/v1", h.Models())
	engine.Profiles = []string{router.ProfileChat}
	r.SetHosts(engine)
	provider, err = newEngineProvider(inference.Config{
		Router: r, Admit: modelhostAdmit(h),
		Decide: func(context.Context, inference.Subject, string, string) (string, error) { return "permitted", nil },
		Apply: func(context.Context, inference.Subject, string, string, string) (map[string]string, string) {
			return nil, "applied"
		},
		HTTP: EngineClient(h, func(err error) { t.Logf("engine client: %v", err) }),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()

	ctx := t.Context()
	if _, err := h.Ensure(ctx, name); err != nil {
		t.Fatalf("load: %v", err)
	}
	subject := inference.Subject{Account: "live", Program: "qwen4-fixture-test"}
	admission := provider.Start(ctx, subject, wire.Request{
		Model: name,
		Messages: []wire.Message{{Role: wire.RoleUser, Parts: []wire.Part{{Kind: wire.PartKindText,
			Text: "Say hello."}}}},
		Options: &wire.Options{MaxOutput: 16},
	})
	if admission.Outcome != wire.StartOutcomeAccepted {
		t.Fatalf("chat admission=%s reason=%q", admission.Outcome, admission.Reason)
	}
	cursor := int64(0)
	for ctx.Err() == nil {
		page := provider.Observe(ctx, subject, admission.Operation, cursor, 256, 65536, 1000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("chat observe=%s", page.Outcome)
		}
		for _, delta := range page.Deltas {
			cursor++
			if delta.Kind != wire.DeltaKindEnd {
				continue
			}
			if delta.End == nil || delta.End.Outcome != wire.ReplyOutcomeCompleted || delta.End.Usage.Input == 0 ||
				delta.End.Usage.Output == 0 {
				t.Fatalf("chat end=%+v", delta.End)
			}
			t.Logf("qwen4exp fixture chat completed: %d input tokens, %d output tokens",
				delta.End.Usage.Input, delta.End.Usage.Output)
			return
		}
	}
	t.Fatalf("chat did not complete: %v", ctx.Err())
}

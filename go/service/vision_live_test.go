package service

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"image"
	"image/color"
	"image/png"
	"os"
	"os/user"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	res "github.com/openabstractions/abstraction-resource/go/abstraction/resource"
	router "github.com/openabstractions/abstraction-router/go"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/source"
)

// grantedLeases is a lease book that grants every load; the live test's
// one engine is the only GPU holder it starts.
type grantedLeases struct{}

func (grantedLeases) Acquire(resource string, amount int64, _ time.Duration) (res.AcquireResult, error) {
	return res.AcquireResult{Outcome: res.AcquireOutcomeAcquired, Lease: &res.Lease{ID: "live-vision", Resource: resource, Amount: amount}, Asked: []res.YieldRecord{}}, nil
}
func (grantedLeases) Renew(string) (res.LeaseChange, error) {
	return res.LeaseChange{Applied: true}, nil
}
func (grantedLeases) BindProcess(string, int) (res.ProcessBindResult, error) {
	return res.ProcessBindResult{Outcome: res.ProcessBindOutcomeBound}, nil
}
func (grantedLeases) Release(string) (res.LeaseChange, error) {
	return res.LeaseChange{Applied: true}, nil
}
func (grantedLeases) Label(string, string) (res.LeaseChange, error) {
	return res.LeaseChange{Applied: true}, nil
}
func (grantedLeases) Observe(ctx context.Context, cursor string, wait time.Duration) (res.YieldPage, error) {
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
	}
	return res.YieldPage{Requests: []res.YieldRequest{}, Next: cursor}, nil
}
func (grantedLeases) Answer(context.Context, string, res.YieldAnswer, string) (res.AnswerResult, error) {
	return res.AnswerResult{Recorded: true}, nil
}

// TestLiveGemmaDescribesAPictureThroughOAInferenceComplete is the image
// input end-to-end check of model capabilities: a picture stored as the
// caller's content goes as a chat@3 image part, the shape
// oa_inference_complete sends for image_path; the runtime's chat@3 owner
// relays it to modelhost, staging the bytes in modelhost's content store;
// modelhost launches the real llama-server with the model's --mmproj; the
// OpenAI translation sends the image as image_url data; and the model names
// the picture's colours. The runtime's router reads image input from
// modelhost's description.
//
// It runs only with OA_LIVE_VISION=1 and:
//   - OA_LIVE_VISION_HOME: a home whose Hugging Face cache holds one GGUF
//     model and its mmproj in one snapshot;
//   - OA_LIVE_VISION_ENGINE: the pinned llama-server executable;
//   - OA_LIVE_VISION_STATE: a state folder for the engine's file record.
func TestLiveGemmaDescribesAPictureThroughOAInferenceComplete(t *testing.T) {
	if os.Getenv("OA_LIVE_VISION") != "1" {
		t.Skip("set OA_LIVE_VISION=1 and OA_LIVE_VISION_* for one real vision chat")
	}
	if err := identity.CanEver(listen.Program); err != nil || runtime.GOOS != "windows" {
		t.Skip("native engine peer proof requires Windows")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	home, program, state := need("OA_LIVE_VISION_HOME"), need("OA_LIVE_VISION_ENGINE"), need("OA_LIVE_VISION_STATE")
	snapshots, err := filepath.Glob(filepath.Join(home, ".cache", "huggingface", "hub", "models--*", "snapshots", "*", "*.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	locator := ""
	for _, file := range snapshots {
		if !strings.Contains(strings.ToLower(filepath.Base(file)), "mmproj") {
			rel, err := filepath.Rel(filepath.Join(home, ".cache", "huggingface", "hub"), file)
			if err != nil {
				t.Fatal(err)
			}
			locator = filepath.ToSlash(rel)
		}
	}
	if locator == "" {
		t.Fatalf("no model in %v", snapshots)
	}
	const name = "gemma-4-26b"
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	current, err := user.Current()
	if err != nil {
		t.Fatal(err)
	}
	runtimeProgram, principal := identity.NormalizeSubjectProgram(self), identity.User{Kind: "windows", SID: current.Uid}
	account, err := principal.Account()
	if err != nil {
		t.Fatal(err)
	}
	pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		t.Fatal("no pinned engine for this platform")
	}
	sockets, err := os.MkdirTemp("", "oa-vis")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(sockets) })
	// The leaf: modelhostd's chat provider as modelhostd serve composes it.
	var leaf *inference.Provider
	model, err := host.New(host.Options{
		Models: []host.Model{{Name: name, Store: "huggingface", Object: locator}},
		Engine: host.Engine{Program: program, Pin: pin, Record: host.EngineRecord(state, pin), Sockets: filepath.Join(sockets, "s"),
			Arguments: []string{"--ctx-size", "8192", "--parallel", "1"}, Ready: 10 * time.Minute, MemoryLimit: 48 << 30},
		Source: host.NewLocalStores(source.Env{GOOS: runtime.GOOS, Home: home, Getenv: func(string) string { return "" }}),
		Leases: grantedLeases{}, Idle: time.Hour,
		Active:  func(name string) bool { return leaf != nil && leaf.ActiveForModel(name) },
		OnError: func(err error) { t.Logf("modelhost: %v", err) },
	})
	if err != nil {
		t.Fatal(err)
	}
	// Close stops the engine this test started, by its own process handle.
	t.Cleanup(model.Close)
	facts, cancel := context.WithTimeout(context.Background(), time.Minute)
	model.RefreshFacts(facts)
	cancel()
	content, err := providerhost.NewDesignatedContent("modelhost-content", filepath.Join(state, "content"), filepath.Join(state, "uploads.json"), []string{runtimeProgram}, 20<<20)
	if err != nil {
		t.Fatal(err)
	}
	config := ProviderConfig(model, Routes(model, false), func(err error) { t.Logf("leaf: %v", err) })
	config.ResolveContent = content.ResolveContent
	leaf, err = inference.New(config)
	if err != nil {
		t.Fatal(err)
	}
	endpoint := `\\.\pipe\oa-live-vision-` + hex.EncodeToString([]byte(time.Now().Format("150405.000")))
	leafDone, err := listen.UseTestRuntimeLeaf(endpoint)
	if err != nil {
		t.Fatal(err)
	}
	defer leafDone()
	served, err := Listen(leaf, runtimeProgram)
	if err != nil {
		t.Fatal(err)
	}
	served.Content = content.Component
	served.ModelCapabilities = ModelCapabilities(model)
	serveCtx, stop := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- served.Serve(serveCtx) }()
	t.Cleanup(func() { stop(); <-done; leaf.Close() })

	// The runtime: its router reads modelhost's description, and its
	// inference service relays chat@3 to it.
	native, err := router.NewNative(declaration.ProviderName, endpoint, listen.ServerExpectation{Principal: principal, Program: runtimeProgram}, []string{name}, []string{router.ProfileChat})
	if err != nil {
		t.Fatal(err)
	}
	routes := router.New(native)
	surveyCtx, surveyed := context.WithTimeout(context.Background(), time.Minute)
	defer surveyed()
	if err := routes.SurveyContext(surveyCtx); err != nil {
		t.Fatal(err)
	}
	caps := routes.AliasCapabilities(declaration.ProviderName, name)
	t.Logf("model capabilities: %+v", caps)
	if caps == nil || !slices.Contains(caps.Input, "image") {
		t.Fatalf("image input not advertised: %+v", caps)
	}

	// The picture is the caller's stored content; the runtime resolves it
	// from there.
	picture := image.NewRGBA(image.Rect(0, 0, 256, 256))
	for x := range 256 {
		for y := range 256 {
			c := color.RGBA{R: 230, G: 20, B: 20, A: 255}
			if x >= 128 {
				c = color.RGBA{R: 20, G: 40, B: 230, A: 255}
			}
			picture.Set(x, y, c)
		}
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, picture); err != nil {
		t.Fatal(err)
	}
	stored := encoded.Bytes()
	sum := sha256.Sum256(stored)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	mediator, err := inference.New(inference.Config{ChatLogicalOwner: "live-runtime-job-owner", Router: routes,
		Decide: func(context.Context, inference.Subject, string, string) (string, error) { return "permitted", nil },
		Apply: func(context.Context, inference.Subject, string, string, string) (map[string]string, string) {
			return nil, "not_permitted"
		},
		ResolveContent: func(_ context.Context, _ inference.Subject, asked string, max int64) ([]byte, inference.ContentOutcome) {
			if asked != digest || int64(len(stored)) > max {
				return nil, inference.ContentUnknown
			}
			return stored, inference.ContentResolved
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mediator.Close() })
	subject := inference.Subject{Account: account, Program: runtimeProgram}

	ctx, finish := context.WithTimeout(context.Background(), 12*time.Minute)
	defer finish()
	started := time.Now()
	window := mediator.GetChatHistoryWindow(subject)
	if window.Window == nil {
		t.Fatalf("history window: %+v", window)
	}
	admission := mediator.StartV4(ctx, subject, wire.RequestV4{
		Identity: acceptance.RequestIdentity{Key: "live-vision", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1},
		Target:   wire.ChatTarget{Model: name},
		Content: wire.ChatContentV4{Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{
			{Kind: wire.PartKindText, Text: "What two colours does this picture show? Answer in one short sentence."},
			{Kind: wire.PartKindImage, Digest: digest, MediaType: "image/png"}}}},
			Options:    &wire.ChatOptionsV4{MaxOutput: 128},
			Guarantees: []wire.ChatGuarantee{wire.ChatGuaranteeLocalOnly}}})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var text string
	var end *wire.ChatResult
	for cursor := int64(0); ; {
		page := mediator.ObserveV3(ctx, subject, admission.Request, cursor, 256, 1<<20, 30000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe: %+v", page)
		}
		for _, e := range page.Events {
			if e.End != nil {
				end = e.End
			}
			if e.Part != nil && e.Part.Kind == wire.ChatPartKindText {
				text += e.Part.Text
			}
		}
		cursor += int64(len(page.Events))
		if page.AtEnd {
			break
		}
	}
	t.Logf("%s in %s: %q (end %+v)", name, time.Since(started).Round(time.Second), text, end)
	if end == nil || end.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("completion %q ended %+v", text, end)
	}
	out := struct{ Text string }{text}
	answer := strings.ToLower(out.Text)
	if !strings.Contains(answer, "red") || !strings.Contains(answer, "blue") {
		t.Fatalf("the model did not describe the picture: %q", out.Text)
	}
}

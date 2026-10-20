package service

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	bridge "github.com/openabstractions/abstraction-provider-modelbridge/go/bridge"
	res "github.com/openabstractions/abstraction-resource/go/client"
	router "github.com/openabstractions/abstraction-router/go"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// granting is a lease service that grants whatever is asked for. What a
// refused acquire does is the host package's own test; this one measures the
// contract boundary.
type granting struct{ released chan string }

func (g granting) Acquire(resource string, amount int64, _ time.Duration) (res.AcquireResult, error) {
	return res.AcquireResult{Outcome: res.AcquireOutcomeAcquired,
		Lease: &res.Lease{ID: "lease-1", Resource: resource, Amount: amount}, Asked: []res.YieldRecord{}}, nil
}
func (g granting) Renew(string) (res.LeaseChange, error) { return res.LeaseChange{Applied: true}, nil }
func (g granting) BindProcess(string, int) (res.ProcessBindResult, error) {
	return res.ProcessBindResult{Outcome: res.ProcessBindOutcomeBound}, nil
}
func (granting) Label(string, string) (res.LeaseChange, error) {
	return res.LeaseChange{Applied: true}, nil
}

func (g granting) Release(lease string) (res.LeaseChange, error) {
	select {
	case g.released <- lease:
	default:
	}
	return res.LeaseChange{Applied: true}, nil
}
func (g granting) Observe(ctx context.Context, cursor string, wait time.Duration) (res.YieldPage, error) {
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
	}
	return res.YieldPage{Requests: []res.YieldRequest{}, Next: cursor}, nil
}
func (g granting) Answer(context.Context, string, res.YieldAnswer, string) (res.AnswerResult, error) {
	return res.AnswerResult{Recorded: true}, nil
}

type oneObject struct{ object host.Object }

func (o oneObject) Resolve(store, id string, _ bridge.Accepts) (host.Object, error) {
	if store == o.object.Store && id == o.object.ID {
		return o.object, nil
	}
	return host.Object{}, fmt.Errorf("no object %s/%s", store, id)
}
func (o oneObject) Stores() []string   { return []string{o.object.Store} }
func (o oneObject) Root(string) string { return "" }

func endpointFor(t *testing.T) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		return fmt.Sprintf(`\\.\pipe\modelhost-test-%d-%d`, os.Getpid(), time.Now().UnixNano())
	}
	dir, err := os.MkdirTemp("", "modelhost-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	return filepath.Join(dir, "s")
}

func buildFakeEngine(t *testing.T, buildOptions ...string) string {
	t.Helper()
	name := "fakeengine"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	target := filepath.Join(t.TempDir(), name)
	args := append([]string{"build", "-buildvcs=false"}, buildOptions...)
	build := exec.Command("go", append(args, "-o", target, "../host/testdata/fakeengine")...)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build fakeengine: %v\n%s", err, out)
	}
	return target
}

// openACL stands in for the read-only folder ACL, which tests do not set on
// their temporary folders.
type openACL struct{}

func (openACL) Restrict([]string) error                  { return nil }
func (openACL) Check(string, *programfiles.Handle) error { return nil }

// pinnedEngine is the stand-in engine under a pin of its own folder, which
// holds the program alone. An empty program configures no engine.
func pinnedEngine(t *testing.T, program string) host.Engine {
	t.Helper()
	sockets, err := os.MkdirTemp("", "oa-ms")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(sockets) })
	e := host.Engine{Program: program, Ready: time.Until(testWaitEnd(t)), Record: filepath.Join(t.TempDir(), "engine.files"),
		Sockets: filepath.Join(sockets, "s"), Files: programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})}
	if program == "" {
		return e
	}
	raw, err := os.ReadFile(program)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	e.Pin = host.EnginePin{Release: "test", Program: filepath.Base(program),
		Files: []programfiles.File{{Path: filepath.Base(program), Size: int64(len(raw)), SHA256: hex.EncodeToString(sum[:])}}}
	return e
}

// serve composes the whole provider — the model host, the inference provider
// over the engine's address, and the endpoint — and returns a chat@1 client.
func serve(t *testing.T, engine string) (*wire.ChatClient, *host.Host) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return serveForProgram(t, engine, identity.CanonicalProgramPath(filepath.Clean(self)))
}

func serveForProgram(t *testing.T, engine, runtimeProgram string) (*wire.ChatClient, *host.Host) {
	t.Helper()
	transport, model := serveTransport(t, engine, runtimeProgram)
	return wire.NewChatClient(transport), model
}

// serveTransport composes the provider as serve does and returns the
// transport to its endpoint, for any of the services it serves.
func serveTransport(t *testing.T, engine, runtimeProgram string, configure ...func(*host.Options)) (listen.FrameClient, *host.Host) {
	t.Helper()
	if err := identity.CanEver(listen.Program); err != nil || runtime.GOOS == "darwin" {
		t.Skip("Program proof unavailable")
	}
	weights := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(weights, make([]byte, 2048), 0o600); err != nil {
		t.Fatal(err)
	}
	var provider *inference.Provider
	options := host.Options{
		Models: []host.Model{{Name: "tiny:1b", Store: "fake", Object: "tiny"}},
		Engine: pinnedEngine(t, engine),
		Source: oneObject{object: host.Object{Store: "fake", ID: "tiny", Path: weights, File: "model.gguf", Size: 2048}},
		Leases: granting{released: make(chan string, 4)},
		Idle:   time.Hour,
		Active: func(name string) bool {
			if provider == nil {
				return false
			}
			return provider.ActiveForModel(name)
		},
	}
	for _, apply := range configure {
		apply(&options)
	}
	model, err := host.New(options)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(model.Close)
	r := router.New()
	r.SetHosts(router.OpenAICompatible("modelhost-engine", model.Base("tiny:1b"), "/v1", model.Models()))
	config := ProviderConfig(model, r, nil)
	config.Idle = 10 * time.Second
	provider, err = inference.New(config)
	if err != nil {
		t.Fatal(err)
	}
	endpoint := endpointFor(t)
	served, err := listenAt(t, endpoint, provider, runtimeProgram)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- served.Serve(ctx) }()
	t.Cleanup(func() { cancel(); <-done; provider.Close() })
	return listen.FrameClient{Endpoint: endpoint}.WithDefaults(35*time.Second, MaxFrameBytes), model
}

func TestSameAccountOtherProgramCannotCallModelHost(t *testing.T) {
	client, model := serveForProgram(t, buildFakeEngine(t), filepath.Join(t.TempDir(), "another-runtime"))
	admission, err := client.Start(chat())
	if err != nil || admission.Outcome != wire.StartOutcomeForbidden {
		t.Fatalf("unapproved Start = %+v, %v", admission, err)
	}
	if model.Loaded("tiny:1b") {
		t.Fatal("unapproved caller loaded the model")
	}
}

func TestListenRequiresRuntimeProgram(t *testing.T) {
	if h, err := Listen(nil); h != nil || err == nil {
		t.Fatalf("Listen without designation = %v, %v", h, err)
	}
}

func chat() wire.Request {
	return wire.Request{Model: "tiny:1b",
		Messages: []wire.Message{{Role: wire.RoleUser, Parts: []wire.Part{{Kind: wire.PartKindText, Text: "hi"}}}}}
}

// One chat@1 call loads the model and reads the engine's answer back through
// the contract. The load happened inside the call that needed it.
func TestChatLoadsTheModelAndMediatesToTheEngine(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the model host confirms its engine's listener through abstraction-identity's socket owner tables, which only Windows has; elsewhere every load is refused (MODELHOST-L7)")
	}
	client, model := serve(t, buildFakeEngine(t))
	if model.Loaded("tiny:1b") {
		t.Fatal("a model was loaded before any call arrived")
	}
	admission, err := client.Start(chat())
	if err != nil || admission.Outcome != wire.StartOutcomeAccepted {
		t.Fatalf("start %+v %v", admission, err)
	}
	var text strings.Builder
	cursor := int64(0)
	for i := 0; i < 50; i++ {
		page, err := client.Observe(admission.Operation, cursor, 256, 65536, 2000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe %+v %v", page, err)
		}
		for _, d := range page.Deltas {
			if d.Kind == wire.DeltaKindPart {
				text.WriteString(d.Part.Text)
			}
		}
		cursor = page.Next
		if page.AtEnd {
			break
		}
	}
	if !strings.Contains(text.String(), "hosted by tiny:1b") {
		t.Fatalf("the engine's answer read %q", text.String())
	}
	if !model.Loaded("tiny:1b") {
		t.Fatalf("after accepted execution the host does not hold %q", "tiny:1b")
	}
	t.Logf("chat@1 answered %q with lease %s", text.String(), model.Lease("tiny:1b"))
}

// chat@1 carries an image only as a content digest, and this provider
// resolves none, so an image part is refused at preflight: no lease is taken
// and no engine starts (b10825 review condition 6, MODELHOST-L8).
func TestAnImagePartIsRefusedBeforeAnyEngine(t *testing.T) {
	client, model := serve(t, buildFakeEngine(t))
	request := chat()
	request.Messages[0].Parts = append(request.Messages[0].Parts, wire.Part{Kind: wire.PartKindImage,
		Digest: "sha256:" + strings.Repeat("0", 64), MediaType: "image/png"})
	admission, err := client.Start(request)
	if err != nil {
		t.Fatal(err)
	}
	if admission.Outcome != wire.StartOutcomeUnavailable || admission.Reason != "content:unavailable" {
		t.Fatalf("start %+v, wanted unavailable with reason content:unavailable", admission)
	}
	if model.Loaded("tiny:1b") {
		t.Fatal("an image request loaded the model")
	}
}

// The configuration modelhostd serves reaches its engines through the media
// guard: a body naming a remote image never leaves the process.
func TestTheServedConfigurationGuardsTheEngine(t *testing.T) {
	reached := 0
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { reached++ }))
	defer engine.Close()
	var reported []error
	config := ProviderConfig(nil, router.New(), func(err error) { reported = append(reported, err) })
	body := `{"model":"tiny:1b","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://10.0.0.1/a.png"}}]}]}`
	resp, err := config.HTTP.Post(engine.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden || reached != 0 || len(reported) != 1 {
		t.Fatalf("status %d, engine reached %d times, %d refusals reported; wanted 403, 0 and 1", resp.StatusCode, reached, len(reported))
	}
}

// A refusal reaches the caller in the host's own word, not as a transport
// failure: no engine is configured, so the call reads no_engine.
func TestChatRefusesWithTheHostsOwnWord(t *testing.T) {
	client, _ := serve(t, "")
	admission, err := client.Start(chat())
	if err != nil {
		t.Fatal(err)
	}
	if admission.Outcome != wire.StartOutcomeUnavailable || admission.Reason != host.NoEngine {
		t.Fatalf("start %+v, wanted unavailable with reason %s", admission, host.NoEngine)
	}
}

// listenAt is Listen on a test runtime leaf that this process admits itself
// on and that calls to endpoint reach.
func listenAt(t *testing.T, endpoint string, provider *inference.Provider, runtimePrograms ...string) (*Host, error) {
	t.Helper()
	leafDone, err := listen.UseTestRuntimeLeaf(endpoint)
	if err != nil {
		return nil, err
	}
	t.Cleanup(leafDone)
	return Listen(provider, runtimePrograms...)
}

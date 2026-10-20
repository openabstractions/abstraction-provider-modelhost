//go:build windows

package host

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// TestLiveContainedChatRunsOnTheGPU is the chat engine's GPU path inside
// its AppContainer (ruling 49.3, KIT-P7): modelhostd serve's Engine, with
// Sandboxed set, loads a small model through the host's own Ensure, the
// engine runs in the launch set's sandbox with no network capability, its
// sockets are read once at readiness and never sampled, every layer goes
// to the GPU, and one short completion answers over its AF_UNIX socket.
// The sandbox is removed afterwards and every access list it changed is
// restored. One short GPU workload; the engine copy and the model are the
// test's own files (MODELHOST_LIVE_ENGINE, MODELHOST_LIVE_MODEL), never the
// installed ones.
func TestLiveContainedChatRunsOnTheGPU(t *testing.T) {
	if os.Getenv("OA_LIVE_CONTAINED_GPU") != "1" {
		t.Skip("set OA_LIVE_CONTAINED_GPU=1 with MODELHOST_LIVE_ENGINE, MODELHOST_LIVE_MODEL, MODELHOST_LIVE_STATE and MODELHOST_LIVE_SOCKETS")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	program, model, state, sockets := need("MODELHOST_LIVE_ENGINE"), need("MODELHOST_LIVE_MODEL"), need("MODELHOST_LIVE_STATE"), need("MODELHOST_LIVE_SOCKETS")
	info, err := os.Stat(model)
	if err != nil {
		t.Fatal(err)
	}
	pin, ok := PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		t.Fatal("no pinned engine for this platform")
	}
	defer removeLiveSandboxes(t, state)
	// The engine copy is installed as modelhostd engine install installs
	// it: proved against the pin, with the read-only engine ACL.
	if err := programfiles.NewVerifier(programfiles.Options{}).Install(context.Background(),
		Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin)}.tree()); err != nil {
		t.Fatalf("install the engine copy: %v", err)
	}
	output := &lockedBuffer{}
	const name = "live:contained"
	h, err := newTestHost(Options{
		Models: []Model{{Name: name, Store: "live", Object: "small"}},
		Engine: Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin), Sandboxed: true,
			Arguments: []string{"--ctx-size", "512", "--n-gpu-layers", "99", "--parallel", "1", "--log-verbosity", "4"},
			Sockets:   sockets, MemoryLimit: 8 << 30, Ready: 2 * time.Minute, tap: output},
		Source: fakeSource{objects: map[string]Object{"live/small": {Store: "live", ID: "small", Path: model,
			File: filepath.Base(model), Family: "smollm2", Size: info.Size()}}},
		Leases: newFakeLeases(), Idle: time.Hour,
		OnError: func(err error) { t.Logf("provider: %v", err) },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	if _, err := h.Ensure(ctx, name); err != nil {
		t.Fatalf("load: %v\n%s", err, output.String())
	}
	h.engineMu.Lock()
	p := h.engines[h.hosts[name]]
	h.engineMu.Unlock()
	if p == nil || p.sampled != "" || !p.owned.NetworkDenied() {
		t.Fatalf("the engine runs without the kernel's deny: %+v", p)
	}
	if !strings.Contains(output.String(), "offloaded") || !strings.Contains(output.String(), "Vulkan0") {
		t.Fatalf("the engine did not reach the GPU inside its container:\n%s", output.String())
	}
	body := `{"prompt":"The capital of France is","n_predict":8,"temperature":0}`
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, h.Base(name)+"/completion", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := EngineClient(h, func(err error) { t.Logf("engine client: %v", err) }).Do(request)
	if err != nil {
		t.Fatalf("completion: %v", err)
	}
	answer, _ := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	response.Body.Close()
	if response.StatusCode != http.StatusOK || !strings.Contains(string(answer), `"tokens_predicted":8`) {
		t.Fatalf("completion %d: %.300s", response.StatusCode, answer)
	}
	for _, line := range strings.Split(output.String(), "\n") {
		if strings.Contains(line, "offloaded") || strings.Contains(line, "Vulkan0 :") {
			t.Log(strings.TrimSpace(line))
		}
	}
}

// removeLiveSandboxes takes back every sandbox the test's state holds, as
// Setup's removal does (KIT-S4), and fails on any access list it could not
// restore.
func removeLiveSandboxes(t *testing.T, state string) {
	t.Helper()
	manifests, err := filepath.Glob(filepath.Join(SandboxFolder(state), "*.json"))
	if err != nil {
		t.Error(err)
		return
	}
	for _, manifest := range manifests {
		removal, err := sandbox.Remove(manifest, false)
		if err != nil {
			t.Errorf("remove %s: %v", manifest, err)
			continue
		}
		if len(removal.Changed) > 0 || !removal.ProfileDeleted {
			t.Errorf("removal %s: %+v", manifest, removal)
		}
	}
}

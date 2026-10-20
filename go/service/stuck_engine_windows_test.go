package service

import (
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	job "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// standInChatPackage packs the model host's C++ stand-in chat engine as an
// oa-engine package for this computer.
func standInChatPackage(t *testing.T) string {
	t.Helper()
	cxx := os.Getenv("CXX")
	if cxx == "" {
		cxx, _ = exec.LookPath("g++")
	}
	if cxx == "" {
		t.Skip("C++ unavailable")
	}
	flat, err := filepath.Abs(filepath.Dir(privateInput(t, "..", "..", "..", "abstraction-identity")))
	if err != nil {
		t.Fatal(err)
	}
	pkg := t.TempDir()
	arch := map[string]string{"amd64": "x64", "arm64": "arm64"}[runtime.GOARCH]
	folder := filepath.Join(pkg, "windows-"+arch+"-cpu")
	if err := os.Mkdir(folder, 0o700); err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(folder, "chat-engine.exe")
	args := []string{"-std=c++17", "-O1", "-static", "-pthread", "-o", program, "../host/testdata/chatengine/main.cpp"}
	for _, dir := range []string{"abstraction-provider-kit/cpp", "abstraction-identity/cpp", "abstraction-inference/cpp", "abstraction-storage/cpp", "abstraction-rights/cpp", "abstraction-provider-kit/go/modelbytes"} {
		args = append(args, "-I", filepath.Join(flat, dir))
	}
	if out, err := exec.CommandContext(t.Context(), cxx, args...).CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	raw, err := os.ReadFile(program)
	if err != nil {
		t.Fatal(err)
	}
	manifest := fmt.Sprintf(`{"name":"stand-in-chat","version":"0.1.0","publisher":"OpenAbstractions",
"serves":["abstraction.provider/engine@1","abstraction.inference/chat-engine@1"],"binding":{"kind":"oa-engine"},
"builds":[{"os":"windows","arch":%q,"backend":"cpu","program":"chat-engine.exe","files":[{"path":"chat-engine.exe","size":%d,"sha256":"%x"}]}],
"parts":[{"role":"weights","formats":["gguf"],"required":true,"loans":["mapping"]}],"resources":{"device":"cpu","base":1048576}}`, arch, len(raw), sha256.Sum256(raw))
	if err := os.WriteFile(filepath.Join(pkg, "oa-engine.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	return pkg
}

// standInTurn runs one chat@3 turn through the relay and returns its end.
func standInTurn(t *testing.T, r *relayed, key, tool, text string) wire.ChatResult {
	t.Helper()
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history: %+v %v", window, err)
	}
	content := wire.ChatContent{Guarantees: []wire.ChatGuarantee{}, Messages: []wire.ChatMessage{
		{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}}}
	if tool != "" {
		content.Tools = []wire.ChatTool{{Name: tool, Description: "d", Parameters: "{}"}}
	}
	admission, err := chat.Start(wire.RequestV3{Identity: job.RequestIdentity{Key: key, HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content})
	if err != nil || admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start %s: %+v %v", key, admission, err)
	}
	for cursor := int64(0); ; {
		page, err := chat.Observe(admission.Request, cursor, 64, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe %s at %d: %+v %v", key, cursor, page, err)
		}
		for _, e := range page.Events {
			if e.End != nil {
				return *e.End
			}
		}
		cursor = page.Next
	}
}

// fileResidency lends the model as one mapping part: an open handle on
// path, and a lease pipe whose write end goes with the loan.
type fileResidency struct {
	lend2.Lending
	t    *testing.T
	path string
}

func (r fileResidency) Lend(_ string, model, _ string, _ []lend2.Delivery, _ []lend2.DeviceHandle, _ string) (lend2.LendResult, error) {
	var reader, writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { windows.CloseHandle(reader) })
	name, err := windows.UTF16PtrFromString(r.path)
	if err != nil {
		r.t.Fatal(err)
	}
	h, err := windows.CreateFile(name, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, 0, 0)
	if err != nil {
		r.t.Fatal(err)
	}
	backing := lend2.BackingFile
	loan := &lend2.Loan{ID: "loan-" + model, Object: model, Program: "residencyd", Lease: int64(writer), Residence: lend2.ResidenceStored, Proven: true,
		Parts: []lend2.Part{{Role: "weights", Digest: "sha256:" + strings.Repeat("ab", 32), Length: 4, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(h)}}}
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: loan}, nil
}

// An engine that stops reading its channel while the model host
// writes a turn's text to it is stopped by its PID; the turn ends
// engine:not_reading, and the next turn loads the model again.
func TestStuckEngineIsStoppedAndReloads(t *testing.T) {
	r := servePackage(t, standInChatPackage(t), func(o *host.IPCEngineOptions) {
		weights := filepath.Join(t.TempDir(), "weights.gguf")
		if err := os.WriteFile(weights, []byte("GGUF"), 0o600); err != nil {
			t.Fatal(err)
		}
		o.Parts = map[string]host.PartSource{"weights": {Model: "m", Path: weights}}
		o.Borrowing = fileResidency{t: t, path: weights}
		o.Context = t.Context()
		o.IOIdle = 200 * time.Millisecond
		o.Report = func(err error) { t.Logf("engine report: %v", err) }
	})
	end := standInTurn(t, r, "stuck", "stuck", strings.Repeat("x", 4<<20))
	if end.Outcome != wire.ChatResultOutcomeFailed || end.Cause != "engine:not_reading" {
		t.Fatalf("a stuck engine's turn ended %+v, want failed engine:not_reading", end)
	}
	select {
	case <-r.exits:
	case <-time.After(time.Until(r.end)):
		t.Fatal("the stuck engine's process did not exit")
	}
	if end := standInTurn(t, r, "after", "", "hello"); end.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("the turn after a stuck engine: %+v, want completed on a reloaded engine", end)
	}
}

// The C++ stand-in computes for five idle limits before its
// handler reads a 4 MiB turn; the SDK's reader keeps taking the model
// host's frames, so the engine is not stopped and the turn completes.
func TestComputingEngineIsNotStopped(t *testing.T) {
	r := servePackage(t, standInChatPackage(t), func(o *host.IPCEngineOptions) {
		weights := filepath.Join(t.TempDir(), "weights.gguf")
		if err := os.WriteFile(weights, []byte("GGUF"), 0o600); err != nil {
			t.Fatal(err)
		}
		o.Parts = map[string]host.PartSource{"weights": {Model: "m", Path: weights}}
		o.Borrowing = fileResidency{t: t, path: weights}
		o.Context = t.Context()
		o.IOIdle = 200 * time.Millisecond
	})
	if end := standInTurn(t, r, "compute", "compute", strings.Repeat("x", 4<<20)); end.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("a computing engine's turn: %+v, want completed", end)
	}
	select {
	case x := <-r.exits:
		t.Fatalf("a computing engine was stopped: %+v", x)
	default:
	}
}

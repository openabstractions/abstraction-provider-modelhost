package service

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-identity/listen"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	job "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// toolEnginePackage is testdata/toolengine built with CXX or g++ and packed.
func toolEnginePackage(t *testing.T) string {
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
	program := filepath.Join(folder, "tool-engine.exe")
	// MinGW's headers lack this flag's name.
	args := []string{"-std=c++17", "-O1", "-Wall", "-Wextra", "-static", "-pthread", "-DKF_FLAG_NO_PACKAGE_REDIRECTION=0x00010000", "-o", program, "testdata/toolengine/engine.cpp"}
	for _, dir := range []string{"abstraction-identity/cpp/include", "abstraction-identity/cpp", "abstraction-inference/cpp", "abstraction-job/cpp", "abstraction-rights/cpp"} {
		args = append(args, "-I", filepath.Join(flat, dir))
	}
	if out, err := exec.CommandContext(t.Context(), cxx, append(args, "-lws2_32", "-ladvapi32", "-lole32", "-lshell32")...).CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	raw, err := os.ReadFile(program)
	if err != nil {
		t.Fatal(err)
	}
	manifest := fmt.Sprintf(`{"name":"tool-engine","version":"0.1.0","publisher":"OpenAbstractions","serves":["abstraction.inference/chat@3"],
"binding":{"kind":"oa-ipc"},"builds":[{"os":"windows","arch":%q,"backend":"cpu","program":"tool-engine.exe","files":[{"path":"tool-engine.exe","size":%d,"sha256":"%x"}]}],
"arguments":[{"words":["--endpoint","{endpoint}"]}],"parts":[],"resources":{"device":"cpu","base":1048576}}`, arch, len(raw), sha256.Sum256(raw))
	if err := os.WriteFile(filepath.Join(pkg, "oa-engine.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	return pkg
}

// TestModelhostRelaysAFileSizedToolCall sends a 100 KiB tool call through
// modelhost to an engine that serves chat@3 and reads one of the same size
// back. A small frame that weighs more than a caller may hold is refused
// before that engine starts.
func TestModelhostRelaysAFileSizedToolCall(t *testing.T) {
	r := servePackage(t, toolEnginePackage(t), nil)
	heavy := []byte(strings.Repeat("{", 1<<19))
	if _, err := r.client().ExchangeFrame(heavy); !errors.Is(err, listen.ErrFrameTooLarge) {
		t.Fatalf("a 256 MiB weight: %v", err)
	}
	if r.engine.Process() != nil {
		t.Fatal("a refused frame started the engine")
	}
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history: %+v %v", window, err)
	}
	arguments := `{"filePath":"a.txt","content":"` + strings.Repeat(`line é\n`, 100<<10/8) + `"}`
	admission, err := chat.Start(wire.RequestV3{
		Identity: job.RequestIdentity{Key: "file", HistoryEpoch: window.Window.HistoryEpoch}, Target: wire.ChatTarget{Model: "tool-engine"},
		Content: wire.ChatContent{Guarantees: []wire.ChatGuarantee{}, Messages: []wire.ChatMessage{
			{Role: wire.RoleAssistant, Parts: []wire.ChatInputPart{{Kind: wire.PartKindToolCall, CallID: "c1", Name: "write", Arguments: arguments}}},
			{Role: wire.RoleTool, Parts: []wire.ChatInputPart{{Kind: wire.PartKindToolResult, CallID: "c1", Text: "written"}}}}}})
	if err != nil || admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v %v", admission, err)
	}
	var back *wire.ChatPart
	for cursor, ended := int64(0), false; !ended; {
		page, err := chat.Observe(admission.Request, cursor, 16, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe at %d: %+v %v", cursor, page, err)
		}
		for _, e := range page.Events {
			if e.Part != nil {
				back = e.Part
			}
			if e.End != nil {
				ended = true
				if e.End.Outcome != wire.ChatResultOutcomeCompleted {
					t.Fatalf("ended %+v", e.End)
				}
			}
		}
		cursor = page.Next
	}
	if back == nil || back.Kind != wire.ChatPartKindToolCall || back.Name != "back-write" || back.Arguments != arguments {
		t.Fatalf("a %d byte call came back as %.200v", len(arguments), back)
	}
}

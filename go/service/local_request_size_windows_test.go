package service

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-identity/listen"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	job "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// sizeEnginePackage is testdata/sizeengine built with CXX or g++ and packed.
// maxRequest 0 leaves the receiver stating no size, as an older engine does.
func sizeEnginePackage(t *testing.T, name string, maxRequest uint32) string {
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
	program := filepath.Join(folder, "size-engine.exe")
	args := []string{"-std=c++17", "-O1", "-Wall", "-Wextra", "-static", "-pthread", "-DKF_FLAG_NO_PACKAGE_REDIRECTION=0x00010000", "-o", program, "testdata/sizeengine/engine.cpp"}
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
	words := `["--endpoint","{endpoint}"`
	if maxRequest != 0 {
		words += `,"--max-request","` + strconv.FormatUint(uint64(maxRequest), 10) + `"`
	}
	words += `]`
	manifest := fmt.Sprintf(`{"name":%q,"version":"0.1.0","publisher":"OpenAbstractions","serves":["abstraction.inference/chat@3"],
"binding":{"kind":"oa-ipc"},"builds":[{"os":"windows","arch":%q,"backend":"cpu","program":"size-engine.exe","files":[{"path":"size-engine.exe","size":%d,"sha256":"%x"}]}],
"arguments":[{"words":%s}],"parts":[],"resources":{"device":"cpu","base":1048576}}`, name, arch, len(raw), sha256.Sum256(raw), words)
	if err := os.WriteFile(filepath.Join(pkg, "oa-engine.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	return pkg
}

// sizeEngineRequest is one user text part under an epoch.
func sizeEngineRequest(epoch, model, text string) wire.RequestV3 {
	digest := sha256.Sum256([]byte(text))
	return wire.RequestV3{
		Identity: job.RequestIdentity{Key: fmt.Sprintf("k%x", digest[:8]), HistoryEpoch: epoch},
		Target:   wire.ChatTarget{Model: model},
		Content: wire.ChatContent{Guarantees: []wire.ChatGuarantee{}, Messages: []wire.ChatMessage{
			{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}}},
	}
}

// sizeEngineChat answers the text of one chat through r's relayed chat@3.
func sizeEngineChat(t *testing.T, r *relayed, model, text string) (string, wire.ChatResult) {
	t.Helper()
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history: %+v %v", window, err)
	}
	admission, err := chat.Start(sizeEngineRequest(window.Window.HistoryEpoch, model, text))
	if err != nil || admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start %d bytes: %+v %v", len(text), admission, err)
	}
	var answer strings.Builder
	for cursor := int64(0); ; {
		page, err := chat.Observe(admission.Request, cursor, 16, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe at %d: %+v %v", cursor, page, err)
		}
		for _, event := range page.Events {
			if event.Part != nil {
				answer.WriteString(event.Part.Text)
			}
			if event.End != nil {
				return answer.String(), *event.End
			}
		}
		cursor = page.Next
	}
}

// The stand-in states 8 MiB so a chat over its stated size fits the test's
// memory; the shipped engine states 64 MiB (adopters/llamacpp/oa-engine).
const sizeEngineStated = 8 << 20

// TestLocalChatLargeRequestCrossesTheEngineHop sends chats over 1 MiB through
// modelhost to a stand-in engine that states its request size: 4 MiB arrives
// byte for byte and comes back, a request over the leaf hop's stated size is
// refused as too_large before it is sent, and a chat whose frame is over the
// engine's stated size ends as the context overflow the app compacts on.
func TestLocalChatLargeRequestCrossesTheEngineHop(t *testing.T) {
	r := servePackage(t, sizeEnginePackage(t, "size-engine", sizeEngineStated), nil)
	if _, err := r.client().ExchangeFrame(make([]byte, int(listen.MaxRequestFrame)+1)); !errors.Is(err, listen.ErrFrameTooLarge) ||
		!errors.Is(err, listen.ErrRequestNotSent) || errors.Is(err, listen.ErrRequestBusy) {
		t.Fatalf("one over the leaf hop's stated size: %v", err)
	}
	if r.engine.Process() != nil {
		t.Fatal("a refused request started the engine")
	}
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history: %+v %v", window, err)
	}

	const chatBytes = 4 << 20
	pattern := "aZ09 é\n\\\"{}[]'"
	text := strings.Repeat(pattern, chatBytes/len(pattern))
	text += strings.Repeat("x", chatBytes-len(text))
	answer, end := sizeEngineChat(t, r, "size-engine", text)
	if end.Outcome != wire.ChatResultOutcomeCompleted || answer != text {
		t.Fatalf("4 MiB arrived as %d bytes that differ, end %+v", len(answer), end)
	}
	if r.engine.Process() == nil {
		t.Fatal("no engine ran after a relayed chat")
	}

	over := sizeEngineRequest(window.Window.HistoryEpoch, "size-engine", strings.Repeat("x", sizeEngineStated))
	admission, err := chat.Start(over)
	if err != nil || admission.Outcome != wire.ChatStartOutcomeInvalid || admission.Reason != "upstream:context_length_exceeded:0:0" || admission.Request != "" {
		t.Fatalf("one over the engine's stated size: %+v %v", admission, err)
	}
	if answer, end := sizeEngineChat(t, r, "size-engine", "still here"); end.Outcome != wire.ChatResultOutcomeCompleted || answer != "still here" {
		t.Fatalf("after the refusal answered %q, end %+v", answer, end)
	}
}

// TestLocalChatToAnOlderEngineEndsAsAnOverflow has a stand-in engine that
// states no size: a small chat answers as today, and a request over 1 MiB is
// refused before dispatch as the context overflow the app compacts on.
func TestLocalChatToAnOlderEngineEndsAsAnOverflow(t *testing.T) {
	r := servePackage(t, sizeEnginePackage(t, "size-engine-old", 0), nil)
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history: %+v %v", window, err)
	}
	if answer, end := sizeEngineChat(t, r, "size-engine-old", "hello old engine"); end.Outcome != wire.ChatResultOutcomeCompleted || answer != "hello old engine" {
		t.Fatalf("a small chat answered %q, end %+v", answer, end)
	}
	admission, err := chat.Start(sizeEngineRequest(window.Window.HistoryEpoch, "size-engine-old", strings.Repeat("x", 4<<20)))
	if err != nil || admission.Outcome != wire.ChatStartOutcomeInvalid || admission.Reason != "upstream:context_length_exceeded:0:0" || admission.Request != "" {
		t.Fatalf("4 MiB to an unstated engine: %+v %v", admission, err)
	}
	if answer, end := sizeEngineChat(t, r, "size-engine-old", "still here"); end.Outcome != wire.ChatResultOutcomeCompleted || answer != "still here" {
		t.Fatalf("after the refusal answered %q, end %+v", answer, end)
	}
}

// TestEngineRefusalWords keeps the engine hop's refusals certain: too_large
// and busy before dispatch are told apart, and a reply too large or a call of
// uncertain delivery is no request refusal.
func TestEngineRefusalWords(t *testing.T) {
	tooLarge := fmt.Errorf("%w: %w", listen.ErrRequestNotSent, listen.ErrFrameTooLarge)
	if a, ok := engineRefusal(tooLarge); !ok || a.Outcome != wire.ChatStartOutcomeInvalid || a.Reason != "upstream:context_length_exceeded:0:0" {
		t.Fatalf("too_large: %+v %v", a, ok)
	}
	busy := fmt.Errorf("%w: %w", listen.ErrRequestNotSent, listen.ErrRequestBusy)
	if a, ok := engineRefusal(busy); !ok || a.Outcome != wire.ChatStartOutcomeUnavailable || a.Reason != "busy:request_bytes" || a.RetryAfterMs == nil {
		t.Fatalf("busy: %+v %v", a, ok)
	}
	if _, ok := engineRefusal(listen.ErrFrameTooLarge); ok {
		t.Fatal("a reply too large is no request refusal")
	}
	if _, ok := engineRefusal(errors.Join(listen.ErrRequestNotSent, listen.ErrRequestUncertain, listen.ErrFrameTooLarge)); ok {
		t.Fatal("an uncertain call is no request refusal")
	}
}

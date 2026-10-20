package host

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-kit/go/enginechannel"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
)

// TestChatService runs one chat@3 turn, Start then Observe to its end,
// through chat-engine@1 on a C++ engine built on the SDK: a prompt past
// inline_limit travels on the texts stream, and text, reasoning and a tool
// call come back as chat@3 events.
func TestChatService(t *testing.T) {
	ch := chatEngineChannel(t)
	ctx := t.Context()
	if _, err := ch.Ready(ctx); err != nil {
		t.Fatal(err)
	}
	long := strings.Repeat("x", 100000)
	content := wire.ChatContent{
		Messages: []wire.ChatMessage{
			{Role: wire.RoleSystem, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "be brief"}}},
			{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: long}}},
		},
		Tools: []wire.ChatTool{{Name: "look", Description: "looks", Parameters: `{"type":"object"}`}},
	}
	s := &ChatService{Context: ctx, Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64}, Server: "modelhost"}
	window, _ := s.GetHistoryWindow()
	request := wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "k", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content}
	var kept, released atomic.Int32
	held := s.Holding(func() func() { kept.Add(1); return func() { released.Add(1) } })
	admission, _ := held.Start(request)
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var events []wire.ChatEvent
	for page := (wire.ChatPage{}); !page.AtEnd; {
		page, _ = s.Observe(admission.Request, int64(len(events)), 256, 65536, 30000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe: %+v", page)
		}
		events = append(events, page.Events...)
	}
	if again, _ := held.Start(request); again.Request != admission.Request {
		t.Fatalf("a repeated Start answered %+v", again)
	}
	if kept.Load() != 1 || released.Load() != 1 {
		t.Fatalf("an ended turn kept its count %d times and released it %d", kept.Load(), released.Load())
	}
	other := request
	other.Content.Tools = nil
	if conflict, _ := held.Start(other); conflict.Outcome != wire.ChatStartOutcomeConflict {
		t.Fatalf("another body under the key answered %+v", conflict)
	}
	result := events[len(events)-1].End
	if result == nil || result.Outcome != wire.ChatResultOutcomeCompleted || *result.FinishReason != wire.FinishReasonToolCalls || *result.Usage.Input != 7 {
		t.Fatalf("%+v", result)
	}
	var text, reasoning, call string
	for i, e := range events {
		if e.Sequence != int64(i) {
			t.Fatalf("event %d has sequence %d", i, e.Sequence)
		}
		if e.Part != nil {
			switch e.Part.Kind {
			case wire.ChatPartKindText:
				text += e.Part.Text
			case wire.ChatPartKindReasoning:
				reasoning += e.Part.Text
			case wire.ChatPartKindToolCall:
				call = e.Part.CallID + " " + e.Part.Name + " " + e.Part.Arguments
			}
		}
	}
	if text != "café 100000" || reasoning != "thinking" || call != "c1 look {}" || events[len(events)-1].Kind != wire.ChatEventKindEnd {
		t.Fatalf("text %q reasoning %q call %q, %d events", text, reasoning, call, len(events))
	}
}

// chatEngineChannel builds the C++ chat engine on the SDK, starts it and
// answers its channel; the engine exits when the test ends.
func chatEngineChannel(t *testing.T) *enginechannel.Channel {
	t.Helper()
	cxx := os.Getenv("CXX")
	if cxx == "" {
		cxx, _ = exec.LookPath("g++")
	}
	if cxx == "" {
		t.Skip("C++ unavailable")
	}
	flat, err := filepath.Abs(privateInput(t, "../../.."))
	if err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(t.TempDir(), "chatengine")
	if runtime.GOOS == "windows" {
		program += ".exe"
	}
	args := []string{"-std=c++17", "-O1", "-Wall", "-Wextra", "-pthread", "-o", program, "testdata/chatengine/main.cpp"}
	if runtime.GOOS == "windows" {
		args = append(args, "-static")
	}
	for _, dir := range []string{"abstraction-provider-kit/cpp", "abstraction-identity/cpp", "abstraction-inference/cpp", "abstraction-storage/cpp", "abstraction-rights/cpp", "abstraction-provider-kit/go/modelbytes"} {
		args = append(args, "-I", filepath.Join(flat, dir))
	}
	if out, err := exec.Command(cxx, args...).CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	h, err := enginechannel.NewHandoff()
	if err != nil {
		t.Fatal(err)
	}
	p, err := engineproc.Start(engineproc.Spec{Program: program, Env: append(os.Environ(), h.Environment()...), Inherit: h.Inherit(), Files: h.Files(), Engine: "chat"})
	if herr := h.Handed(); err != nil || herr != nil {
		t.Fatal(err, herr)
	}
	ch := h.Channel(enginechannel.Options{})
	t.Cleanup(func() {
		//unchecked: the engine's exit is what the cleanup waits for
		_ = ch.Close()
		<-p.Exited()
	})
	return ch
}

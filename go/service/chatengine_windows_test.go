package service

import (
	"os"
	"strings"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	job "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// TestModelhostServesChatOnAnOAEnginePackage runs one chat@3 turn through
// modelhost on OA's packed llama.cpp chat engine (adopters/llamacpp,
// package/chat-engine.json): modelhost starts the oa-engine package on the
// first call, lends it the model file, and serves chat@3 on its
// chat-engine@1. OA_LLAMA_CHAT_PACKAGE names the packed package folder and
// OA_LLAMA_CHAT_MODEL a small instruct GGUF on this computer.
func TestModelhostServesChatOnAnOAEnginePackage(t *testing.T) {
	dir, model := os.Getenv("OA_LLAMA_CHAT_PACKAGE"), os.Getenv("OA_LLAMA_CHAT_MODEL")
	if dir == "" || model == "" {
		t.Skip("OA_LLAMA_CHAT_PACKAGE and OA_LLAMA_CHAT_MODEL name the packed chat engine and a model")
	}
	r := servePackage(t, dir, func(o *host.IPCEngineOptions) {
		o.Parts = map[string]host.PartSource{"weights": {Path: model}}
		o.Context = t.Context()
	})
	chat := wire.NewChatV3Client(r.client())
	window, err := chat.GetHistoryWindow()
	if err != nil || window.Window == nil {
		t.Fatalf("history window: %+v, %v", window, err)
	}
	admission, err := chat.Start(wire.RequestV3{
		Identity: job.RequestIdentity{Key: "k1", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1},
		Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser,
			Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "Say hello."}}}}},
	})
	if err != nil || admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("chat@3 Start through modelhost: %+v, %v", admission, err)
	}
	var text string
	var end *wire.ChatResult
	for cursor := int64(0); end == nil; {
		page, err := chat.Observe(admission.Request, cursor, 64, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("chat@3 Observe at %d: %+v, %v", cursor, page, err)
		}
		for _, ev := range page.Events {
			if ev.Part != nil && ev.Part.Kind == wire.ChatPartKindText {
				text += ev.Part.Text
			}
			if ev.End != nil {
				end = ev.End
			}
		}
		cursor = page.Next
	}
	if end.Outcome != wire.ChatResultOutcomeCompleted || strings.TrimSpace(text) == "" {
		t.Fatalf("end %+v, text %q", end, text)
	}
	t.Logf("answer %q", text)
}

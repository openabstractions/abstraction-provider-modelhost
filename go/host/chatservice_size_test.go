package host

import (
	"strings"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// TestChatServiceToolCallPastTheEngine refuses a tool call the engine's
// message record cannot carry: nothing is sent or kept counted, and the
// reason names the bound and is no context overflow.
func TestChatServiceToolCallPastTheEngine(t *testing.T) {
	s := &ChatService{Context: t.Context(), Server: "modelhost"}
	window, _ := s.GetHistoryWindow()
	held := s.Holding(func() func() { t.Error("a refused request was kept"); return func() {} })
	admission, err := held.Start(wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "k", HistoryEpoch: window.Window.HistoryEpoch},
		Content: wire.ChatContent{Guarantees: []wire.ChatGuarantee{}, Messages: []wire.ChatMessage{{Role: wire.RoleAssistant, Parts: []wire.ChatInputPart{
			{Kind: wire.PartKindToolCall, CallID: "c", Name: "write", Arguments: `{"text":"` + strings.Repeat("x", engineToolArguments) + `"}`}}}}}})
	if err != nil || admission.Outcome != wire.ChatStartOutcomeUnsupported || admission.Reason != "tool_call:too_large:32768" {
		t.Fatalf("%+v %v", admission, err)
	}
}

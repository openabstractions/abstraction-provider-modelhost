package host

import (
	"strings"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// TestChatEngineCarriesLargeToolCalls maps 300 tool calls, one of them past
// 32 KiB, onto generate's records: every call is one record of the calls
// stream, the large one names its length for the texts stream, and the
// message counts its own calls.
func TestChatEngineCarriesLargeToolCalls(t *testing.T) {
	parts := []wire.ChatInputPart{{Kind: wire.PartKindToolCall, CallID: "big", Name: "write", Arguments: `{"text":"` + strings.Repeat("x", engineToolArguments) + `"}`}}
	for range 299 {
		parts = append(parts, wire.ChatInputPart{Kind: wire.PartKindToolCall, CallID: "c", Name: "look", Arguments: "{}"})
	}
	p, err := ChatEngineTurn{Model: "m"}.plan(t.Context(), wire.ChatContentV4{Messages: []wire.ChatMessage{{Role: wire.RoleAssistant, Parts: parts}}})
	if err != nil {
		t.Fatal(err)
	}
	big := p.calls[0]
	if len(p.calls) != 300 || big.Arguments != "" || big.ArgumentsBytes == nil || int(*big.ArgumentsBytes) != len(parts[0].Arguments) ||
		*p.messages[0].CallCount != 300 || len(p.messages[0].ToolCalls) != 0 || p.calls[1].Arguments != "{}" {
		t.Fatalf("%d calls, first %+v, message %+v", len(p.calls), big, p.messages[0])
	}
}

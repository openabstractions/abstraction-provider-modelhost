package host

import (
	"context"
	"errors"
	"strings"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// TestChatServiceBoundsEngineText feeds an operation the text an engine
// writes, in its largest chunks: past chatRetainedBytes the operation ends
// and keeps no more.
func TestChatServiceBoundsEngineText(t *testing.T) {
	s := &ChatService{Context: t.Context()}
	s.init()
	op := &chatOp{id: "chat-1"}
	op.ctx, op.cancel = context.WithCancel(s.Context)
	chunk := strings.Repeat("x", 1<<20)
	var err error
	for i := 0; i < 64 && err == nil; i++ {
		err = s.push(op, wire.ChatEvent{Kind: wire.ChatEventKindPart, Part: &wire.ChatPart{Kind: wire.ChatPartKindText, Text: chunk}})
	}
	if !errors.Is(err, errChatBytes) || op.ctx.Err() == nil {
		t.Fatalf("push past the bound: %v, operation %v", err, op.ctx.Err())
	}
	if op.bytes > chatRetainedBytes {
		t.Fatalf("the operation keeps %d bytes, past %d", op.bytes, chatRetainedBytes)
	}
	if err := s.push(op, wire.ChatEvent{Kind: wire.ChatEventKindEnd, End: &wire.ChatResult{Outcome: wire.ChatResultOutcomeFailed}}); err != nil {
		t.Fatalf("the end event after the bound: %v", err)
	}
}

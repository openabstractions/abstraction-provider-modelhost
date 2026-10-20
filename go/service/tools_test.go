package service

import (
	"context"
	"runtime"
	"slices"
	"testing"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	acceptance "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
	router "github.com/openabstractions/abstraction-router/go"
)

// Architect ruling 2026-11-22 review, ruling 4: a tool-calling llama.cpp
// model behind modelhost states tools_required and tools_parallel, and
// tools_strict false, on its chat@3 description, and the runtime's router
// reads them. The runtime relays chat@3 to the leaf, which sends the
// engine (a stand-in answering as llama-server b10825 does) tool_choice
// "required" for a required choice, "required" over the one named tool for
// a named choice, and parallel_tool_calls; a strict tool is refused naming
// the feature before anything runs.
func TestChat3ToolFeaturesReachALlamaCppModel(t *testing.T) {
	if err := identity.CanEver(listen.Program); err != nil || runtime.GOOS != "windows" {
		t.Skip("native engine peer proof requires Windows")
	}
	program, principal := nativeTitleIdentity(t)
	account, err := principal.Account()
	if err != nil {
		t.Fatal(err)
	}
	endpoint := visionLeaf(t, buildFakeEngine(t), program)
	native, err := router.NewNative(declaration.ProviderName, endpoint, listen.ServerExpectation{Principal: principal, Program: program}, []string{"vision:4b"}, []string{router.ProfileChat})
	if err != nil {
		t.Fatal(err)
	}
	routes := router.New(native)
	if err := routes.SurveyContext(t.Context()); err != nil {
		t.Fatal(err)
	}
	caps := routes.AliasCapabilities(declaration.ProviderName, "vision:4b")
	stated := func(b *bool, want bool) bool { return b != nil && *b == want }
	if caps == nil || !stated(caps.ToolsRequired, true) || !stated(caps.ToolsParallel, true) || !stated(caps.ToolsStrict, false) {
		t.Fatalf("alias tool features %+v", caps)
	}
	mediator, err := inference.New(inference.Config{ChatLogicalOwner: "fixture-runtime-job-owner", Router: routes,
		Decide: func(context.Context, inference.Subject, string, string) (string, error) { return "permitted", nil },
		Apply: func(context.Context, inference.Subject, string, string, string) (map[string]string, string) {
			return nil, "not_permitted"
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mediator.Close() })
	subject := inference.Subject{Account: account, Program: program}
	ask := func(choice *wire.ChatToolChoice, parallel *bool, strict *bool) wire.ChatContent {
		tools := []wire.ChatTool{
			{Name: "lookup", Description: "Look a word up.", Parameters: `{"type":"object","properties":{}}`, Strict: strict},
			{Name: "search", Description: "Search the files.", Parameters: `{"type":"object","properties":{}}`},
		}
		return wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "Find the word."}}}},
			Tools: tools, Options: &wire.ChatOptions{MaxOutput: 512, ToolChoice: choice, ParallelTools: parallel}, Guarantees: []wire.ChatGuarantee{wire.ChatGuaranteeLocalOnly}}
	}
	yes, no := true, false
	required := &wire.ChatToolChoice{Kind: wire.ChatToolChoiceKindRequired}
	cases := []struct {
		key      string
		choice   *wire.ChatToolChoice
		parallel *bool
		calls    []string
	}{
		{"required", required, &no, []string{"lookup"}},
		{"named", &wire.ChatToolChoice{Kind: wire.ChatToolChoiceKindNamed, Name: "search"}, nil, []string{"search"}},
		{"parallel", required, &yes, []string{"lookup", "search"}},
	}
	for _, c := range cases {
		turn := runChat3Turn(t, mediator, subject, c.key, ask(c.choice, c.parallel, nil))
		if turn.end.Outcome != wire.ChatResultOutcomeCompleted || turn.end.FinishReason == nil || *turn.end.FinishReason != wire.FinishReasonToolCalls ||
			!slices.Equal(turn.calls, c.calls) {
			t.Fatalf("%s: %s/%s calls %v text %q", c.key, turn.end.Outcome, turn.end.Cause, turn.calls, turn.text)
		}
	}

	window := mediator.GetChatHistoryWindow(subject)
	refused := mediator.StartV3(context.Background(), subject, wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "strict", HistoryEpoch: window.Window.HistoryEpoch},
		Target: wire.ChatTarget{Model: "vision:4b"}, Content: ask(required, nil, &yes)})
	if refused.Outcome != wire.ChatStartOutcomeUnsupported || refused.Reason != "feature:strict-tools" {
		t.Fatalf("strict tool: %+v", refused)
	}
}

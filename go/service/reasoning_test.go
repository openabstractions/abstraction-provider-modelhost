package service

import (
	"context"
	"runtime"
	"strings"
	"testing"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	acceptance "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
	router "github.com/openabstractions/abstraction-router/go"
)

// chat3Turn is one chat@3 answer as a caller observes it: its reasoning,
// its text, the names of the tools it called in order, and its end.
type chat3Turn struct {
	reasoning, text string
	calls           []string
	end             *wire.ChatResult
}

func runChat3Turn(t *testing.T, mediator *inference.Provider, subject inference.Subject, key string, content wire.ChatContent) chat3Turn {
	t.Helper()
	window := mediator.GetChatHistoryWindow(subject)
	request := wire.RequestV3{Identity: acceptance.RequestIdentity{Key: key, HistoryEpoch: window.Window.HistoryEpoch}, Target: wire.ChatTarget{Model: "vision:4b"}, Content: content}
	a := mediator.StartV3(context.Background(), subject, request)
	if a.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("%s: admission %+v", key, a)
	}
	var turn chat3Turn
	var reasoning, text strings.Builder
	// The turn waits as long as the caller's own deadline, go test's
	// -timeout; a loaded host slows the engine and never fails the turn.
	ctx := t.Context()
	for cursor := int64(0); turn.end == nil && ctx.Err() == nil; {
		page := mediator.ObserveV3(ctx, subject, a.Request, cursor, 256, 65536, 1000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("%s: observe %+v", key, page)
		}
		for _, event := range page.Events {
			if p := event.Part; p != nil {
				switch p.Kind {
				case wire.ChatPartKindReasoning:
					reasoning.WriteString(p.Text)
				case wire.ChatPartKindText:
					text.WriteString(p.Text)
				case wire.ChatPartKindToolCall:
					if p.Name != "" {
						turn.calls = append(turn.calls, p.Name)
					}
				}
			}
			if event.End != nil {
				turn.end = event.End
			}
		}
		cursor = page.Next
	}
	if turn.end == nil {
		t.Fatalf("%s: no terminal", key)
	}
	turn.reasoning, turn.text = reasoning.String(), text.String()
	return turn
}

// reasoningMediator is the runtime's chat@3 service over a modelhost leaf
// that serves the stand-in thinking engine as vision:4b.
func reasoningMediator(t *testing.T) (*inference.Provider, inference.Subject) {
	t.Helper()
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
	return mediator, inference.Subject{Account: account, Program: program}
}

// thinkingQuestion is a question the stand-in engine thinks about at its own
// depth, 5000 tokens, when no request turns thinking off.
func thinkingQuestion(maxOutput int64, reasoning *wire.ChatReasoning) wire.ChatContent {
	return wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "FAKE_THINK What is the capital of France?"}}}},
		Options: &wire.ChatOptions{MaxOutput: maxOutput, Reasoning: reasoning}, Guarantees: []wire.ChatGuarantee{wire.ChatGuaranteeLocalOnly}}
}

// A request that names no level reaches the engine with no reasoning
// parameter, no budget and no closing message: the model thinks at its own
// depth, past 4,096 tokens, and answers. The answer reports level on and no
// effort, as chat@3 publishes no effort word for on.
func TestNoLevelNamedSendsNoBudget(t *testing.T) {
	mediator, subject := reasoningMediator(t)
	turn := runChat3Turn(t, mediator, subject, "no-level", thinkingQuestion(0, nil))
	if turn.end.Outcome != wire.ChatResultOutcomeCompleted || turn.text != "Paris" {
		t.Fatalf("no level: %s/%s text %q", turn.end.Outcome, turn.end.Cause, turn.text)
	}
	if thought := strings.Count(turn.reasoning, "think "); thought != 5000 || strings.TrimSpace(strings.ReplaceAll(turn.reasoning, "think ", "")) != "" {
		t.Fatalf("no level thought %d tokens, reasoning beyond them %q", thought, strings.ReplaceAll(turn.reasoning, "think ", ""))
	}
	if a := turn.end.ReasoningApplied; a == nil || a.Level == nil || *a.Level != wire.ChatReasoningLevelOn || a.Effort != nil {
		t.Fatalf("no level applied %+v", turn.end.ReasoningApplied)
	}
}

// The caller's output limit is the caller's. A reply that reaches it while
// it thinks completes with finish_reason length, its reasoning and usage,
// and no text; it is not asked again without thinking.
func TestThinkingThatReachesTheLimitCompletesWithLength(t *testing.T) {
	mediator, subject := reasoningMediator(t)
	turn := runChat3Turn(t, mediator, subject, "limit", thinkingQuestion(1000, nil))
	if turn.end.Outcome != wire.ChatResultOutcomeCompleted || turn.end.FinishReason == nil || *turn.end.FinishReason != wire.FinishReasonLength {
		t.Fatalf("limit: %s/%s finish %v", turn.end.Outcome, turn.end.Cause, turn.end.FinishReason)
	}
	if thought := strings.Count(turn.reasoning, "think "); thought != 1000 || turn.text != "" {
		t.Fatalf("limit thought %d tokens, text %q", thought, turn.text)
	}
	if u := turn.end.Usage.Output; u == nil || *u != 1000 {
		t.Fatalf("limit usage %+v", turn.end.Usage)
	}
}

// A thinking llama.cpp model behind modelhost has a switch: none answers
// with no reasoning; a level word thinks at the model's own depth,
// approximated; a named budget goes on as named. The runtime relays
// chat@3 to the leaf, the leaf maps the option onto
// chat_template_kwargs.enable_thinking and reasoning_budget_tokens, and
// reasoning_applied reports what ran. A required native extension the model
// takes is admitted and sent, and one it does not take refuses naming it.
func TestChat3ReasoningEffortReachesALlamaCppModel(t *testing.T) {
	mediator, subject := reasoningMediator(t)
	ask := func(reasoning *wire.ChatReasoning) wire.ChatContent {
		return wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "What is the capital of France?"}}}},
			Options: &wire.ChatOptions{MaxOutput: 8192, Reasoning: reasoning}, Guarantees: []wire.ChatGuarantee{wire.ChatGuaranteeLocalOnly}}
	}

	none := runChat3Turn(t, mediator, subject, "effort-none", ask(&wire.ChatReasoning{Effort: wire.ChatReasoningEffortNone}))
	if none.end.Outcome != wire.ChatResultOutcomeCompleted || none.text != "Paris" || none.reasoning != "" {
		t.Fatalf("none: %s/%s text %q reasoning %q", none.end.Outcome, none.end.Cause, none.text, none.reasoning)
	}
	if a := none.end.ReasoningApplied; a == nil || a.Effort == nil || *a.Effort != wire.ChatReasoningEffortNone || a.Support != wire.ChatReasoningSupportApplied {
		t.Fatalf("none applied %+v", none.end.ReasoningApplied)
	}

	for _, tc := range []struct {
		effort  wire.ChatReasoningEffort
		support wire.ChatReasoningSupport
	}{{wire.ChatReasoningEffortMedium, wire.ChatReasoningSupportApproximated}, {wire.ChatReasoningEffortLow, wire.ChatReasoningSupportApproximated}} {
		turn := runChat3Turn(t, mediator, subject, "effort-"+tc.effort.String(), ask(&wire.ChatReasoning{Effort: tc.effort}))
		if turn.end.Outcome != wire.ChatResultOutcomeCompleted || turn.text != "Paris" || strings.Count(turn.reasoning, "think ") != 5000 {
			t.Fatalf("%s: %s/%s text %q thought %d", tc.effort, turn.end.Outcome, turn.end.Cause, turn.text, strings.Count(turn.reasoning, "think "))
		}
		if a := turn.end.ReasoningApplied; a == nil || a.Effort == nil || *a.Effort != tc.effort || a.Level == nil || string(*a.Level) != tc.effort.String() || a.Support != tc.support || a.Budget != nil {
			t.Fatalf("%s applied %+v", tc.effort, turn.end.ReasoningApplied)
		}
	}

	budget := int64(64)
	capped := runChat3Turn(t, mediator, subject, "effort-budget", ask(&wire.ChatReasoning{Effort: wire.ChatReasoningEffortMedium, Budget: &budget}))
	if thought := strings.Count(capped.reasoning, "think "); thought != 64 || capped.text != "Paris" {
		t.Fatalf("budget: thought %d tokens, text %q", thought, capped.text)
	}
	if a := capped.end.ReasoningApplied; a == nil || a.Budget == nil || *a.Budget != 64 || a.BudgetSupport == nil || *a.BudgetSupport != wire.ChatReasoningSupportApplied {
		t.Fatalf("budget applied %+v", capped.end.ReasoningApplied)
	}

	// The model's own switch is a native extension: required, it is
	// admitted and wins over the standard effort, which reads overridden.
	native3 := ask(&wire.ChatReasoning{Effort: wire.ChatReasoningEffortHigh})
	native3.Extensions = map[string]string{router.ExtensionLlamaCppEnableThinking: "false"}
	native3.RequiredExtensions = []string{router.ExtensionLlamaCppEnableThinking}
	off := runChat3Turn(t, mediator, subject, "native-off", native3)
	if off.end.Outcome != wire.ChatResultOutcomeCompleted || off.reasoning != "" {
		t.Fatalf("native off: %s/%s reasoning %q", off.end.Outcome, off.end.Cause, off.reasoning)
	}
	if a := off.end.ReasoningApplied; a == nil || a.Support != wire.ChatReasoningSupportOverridden {
		t.Fatalf("native off applied %+v", off.end.ReasoningApplied)
	}

	// An extension the model does not take: dropped and reported when
	// optional, refused naming it when required.
	foreign := ask(nil)
	foreign.Extensions = map[string]string{"acme/speed": "fast"}
	dropped := runChat3Turn(t, mediator, subject, "foreign-optional", foreign)
	if dropped.end.Outcome != wire.ChatResultOutcomeCompleted || len(dropped.end.DroppedExtensions) != 1 || dropped.end.DroppedExtensions[0] != "acme/speed" {
		t.Fatalf("optional foreign extension: %s/%s dropped %v", dropped.end.Outcome, dropped.end.Cause, dropped.end.DroppedExtensions)
	}
	foreign.RequiredExtensions = []string{"acme/speed"}
	window := mediator.GetChatHistoryWindow(subject)
	refused := mediator.StartV3(context.Background(), subject, wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "foreign-required", HistoryEpoch: window.Window.HistoryEpoch},
		Target: wire.ChatTarget{Model: "vision:4b"}, Content: foreign})
	if refused.Outcome != wire.ChatStartOutcomeUnsupported || refused.Reason != "extension:acme/speed" {
		t.Fatalf("required foreign extension: %+v", refused)
	}
}

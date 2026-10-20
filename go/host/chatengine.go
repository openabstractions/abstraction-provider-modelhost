package host

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine/base"
	"github.com/openabstractions/abstraction-provider-kit/go/enginechannel"
)

// ChatEngineTurn maps one chat@3 turn onto an engine serving chat-engine@1:
// the request becomes a Generate, its messages a record stream and
// its texts a byte stream, and the engine's text, reasoning and tool calls
// become chat@3 events.
type ChatEngineTurn struct {
	Client engine.ChatEngineClient
	// Model is the loaded model's name in the engine.
	Model string
	// MaxTokens is the output cap when the request sets none.
	MaxTokens int32
	// Cache is the conversation's prompt-cache key and the caller's salt;
	// nil uses none.
	Cache *engine.CacheKey
	// Media reads an image part's bytes by its content digest.
	Media func(digest string) ([]byte, error)
	// Proof is the launch's loans' proof: a turn that begins while it is
	// pending holds its end until it settles. Nil holds
	// nothing.
	Proof *loanEnded
}

// ErrChatEngineUnsupported is a chat@3 request chat-engine@1 cannot carry;
// nothing reached the engine.
var ErrChatEngineUnsupported = errors.New("modelhost: the chat engine cannot carry this request")

// errToolCallTooLarge is a request with a tool call whose arguments outgrow
// one record of the engine's messages stream. A shorter conversation keeps the
// call, so it is never a context overflow.
var errToolCallTooLarge = fmt.Errorf("%w: tool call arguments past %d KiB", ErrChatEngineUnsupported, engineToolArguments>>10)

// toolCallTooLarge is the reason of a chat@3 Start refused with it.
var toolCallTooLarge = fmt.Sprintf("tool_call:too_large:%d", engineToolArguments)

// The bounds of engine-types.thrift on what one Generate record and one
// Message record carry.
const (
	engineTools         = 128
	engineToolCalls     = 16
	engineToolArguments = 32 << 10
	engineCallID        = 128
)

// Run sends content to the engine and hands each chat@3 event to emit in
// sequence, the end event last, and answers the terminal result. An error
// is ErrChatEngineUnsupported before any event.
func (t ChatEngineTurn) Run(ctx context.Context, content wire.ChatContent, emit func(wire.ChatEvent) error) (wire.ChatResult, error) {
	g, messages, texts, media, err := t.request(content)
	if err != nil {
		return wire.ChatResult{}, err
	}
	// A turn that begins while proof is pending read the unproven part.
	pending := t.Proof.pending()
	out := &chatEvents{emit: emit, blocks: map[wire.ChatPartKind]int64{}}
	text := &partWriter{events: out, kind: wire.ChatPartKindText}
	reasoning := &partWriter{events: out, kind: wire.ChatPartKindReasoning}
	done, err := t.Client.Generate(ctx, g, messages, bytes.NewReader(texts), media, text, reasoning, nil)
	result := wire.ChatResult{Outcome: wire.ChatResultOutcomeCompleted}
	// The turn's tool calls and end wait for the proof of the parts it
	// read; a failed proof ends it failed, whatever the engine answered,
	// and no tool call reaches the caller.
	// A caller who left meanwhile settles at once with its context's error,
	// which ends the turn cancelled.
	if pending {
		if settled := t.Proof.settle(ctx); errors.Is(settled, errProofFailed) {
			err = errProofFailed
		} else if settled != nil {
			err = settled
		}
	}
	var ended *enginechannel.Ended
	switch {
	case errors.Is(err, errProofFailed):
		result.Outcome, result.Cause = wire.ChatResultOutcomeFailed, ProofFailed
	case err == nil:
		for _, call := range done.ToolCalls {
			block := out.next
			out.next++
			out.send(wire.ChatEvent{Kind: wire.ChatEventKindPart, Part: &wire.ChatPart{Block: block, Kind: wire.ChatPartKindToolCall, CallID: call.ID, Name: call.Name, Arguments: call.Arguments}})
			out.open = append(out.open, block)
		}
		finish := map[engine.Finish]wire.FinishReason{engine.FinishStop: wire.FinishReasonStop, engine.FinishLength: wire.FinishReasonLength, engine.FinishToolCalls: wire.FinishReasonToolCalls}[done.Finish]
		if finish == "" {
			finish = wire.FinishReasonOther
		}
		result.FinishReason = &finish
		input, output, cached := done.Usage.PromptTokens, done.Usage.CompletionTokens, done.CachedTokens
		result.Usage = wire.ChatUsage{Input: &input, Output: &output, CacheRead: &cached}
	case errors.As(err, &ended) && ended.Reason == base.DoneReasonCancelled, ctx.Err() != nil:
		result.Outcome, result.Cause = wire.ChatResultOutcomeCancelled, "cancelled"
	case errors.As(err, &ended):
		result.Outcome, result.Cause = wire.ChatResultOutcomeFailed, ended.Detail
	default:
		result.Outcome, result.Cause = wire.ChatResultOutcomeFailed, enginechannel.CleanDetail(err.Error())
	}
	text.flush()
	reasoning.flush()
	for _, block := range out.open {
		out.send(wire.ChatEvent{Kind: wire.ChatEventKindBlockEnd, BlockEnd: &wire.ChatBlockEnd{Block: block}})
	}
	if result.Outcome == wire.ChatResultOutcomeCompleted {
		usage := result.Usage
		out.send(wire.ChatEvent{Kind: wire.ChatEventKindUsage, Usage: &usage})
	}
	end := result
	out.send(wire.ChatEvent{Kind: wire.ChatEventKindEnd, End: &end})
	return result, out.err
}

// request maps content to generate's values: the record, the messages, the
// texts stream's bytes and the media views.
func (t ChatEngineTurn) request(content wire.ChatContent) (*engine.Generate, []*engine.Message, []byte, [][]byte, error) {
	refuse := func(format string, a ...any) (*engine.Generate, []*engine.Message, []byte, [][]byte, error) {
		return nil, nil, nil, nil, fmt.Errorf("%w: "+format, append([]any{ErrChatEngineUnsupported}, a...)...)
	}
	g := &engine.Generate{Model: t.Model, MaxTokens: t.MaxTokens, Cache: t.Cache}
	var texts bytes.Buffer
	if o := content.Options; o != nil {
		if o.MaxOutput > 0 {
			g.MaxTokens = int32(min(o.MaxOutput, math.MaxInt32))
		}
		if o.Temperature != nil {
			milli := int32(min(max(o.Temperature.Milli, 0), 100000))
			g.Sampling = &engine.Sampling{TemperatureMilli: &milli}
		}
		for _, stop := range o.Stop {
			if stop == "" || len(stop) > 256 {
				return refuse("a stop sequence of %d bytes", len(stop))
			}
			g.Stop = append(g.Stop, stop)
		}
		if o.JSONSchema != "" {
			if len(o.JSONSchema) > 65536 {
				return refuse("a JSON Schema of %d bytes", len(o.JSONSchema))
			}
			g.Grammar = &engine.Grammar{Kind: engine.GrammarKindJSONSchema, Text: o.JSONSchema}
		}
	}
	if o := content.Options; o == nil || o.ToolChoice == nil || o.ToolChoice.Kind != wire.ChatToolChoiceKindNone {
		if len(content.Tools) > engineTools {
			return refuse("%d tools", len(content.Tools))
		}
		for _, tool := range content.Tools {
			g.Tools = append(g.Tools, engine.Tool{Name: tool.Name, DescriptionBytes: int32(len(tool.Description)), ParametersBytes: int32(len(tool.Parameters))})
			texts.WriteString(tool.Description)
			texts.WriteString(tool.Parameters)
		}
	}
	roles := map[wire.Role]engine.Role{wire.RoleSystem: engine.RoleSystem, wire.RoleUser: engine.RoleUser, wire.RoleAssistant: engine.RoleAssistant, wire.RoleTool: engine.RoleTool}
	var messages []*engine.Message
	var media [][]byte
	for _, m := range content.Messages {
		msg := &engine.Message{Role: roles[m.Role]}
		var text strings.Builder
		for _, p := range m.Parts {
			switch p.Kind {
			case wire.PartKindText:
				text.WriteString(p.Text)
			case wire.PartKindToolResult:
				if len(p.CallID) > engineCallID {
					return refuse("a tool call id of %d bytes", len(p.CallID))
				}
				msg.ToolCallID = p.CallID
				text.WriteString(p.Text)
			case wire.PartKindToolCall:
				if len(p.CallID) > engineCallID {
					return refuse("a tool call id of %d bytes", len(p.CallID))
				}
				if len(p.Arguments) > engineToolArguments {
					return nil, nil, nil, nil, errToolCallTooLarge
				}
				if len(msg.ToolCalls) == engineToolCalls {
					return refuse("a message with more than %d tool calls", engineToolCalls)
				}
				msg.ToolCalls = append(msg.ToolCalls, engine.ToolCall{ID: p.CallID, Name: p.Name, Arguments: p.Arguments})
			case wire.PartKindImage:
				if len(media) == 64 || t.Media == nil {
					return refuse("more than 64 images, or no image reader")
				}
				b, err := t.Media(p.Digest)
				if err != nil {
					return nil, nil, nil, nil, err
				}
				msg.Media = append(msg.Media, engine.Media{Kind: engine.MediaKindImage, Format: strings.TrimPrefix(p.MediaType, "image/"), View: int32(len(media))})
				media = append(media, b)
			}
		}
		msg.TextBytes = int32(text.Len())
		texts.WriteString(text.String())
		messages = append(messages, msg)
	}
	return g, messages, texts.Bytes(), media, nil
}

// chatEvents numbers chat@3 events and their blocks.
type chatEvents struct {
	emit   func(wire.ChatEvent) error
	seq    int64
	next   int64
	blocks map[wire.ChatPartKind]int64
	open   []int64
	err    error
}

func (e *chatEvents) send(ev wire.ChatEvent) {
	if e.err != nil {
		return
	}
	ev.Sequence = e.seq
	e.seq++
	e.err = e.emit(ev)
}

// partWriter turns an output stream's flushes into chat@3 parts of one
// block, holding back a character split across flushes.
type partWriter struct {
	events *chatEvents
	kind   wire.ChatPartKind
	held   []byte
}

func (w *partWriter) Write(p []byte) (int, error) {
	b := append(w.held, p...)
	cut := len(b)
	for i := len(b) - 1; i >= 0 && i >= len(b)-utf8.UTFMax; i-- {
		if utf8.RuneStart(b[i]) {
			if !utf8.FullRune(b[i:]) {
				cut = i
			}
			break
		}
	}
	w.held = append([]byte(nil), b[cut:]...)
	w.part(b[:cut])
	return len(p), w.events.err
}

func (w *partWriter) flush() {
	w.part(w.held)
	w.held = nil
}

func (w *partWriter) part(b []byte) {
	if len(b) == 0 {
		return
	}
	block, ok := w.events.blocks[w.kind]
	if !ok {
		block = w.events.next
		w.events.next++
		w.events.blocks[w.kind] = block
		w.events.open = append(w.events.open, block)
	}
	w.events.send(wire.ChatEvent{Kind: wire.ChatEventKindPart, Part: &wire.ChatPart{Block: block, Kind: w.kind, Text: strings.ToValidUTF8(string(b), "\uFFFD")}})
}

package host

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-identity/go/budget"
	"github.com/openabstractions/abstraction-inference/go/chatlists"
	storageclient "github.com/openabstractions/abstraction-storage/go/client"
	"io"
	"math"
	"slices"
	"strings"
	"time"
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
	// Stored opens a stored message list or part text by its digest, as
	// the runtime's relay of this request allows; nil reads none.
	Stored func(ctx context.Context, digest string) (io.ReadCloser, error)
	// Reads is the calls in flight the turn's stored reads share with the
	// process's other turns; nil uses the content channel's own limit.
	Reads *ContentBudget
	// Counts keeps what planning a stored list learned, by its digest; nil
	// keeps nothing and plans each list from its bytes.
	Counts *ListCounts
	// Waiting receives one line when a stored list has waited a second for a
	// free store handle; the wait itself lasts as long as the turn's
	// context, which ends when its caller stops observing.
	Waiting func(digest string, waited time.Duration)
}

// joinReads counts the turn in on its read budget until leave.
func (t ChatEngineTurn) joinReads(ctx context.Context) (context.Context, *turnSlots, func()) {
	b := t.Reads
	if b == nil {
		b = contentReads
	}
	return b.join(ctx)
}

// ErrChatEngineUnsupported is a chat@3 request chat-engine@1 cannot carry;
// nothing reached the engine.
var ErrChatEngineUnsupported = errors.New("modelhost: the chat engine cannot carry this request")

// errStoreLacksContent is what Stored answers for content the store lacks or
// cannot unseal.
var errStoreLacksContent = errors.New("modelhost: the store lacks this content")

// errStoredUnavailable is a request whose stored content the turn cannot
// read; errStoredUnknown one whose content is missing or changed.
var (
	errStoredUnavailable = errors.New("modelhost: stored chat content is unavailable")
	errStoredUnknown     = errors.New("modelhost: stored chat content is unknown")
)

// The bounds of engine-types.thrift on what one Generate record and one
// Message record carry. A call's arguments past engineToolArguments travel
// on the texts stream, and calls travel one record each.
const (
	engineTools         = 128
	engineViews         = 256
	engineToolArguments = 32 << 10
	engineCallID        = 128
	engineLength        = math.MaxInt32
)

// Run sends content to the engine and hands each chat@3 event to emit in
// sequence, the end event last, and answers the terminal result. An error
// is ErrChatEngineUnsupported before any event.
func (t ChatEngineTurn) Run(ctx context.Context, content wire.ChatContentV4, emit func(wire.ChatEvent) error) (wire.ChatResult, error) {
	plan, err := t.plan(ctx, content)
	if err != nil {
		return wire.ChatResult{}, err
	}
	// A turn that begins while proof is pending read the unproven part.
	pending := t.Proof.pending()
	texts := plan.texts(ctx, t, content)
	//unchecked: closing the read end only stops the writer
	defer texts.Close()
	out := &chatEvents{emit: emit, blocks: map[wire.ChatPartKind]int64{}}
	text := &partWriter{events: out, kind: wire.ChatPartKindText}
	reasoning := &partWriter{events: out, kind: wire.ChatPartKindReasoning}
	var generated []*engine.ToolCall
	var arguments bytes.Buffer
	done, err := t.Client.Generate(ctx, plan.g, pull(plan.messages), texts, plan.media, text, reasoning, &arguments, pull(plan.calls), func(c *engine.ToolCall) error {
		generated = append(generated, c)
		return nil
	}, nil)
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
		// An engine package from before the tool_calls stream lists its calls.
		if len(generated) == 0 {
			for i := range done.ToolCalls {
				generated = append(generated, &done.ToolCalls[i])
			}
		}
		for _, call := range generated {
			args := call.Arguments
			if call.ArgumentsBytes != nil {
				args = string(arguments.Next(int(*call.ArgumentsBytes)))
			}
			block := out.next
			out.next++
			out.send(wire.ChatEvent{Kind: wire.ChatEventKindPart, Part: &wire.ChatPart{Block: block, Kind: wire.ChatPartKindToolCall, CallID: call.ID, Name: call.Name, Arguments: args}})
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
	case errors.Is(err, errStoredUnknown):
		result.Outcome, result.Cause = wire.ChatResultOutcomeFailed, "content:unknown"
	case errors.Is(err, enginechannel.ErrNotReading):
		// The engine stopped reading and was stopped; the next
		// turn loads the model again.
		result.Outcome, result.Cause = wire.ChatResultOutcomeFailed, "engine:not_reading"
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

// turnPlan is generate's records for one turn: the request, one Message
// record per message, one ToolCall record per call of the history, and the
// media views. Text stays where it is, inline in the request or stored, until
// the texts stream writes it.
type turnPlan struct {
	g        *engine.Generate
	messages []*engine.Message
	calls    []*engine.ToolCall
	media    [][]byte
}

// plan maps content to generate's records. It reads each stored list and
// part once, one list or read step at a time, to count their bytes and
// check their digests.
func (t ChatEngineTurn) plan(ctx context.Context, content wire.ChatContentV4) (*turnPlan, error) {
	ctx, _, leave := t.joinReads(ctx)
	defer leave()
	g, err := t.request(content)
	if err != nil {
		return nil, err
	}
	return t.planMessages(ctx, content, g)
}

// check answers what Start must know before it accepts a turn: the request
// maps to generate's records, and the store holds each stored list and part
// the content names. It opens each one and reads its first step only; the
// turn reads them whole and checks their digests.
func (t ChatEngineTurn) check(ctx context.Context, content wire.ChatContentV4) error {
	if _, err := t.request(content); err != nil {
		return err
	}
	ctx, slots, leave := t.joinReads(ctx)
	defer leave()
	// Each list's first step is all check reads: one call at a time.
	slots.one = true
	held := func(digest string) error {
		r, err := t.open(ctx, digest)
		if err != nil {
			return err
		}
		//unchecked: a read-only stream closed after its first step
		defer r.Close()
		var first [1]byte
		_, err = io.ReadFull(r, first[:])
		switch {
		case errors.Is(err, errStoreLacksContent):
			return errStoredUnknown
		case err != nil:
			return fmt.Errorf("%w: %v", errStoredUnavailable, err)
		}
		return nil
	}
	for _, digest := range content.MessageLists {
		if err := held(digest); err != nil {
			return err
		}
	}
	for _, m := range content.Messages {
		for _, part := range m.Parts {
			if part.Digest != "" && part.Kind != wire.PartKindImage {
				if err := held(part.Digest); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// request maps content's options and tools to generate's request record.
func (t ChatEngineTurn) request(content wire.ChatContentV4) (*engine.Generate, error) {
	refuse := func(format string, a ...any) (*engine.Generate, error) {
		return nil, fmt.Errorf("%w: "+format, append([]any{ErrChatEngineUnsupported}, a...)...)
	}
	g := &engine.Generate{Model: t.Model, MaxTokens: t.MaxTokens, Cache: t.Cache}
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
	if toolsOffered(content) {
		if len(content.Tools) > engineTools {
			return refuse("%d tools", len(content.Tools))
		}
		for _, tool := range content.Tools {
			if len(tool.Description) > engineLength || len(tool.Parameters) > engineLength {
				return refuse("a tool past 2 GiB")
			}
			g.Tools = append(g.Tools, engine.Tool{Name: tool.Name, DescriptionBytes: int32(len(tool.Description)), ParametersBytes: int32(len(tool.Parameters))})
		}
	}
	return g, nil
}

// planMessages maps content's messages to generate's records. It reads each
// stored list and part once to count their bytes and check their digests,
// and takes a list's records from t.Counts when an earlier turn planned it.
// The parts of a list taken from t.Counts are not read here: one missing
// now is found when the texts are written.
func (t ChatEngineTurn) planMessages(ctx context.Context, content wire.ChatContentV4, g *engine.Generate) (*turnPlan, error) {
	roles := map[wire.Role]engine.Role{wire.RoleSystem: engine.RoleSystem, wire.RoleUser: engine.RoleUser, wire.RoleAssistant: engine.RoleAssistant, wire.RoleTool: engine.RoleTool}
	p := &turnPlan{g: g}
	var mark planMark
	planned := map[string]*listCount{}
	hooks := &listHooks{
		known: func(digest string) bool {
			c, ok := t.Counts.Get(digest)
			if !ok {
				return false
			}
			planned[digest] = c
			return true
		},
		use: func(digest string) {
			c := planned[digest]
			p.messages = append(p.messages, c.messages...)
			p.calls = append(p.calls, c.calls...)
		},
		start: func(string) { mark = planMark{len(p.messages), len(p.calls), len(p.media)} },
		done: func(digest string) {
			if len(p.media) == mark.media {
				c := &listCount{messages: slices.Clone(p.messages[mark.messages:]), calls: slices.Clone(p.calls[mark.calls:])}
				t.Counts.Put(digest, c, c.size())
			}
		},
	}
	var msg *engine.Message
	var text int64
	var calls int32
	err := t.eachMessage(ctx, content, hooks, func(m *wire.ChatMessage, more bool) error {
		if msg == nil {
			msg, text, calls = &engine.Message{Role: roles[m.Role]}, 0, 0
		}
		for _, part := range m.Parts {
			switch part.Kind {
			case wire.PartKindText, wire.PartKindToolResult:
				if len(part.CallID) > engineCallID {
					return fmt.Errorf("%w: a tool call id of %d bytes", ErrChatEngineUnsupported, len(part.CallID))
				}
				if part.Kind == wire.PartKindToolResult {
					msg.ToolCallID = part.CallID
				}
				n, err := t.partLength(ctx, part.Text, part.Digest)
				if err != nil {
					return err
				}
				text += n
			case wire.PartKindToolCall:
				if len(part.CallID) > engineCallID {
					return fmt.Errorf("%w: a tool call id of %d bytes", ErrChatEngineUnsupported, len(part.CallID))
				}
				call := &engine.ToolCall{ID: part.CallID, Name: part.Name}
				if part.Digest == "" && len(part.Arguments) <= engineToolArguments {
					call.Arguments = part.Arguments
				} else {
					n, err := t.partLength(ctx, part.Arguments, part.Digest)
					if err != nil {
						return err
					}
					if n > engineLength {
						return fmt.Errorf("%w: tool call arguments past 2 GiB", ErrChatEngineUnsupported)
					}
					size := int32(n)
					call.ArgumentsBytes = &size
				}
				p.calls = append(p.calls, call)
				calls++
			case wire.PartKindImage:
				if len(p.media) == engineViews || t.Media == nil {
					return fmt.Errorf("%w: more than %d images, or no image reader", ErrChatEngineUnsupported, engineViews)
				}
				b, err := t.Media(part.Digest)
				if err != nil {
					return err
				}
				msg.Media = append(msg.Media, engine.Media{Kind: engine.MediaKindImage, Format: strings.TrimPrefix(part.MediaType, "image/"), View: int32(len(p.media))})
				p.media = append(p.media, b)
			}
		}
		if text > engineLength {
			return fmt.Errorf("%w: a message past 2 GiB", ErrChatEngineUnsupported)
		}
		if more {
			return nil
		}
		msg.TextBytes = int32(text)
		if calls > 0 {
			count := calls
			msg.CallCount = &count
		}
		p.messages = append(p.messages, msg)
		msg = nil
		return nil
	})
	if err != nil {
		return nil, err
	}
	return p, nil
}

func toolsOffered(content wire.ChatContentV4) bool {
	o := content.Options
	return o == nil || o.ToolChoice == nil || o.ToolChoice.Kind != wire.ChatToolChoiceKindNone
}

// texts is the texts stream: the tools' descriptions and parameters, then
// each message's text and the arguments of its calls that set
// arguments_bytes, written as the engine reads, one read step at a time.
// Stored content is read again and checked against its digest as it is
// written; a change ends the stream with errStoredUnknown.
func (p *turnPlan) texts(ctx context.Context, t ChatEngineTurn, content wire.ChatContentV4) io.ReadCloser {
	r, w := io.Pipe()
	go func() {
		w.CloseWithError(p.writeTexts(ctx, t, content, w))
	}()
	return r
}

func (p *turnPlan) writeTexts(ctx context.Context, t ChatEngineTurn, content wire.ChatContentV4, w io.Writer) error {
	ctx, _, leave := t.joinReads(ctx)
	defer leave()
	if toolsOffered(content) {
		for _, tool := range content.Tools {
			if _, err := io.WriteString(w, tool.Description); err != nil {
				return err
			}
			if _, err := io.WriteString(w, tool.Parameters); err != nil {
				return err
			}
		}
	}
	// A message's call arguments follow all its text, so the arguments of a
	// message handed in pieces wait for its last piece.
	var calls []wire.ChatInputPart
	return t.eachMessage(ctx, content, nil, func(m *wire.ChatMessage, more bool) error {
		for _, part := range m.Parts {
			switch {
			case part.Kind == wire.PartKindText || part.Kind == wire.PartKindToolResult:
				if err := t.writePart(ctx, w, part.Text, part.Digest); err != nil {
					return err
				}
			case part.Kind == wire.PartKindToolCall && (part.Digest != "" || len(part.Arguments) > engineToolArguments):
				calls = append(calls, wire.ChatInputPart{Arguments: part.Arguments, Digest: part.Digest})
			}
		}
		if more {
			return nil
		}
		for _, part := range calls {
			if err := t.writePart(ctx, w, part.Arguments, part.Digest); err != nil {
				return err
			}
		}
		calls = calls[:0]
		return nil
	})
}

// eachMessage hands each message of content to each, oldest first: the
// messages of each stored list in order, then the inline ones. Later lists
// are read while earlier ones are handed out (listsAhead). With hooks, a list
// hooks knows is handed to hooks.use in its place and not read.
func (t ChatEngineTurn) eachMessage(ctx context.Context, content wire.ChatContentV4, hooks *listHooks, each func(m *wire.ChatMessage, more bool) error) error {
	known := make([]bool, len(content.MessageLists))
	var unread []string
	for i, digest := range content.MessageLists {
		known[i] = hooks != nil && hooks.known(digest)
		if !known[i] {
			unread = append(unread, digest)
		}
	}
	lists := t.listsAhead(ctx, unread)
	defer lists.stop()
	for i, digest := range content.MessageLists {
		if known[i] {
			hooks.use(digest)
			continue
		}
		if hooks != nil {
			hooks.start(digest)
		}
		list, err := lists.next()
		if errors.Is(err, errListPastFrame) {
			if err := t.streamList(ctx, digest, each); err != nil {
				return err
			}
			if hooks != nil {
				hooks.done(digest)
			}
			continue
		}
		if err != nil {
			return err
		}
		if err := listErr(chatlists.ReadMessages(bytes.NewReader(list), digest, storedListMax, each)); err != nil {
			return err
		}
		if hooks != nil {
			hooks.done(digest)
		}
	}
	for i := range content.Messages {
		if err := each(&content.Messages[i], false); err != nil {
			return err
		}
	}
	return nil
}

// listsAhead reads stored lists in order ahead of their consumer. The number
// read at once starts at one and grows by one each time the consumer asks for
// a list that has not arrived, while the turn's read share has a free slot,
// and never past the reads the turn may have in flight (its share, or
// runtime.GOMAXPROCS without one); a list read ahead holds what has
// arrived, at most storedListMax bytes. A list's error is answered when its turn comes.
type listsAhead struct {
	t       ChatEngineTurn
	ctx     context.Context
	digests []string
	ahead   []*listRead
	depth   int
}

type listRead struct {
	digest string
	done   chan struct{}
	cancel context.CancelFunc
	list   []byte
	err    error
}

func (t ChatEngineTurn) listsAhead(ctx context.Context, digests []string) *listsAhead {
	return &listsAhead{t: t, ctx: ctx, digests: digests, depth: 1}
}

func (l *listsAhead) launch() {
	// A share that shrank since the depth grew shrinks the window with it.
	l.depth = max(1, min(l.depth, budget.Window(budget.CallsOf(l.ctx))))
	for len(l.ahead) < l.depth && len(l.digests) > 0 {
		digest := l.digests[0]
		l.digests = l.digests[1:]
		ctx, cancel := context.WithCancel(l.ctx)
		r := &listRead{digest: digest, done: make(chan struct{}), cancel: cancel}
		go func() {
			defer close(r.done)
			r.list, r.err = l.t.readList(ctx, digest)
		}()
		l.ahead = append(l.ahead, r)
	}
}

// again reads r's list once more after the store had no handle for it. The
// window shrinks to the reads it holds; while one of them runs, r waits for
// it to end, and holding none it waits a growing pause until the turn's
// context ends; a wait past one second is reported once.
func (l *listsAhead) again(r *listRead, pause, waited *time.Duration) error {
	l.depth = max(1, len(l.ahead)-1)
	ended := false
	for _, other := range l.ahead[1:] {
		select {
		case <-other.done:
			continue
		default:
		}
		select {
		case <-other.done:
		case <-l.ctx.Done():
			return l.ctx.Err()
		}
		ended = true
		break
	}
	if !ended {
		*pause = min(max(2**pause, time.Millisecond), time.Second)
		before := *waited
		*waited += *pause
		if before < time.Second && *waited >= time.Second && l.t.Waiting != nil {
			l.t.Waiting(r.digest, *waited)
		}
		wait := time.NewTimer(*pause)
		select {
		case <-wait.C:
		case <-l.ctx.Done():
			wait.Stop()
			return l.ctx.Err()
		}
	}
	r.list, r.err = l.t.readList(l.ctx, r.digest)
	return nil
}

// next answers the next list in order.
func (l *listsAhead) next() ([]byte, error) {
	l.launch()
	r := l.ahead[0]
	select {
	case <-r.done:
	default:
		slots := budget.CallsOf(l.ctx)
		if l.depth < budget.Window(slots) && (slots == nil || slots.Free()) {
			l.depth++
			l.launch()
		}
		<-r.done
	}
	// A store with no handle free answers exhausted: the window goes on with
	// the reads it has.
	var pause, waited time.Duration
	for errors.Is(r.err, errStoredExhausted) {
		if err := l.again(r, &pause, &waited); err != nil {
			r.err = fmt.Errorf("%w: %v", errStoredUnavailable, err)
		}
	}
	l.ahead[0] = nil
	l.ahead = l.ahead[1:]
	r.cancel()
	l.launch()
	return r.list, r.err
}

// stop ends the reads still running and waits for them.
func (l *listsAhead) stop() {
	for _, r := range l.ahead {
		r.cancel()
	}
	for _, r := range l.ahead {
		<-r.done
	}
	l.ahead, l.digests = nil, nil
}

// readList reads one stored message list whole, at most one frame; a longer
// one is errListPastFrame. Its reader checks the digest.
func (t ChatEngineTurn) readList(ctx context.Context, digest string) ([]byte, error) {
	r, err := t.open(ctx, digest)
	if err != nil {
		return nil, err
	}
	//unchecked: a read-only stream; its read errors are the answer
	defer r.Close()
	list, err := io.ReadAll(io.LimitReader(r, storedListMax+1))
	if errors.Is(err, errStoreLacksContent) {
		return nil, errStoredUnknown
	}
	if refused := (*storageclient.OutcomeError)(nil); errors.As(err, &refused) && refused.Operation == "open" && refused.Outcome == "exhausted" {
		return nil, errStoredExhausted
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %v", errStoredUnavailable, err)
	}
	if int64(len(list)) > storedListMax {
		return nil, errListPastFrame
	}
	return list, nil
}

// errStoredExhausted is a list the store had no handle free to open.
var errStoredExhausted = errors.New("modelhost: the store has no handle free for a stored list")

// storedListMax is the most of a stored message list read whole: one frame.
// A list past it holds one message, which streamList reads.
const storedListMax = 1 << 20

// errListPastFrame is a stored list longer than one frame.
var errListPastFrame = errors.New("modelhost: a stored list past one frame")

// streamList reads a stored list past one frame as it arrives, its one
// message handed to each in pieces.
func (t ChatEngineTurn) streamList(ctx context.Context, digest string, each func(m *wire.ChatMessage, more bool) error) error {
	r, err := t.open(ctx, digest)
	if err != nil {
		return err
	}
	//unchecked: a read-only stream; its read errors are the answer
	defer r.Close()
	return listErr(chatlists.ReadMessages(r, digest, storedListMax, each))
}

// listErr is chatlists' answer as the turn words it.
func listErr(err error) error {
	switch {
	case errors.Is(err, chatlists.ErrNotTheList), errors.Is(err, errStoreLacksContent):
		return errStoredUnknown
	case err != nil && !errors.Is(err, errStoredUnknown) && !errors.Is(err, ErrChatEngineUnsupported) && !errors.Is(err, errStoredUnavailable):
		return fmt.Errorf("%w: %v", errStoredUnavailable, err)
	}
	return err
}

func digestOf(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func (t ChatEngineTurn) open(ctx context.Context, digest string) (io.ReadCloser, error) {
	if t.Stored == nil {
		return nil, errStoredUnavailable
	}
	r, err := t.Stored(ctx, digest)
	switch {
	case errors.Is(err, errStoreLacksContent):
		return nil, errStoredUnknown
	case err != nil:
		return nil, fmt.Errorf("%w: %v", errStoredUnavailable, err)
	}
	return r, nil
}

// partLength is the length of a part's text: inline, or stored under digest,
// read through once and checked.
func (t ChatEngineTurn) partLength(ctx context.Context, inline, digest string) (int64, error) {
	if digest == "" {
		return int64(len(inline)), nil
	}
	return t.copyStored(ctx, io.Discard, digest)
}

// writePart writes a part's text onto w: inline, or stored, read one step
// at a time and checked against its digest.
func (t ChatEngineTurn) writePart(ctx context.Context, w io.Writer, inline, digest string) error {
	if digest == "" {
		_, err := io.WriteString(w, inline)
		return err
	}
	_, err := t.copyStored(ctx, w, digest)
	return err
}

// storedStep is one read of stored content.
const storedStep = 64 << 10

func (t ChatEngineTurn) copyStored(ctx context.Context, w io.Writer, digest string) (int64, error) {
	r, err := t.open(ctx, digest)
	if err != nil {
		return 0, err
	}
	//unchecked: a read-only stream; its read errors are the answer
	defer r.Close()
	sum := sha256.New()
	n, err := io.CopyBuffer(io.MultiWriter(w, sum), struct{ io.Reader }{r}, make([]byte, storedStep))
	if errors.Is(err, errStoreLacksContent) {
		return n, errStoredUnknown
	}
	if err != nil {
		return n, err
	}
	if "sha256:"+hex.EncodeToString(sum.Sum(nil)) != digest {
		return n, errStoredUnknown
	}
	return n, nil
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

// pull is a record source over list: one record per call, io.EOF at the
// end.
func pull[T any](list []*T) func() (*T, error) {
	return func() (*T, error) {
		if len(list) == 0 {
			return nil, io.EOF
		}
		v := list[0]
		list = list[1:]
		return v, nil
	}
}

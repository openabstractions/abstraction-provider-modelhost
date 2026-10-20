package host

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"strconv"
	"sync"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-inference/go/chatversion"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

const (
	// chatRetention is how long an operation's events stay readable.
	chatRetention = time.Minute
	// chatKept and chatQueued bound the operations kept and waiting.
	chatKept, chatQueued = 64, 16
	// chatRetainedDeltas bounds one operation's retained events.
	chatRetainedDeltas = 65536
	// chatRetainedBytes bounds one operation's retained text, which the
	// engine writes.
	chatRetainedBytes = 16 << 20
)

// ChatService serves chat@3 for one model of an engine that serves
// chat-engine@1. Start admits a request of this process's history epoch
// and queues it; one turn runs at a time, through Turn. Observe pages an
// operation's events; Cancel, and Idle without an observer, end it.
type ChatService struct {
	// Context is the serving context; every accepted turn ends with it.
	Context context.Context
	// Idle ends accepted work nobody observes for this long; zero keeps it
	// until it ends or the serving context does.
	Idle time.Duration
	// Turn runs one request on the engine.
	Turn ChatEngineTurn
	// Server names this provider in an admission.
	Server string
	// Failed receives the cause of each turn that ends engine:request.
	Failed func(error)

	once    sync.Once
	epoch   string
	mu      sync.Mutex
	changed chan struct{}
	next    int64
	ops     map[string]*chatOp
	byKey   map[string]string
	order   []string
	queue   chan *chatOp
	waiting int
}

// chatOp is one accepted chat@3 request and its events. ChatService.mu
// owns its fields.
type chatOp struct {
	id, key string
	// body is the SHA-256 of the request without its identity.
	body [sha256.Size]byte
	// content is dropped when the turn ends, and release ends its count.
	content wire.ChatContentV4
	release func()
	events  []wire.ChatEvent
	// bytes is the part text events holds.
	bytes   int
	ended   bool
	outcome wire.ChatResultOutcome
	cancel  context.CancelFunc
	ctx     context.Context
	idle    *time.Timer
	// observers counts the Observe calls waiting now.
	observers int
}

func (s *ChatService) init() {
	s.once.Do(func() {
		b := make([]byte, 16)
		//unchecked: crypto/rand.Read never fails on the supported platforms
		_, _ = rand.Read(b)
		s.epoch = hex.EncodeToString(b)
		s.changed = make(chan struct{})
		s.ops = map[string]*chatOp{}
		s.byKey = map[string]string{}
		s.queue = make(chan *chatOp, chatQueued)
		go s.work()
	})
}

// Running is the number of accepted turns not yet ended; the holder's
// yield waits for them.
func (s *ChatService) Running() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, op := range s.ops {
		if !op.ended {
			n++
		}
	}
	return n
}

// GetHistoryWindow answers this process's epoch and retention.
func (s *ChatService) GetHistoryWindow() (wire.ChatHistoryRead, error) {
	s.init()
	return wire.ChatHistoryRead{Outcome: wire.ChatHistoryOutcomeAvailable, Window: &acceptance.HistoryWindow{
		LogicalOwner: s.Server, HistoryEpoch: s.epoch,
		MinimumRetentionMs: chatRetention.Milliseconds(), ResultRetentionMs: chatRetention.Milliseconds(),
	}}, nil
}

// Start admits request, or answers the admission an equal request with the
// same key and attempt already has.
func (s *ChatService) Start(request wire.RequestV3) (wire.ChatAdmission, error) {
	return heldChat{s, noHold}.Start(request)
}

// V4 is this service as chat@4: the same operations, started from a chat@4
// request.
func (s *ChatService) V4() wire.ChatV4 {
	return heldChatV4{heldChat{s, noHold}}
}

func noHold() func() { return func() {} }

// Holding is this service for one call whose large request is counted: an
// accepted turn takes the count over with keep and ends it with its content.
func (s *ChatService) Holding(keep func() (release func())) wire.ChatV3 {
	return heldChat{s, keep}
}

// HoldingV4 is Holding for a chat@4 call.
func (s *ChatService) HoldingV4(keep func() (release func())) wire.ChatV4 {
	return heldChatV4{heldChat{s, keep}}
}

type heldChat struct {
	*ChatService
	keep func() func()
}

// Start reads a chat@3 request as chat@4 spells it; a text by digest stays
// invalid in chat@3.
func (h heldChat) Start(request wire.RequestV3) (wire.ChatAdmission, error) {
	if chatversion.TextByDigest(request.Content.Messages) {
		return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeInvalid, Reason: "part:text"}, nil
	}
	return h.start(chatversion.Up(request), h.keep)
}

type heldChatV4 struct{ heldChat }

func (h heldChatV4) Start(request wire.RequestV4) (wire.ChatAdmission, error) {
	return h.start(request, h.keep)
}

func (s *ChatService) start(request wire.RequestV4, keep func() func()) (wire.ChatAdmission, error) {
	s.init()
	refuse := func(outcome wire.ChatStartOutcome, reason string) (wire.ChatAdmission, error) {
		return wire.ChatAdmission{Outcome: outcome, Reason: reason}, nil
	}
	switch {
	case request.Identity.HistoryEpoch != s.epoch:
		return refuse(wire.ChatStartOutcomeUnknown, "history_epoch")
	case request.Target.SelectionPolicy != "":
		return refuse(wire.ChatStartOutcomeUnavailable, "selection:unavailable")
	case request.ModelRef != "":
		return refuse(wire.ChatStartOutcomeUnsupported, "model_ref")
	case len(request.Content.Messages) == 0 && len(request.Content.MessageLists) == 0:
		return refuse(wire.ChatStartOutcomeInvalid, "messages:none")
	case len(request.Content.RequiredExtensions) > 0:
		return refuse(wire.ChatStartOutcomeUnsupported, "extension:"+request.Content.RequiredExtensions[0])
	}
	switch err := s.Turn.check(s.Context, request.Content); {
	case errors.Is(err, errStoredUnknown):
		return refuse(wire.ChatStartOutcomeInvalid, "content:unknown")
	case errors.Is(err, errStoredUnavailable):
		return refuse(wire.ChatStartOutcomeUnavailable, "content:unavailable")
	case err != nil:
		return refuse(wire.ChatStartOutcomeUnsupported, "engine:request")
	}
	body, err := requestBody(request)
	if err != nil {
		return refuse(wire.ChatStartOutcomeInvalid, "request")
	}
	key := request.Identity.Key + "\n" + strconv.FormatInt(request.Identity.Attempt, 10)
	model := request.Target.Model
	if model == "" {
		model = s.Turn.Model
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if op := s.ops[s.byKey[key]]; op != nil {
		if op.body != body {
			return refuse(wire.ChatStartOutcomeConflict, "body")
		}
		return s.admission(op, model), nil
	}
	if s.waiting >= chatQueued {
		retry := int64(1000)
		return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeExhausted, Reason: "engine:busy", RetryAfterMs: &retry}, nil
	}
	s.next++
	op := &chatOp{id: "chat-" + strconv.FormatInt(s.next, 10), key: key, body: body, content: request.Content, release: keep()}
	op.ctx, op.cancel = context.WithCancel(s.Context)
	if s.Idle > 0 {
		op.idle = time.AfterFunc(s.Idle, op.cancel)
	}
	s.ops[op.id] = op
	s.byKey[key] = op.id
	s.order = append(s.order, op.id)
	for i := 0; len(s.order) > chatKept && i < len(s.order); {
		if old := s.ops[s.order[i]]; old.ended {
			delete(s.byKey, old.key)
			delete(s.ops, old.id)
			s.order = append(s.order[:i], s.order[i+1:]...)
			continue
		}
		i++
	}
	s.waiting++
	s.queue <- op
	return s.admission(op, model), nil
}

func (s *ChatService) admission(op *chatOp, model string) wire.ChatAdmission {
	return wire.ChatAdmission{
		Outcome: wire.ChatStartOutcomeAccepted, Request: op.id, Server: s.Server, Model: model,
		RetentionMs: chatRetention.Milliseconds(), IdleMs: s.Idle.Milliseconds(), RetainedDeltas: chatRetainedDeltas,
	}
}

// Observe answers the events from cursor, waiting up to waitMs for one when
// none is new.
func (s *ChatService) Observe(request string, cursor, maxDeltas, maxBytes, waitMs int64) (wire.ChatPage, error) {
	s.init()
	s.mu.Lock()
	defer s.mu.Unlock()
	op := s.ops[request]
	if op == nil {
		return wire.ChatPage{Outcome: wire.PageOutcomeUnknown, Next: max(cursor, 0)}, nil
	}
	if cursor < 0 || cursor > int64(len(op.events)) {
		return wire.ChatPage{Outcome: wire.PageOutcomeInvalid}, nil
	}
	op.observers++
	if op.idle != nil {
		op.idle.Stop()
	}
	deadline := time.NewTimer(time.Duration(waitMs) * time.Millisecond)
	for !op.ended && cursor == int64(len(op.events)) && waitMs > 0 {
		changed := s.changed
		s.mu.Unlock()
		select {
		case <-changed:
		case <-deadline.C:
			waitMs = 0
		}
		s.mu.Lock()
	}
	deadline.Stop()
	op.observers--
	if op.observers == 0 && !op.ended {
		if op.idle != nil {
			op.idle.Reset(s.Idle)
		}
	}
	page := wire.ChatPage{Outcome: wire.PageOutcomePage, Next: cursor}
	var size int64
	for i := cursor; i < int64(len(op.events)) && int64(len(page.Events)) < maxDeltas; i++ {
		e := op.events[i]
		if e.Part != nil {
			size += int64(len(e.Part.Text))
		}
		size += 128
		if len(page.Events) > 0 && size > maxBytes {
			break
		}
		page.Events = append(page.Events, e)
	}
	page.Next += int64(len(page.Events))
	page.AtEnd = op.ended && page.Next == int64(len(op.events))
	return page, nil
}

// Cancel ends request's work, or answers how it ended.
func (s *ChatService) Cancel(request string) (wire.ChatCancellation, error) {
	s.init()
	s.mu.Lock()
	defer s.mu.Unlock()
	op := s.ops[request]
	switch {
	case op == nil:
		return wire.ChatCancellation{Outcome: wire.CancelOutcomeUnknown}, nil
	case op.ended:
		outcome := op.outcome
		return wire.ChatCancellation{Outcome: wire.CancelOutcomeEnded, ResultOutcome: &outcome}, nil
	}
	op.cancel()
	cancelled := wire.ChatResultOutcomeCancelled
	return wire.ChatCancellation{Outcome: wire.CancelOutcomeCancelled, ResultOutcome: &cancelled}, nil
}

// work runs the queued operations one at a time.
func (s *ChatService) work() {
	for {
		var op *chatOp
		select {
		case op = <-s.queue:
		case <-s.Context.Done():
			return
		}
		s.mu.Lock()
		s.waiting--
		s.mu.Unlock()
		result, err := s.Turn.Run(op.ctx, op.content, func(e wire.ChatEvent) error { return s.push(op, e) })
		if err != nil && !errors.Is(err, errChatRetained) {
			result = wire.ChatResult{Outcome: wire.ChatResultOutcomeFailed, Cause: "engine:request"}
			if errors.Is(err, errStoredUnavailable) {
				result.Cause = "content:unavailable"
			}
			if s.Failed != nil {
				s.Failed(err)
			}
			//unchecked: a failed push leaves the end unrecorded, and ended below still closes the operation
			_ = s.push(op, wire.ChatEvent{Kind: wire.ChatEventKindEnd, End: &result})
		}
		s.mu.Lock()
		op.ended, op.outcome = true, result.Outcome
		op.content = wire.ChatContentV4{}
		op.release()
		if op.idle != nil {
			op.idle.Stop()
		}
		s.wake()
		s.mu.Unlock()
		op.cancel()
	}
}

// errChatRetained is an operation past its retained events.
var errChatRetained = errors.New("modelhost: the chat operation's retained events are full")

// errChatBytes is an engine's text past an operation's retained bytes.
var errChatBytes = errors.New("modelhost: the engine's text is past the chat operation's retained bytes")

func (s *ChatService) push(op *chatOp, e wire.ChatEvent) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(op.events) >= chatRetainedDeltas {
		op.cancel()
		return errChatRetained
	}
	if e.Part != nil {
		if op.bytes+len(e.Part.Text) > chatRetainedBytes {
			op.cancel()
			return errChatBytes
		}
		op.bytes += len(e.Part.Text)
	}
	e.Sequence = int64(len(op.events))
	op.events = append(op.events, e)
	s.wake()
	return nil
}

// wake releases every waiting Observe; s.mu is held.
func (s *ChatService) wake() {
	close(s.changed)
	s.changed = make(chan struct{})
}

// requestBody is the SHA-256 of request without its identity, hashed one
// message and one tool at a time so no encoding of the whole request is
// held: the request with its first message and no tools, then each tool and
// each later message, each closed by a newline, which no encoding holds
// outside a string. The digest never leaves this process: it matches a
// retried Start against the operation its key names, and no record keeps it.
func requestBody(request wire.RequestV4) ([sha256.Size]byte, error) {
	rest := request
	rest.Identity = acceptance.RequestIdentity{}
	rest.Content.Messages, rest.Content.Tools = request.Content.Messages[:min(1, len(request.Content.Messages))], nil
	head, err := wire.ToJSON(rest)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	h := sha256.New()
	h.Write(head)
	h.Write([]byte{'\n'})
	for i := range request.Content.Tools {
		h.Write(wire.EncodeChatToolAt(&request.Content.Tools[i], 1))
		h.Write([]byte{'\n'})
	}
	h.Write([]byte{'\n'})
	for i := 1; i < len(request.Content.Messages); i++ {
		h.Write(wire.EncodeChatMessageAt(&request.Content.Messages[i], 1))
		h.Write([]byte{'\n'})
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return sum, nil
}

//go:build windows

package host

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// promisePipe is a loan with a promise part whose ended pipe the test
// writes as its lender: write sends bytes, exit closes the write end, and
// lines receives what the model host's reader logs.
type promisePipe struct {
	proof  *loanEnded
	writer windows.Handle
	lines  chan string
}

func newPromisePipe(t *testing.T) *promisePipe {
	t.Helper()
	return newLoanPipe(t, &lend2.Loan{ID: "promise-loan", Parts: []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryPromise}}})
}

// newLoanPipe watches loan's ended pipe, whose write end the test holds.
func newLoanPipe(t *testing.T, loan *lend2.Loan) *promisePipe {
	t.Helper()
	var reader, writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
		t.Fatal(err)
	}
	pp := &promisePipe{proof: newLoanEnded(), writer: writer, lines: make(chan string, 8)}
	t.Cleanup(func() { pp.exit() })
	ended := int64(reader)
	pp.proof.watch(lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: loan, Ended: &ended}, func(err error) { pp.lines <- err.Error() })
	return pp
}

func (pp *promisePipe) write(t *testing.T, b ...byte) {
	t.Helper()
	var n uint32
	if err := windows.WriteFile(pp.writer, b, &n, nil); err != nil {
		t.Fatal(err)
	}
}

func (pp *promisePipe) exit() {
	if pp.writer != 0 {
		windows.CloseHandle(pp.writer)
		pp.writer = 0
	}
}

func (pp *promisePipe) line(t *testing.T) string {
	t.Helper()
	select {
	case line := <-pp.lines:
		return line
	case <-t.Context().Done():
		t.Fatal("the ended pipe's reader wrote no line")
		return ""
	}
}

// proofChat is the actual inference provider over a modelhost engine whose
// launch borrowed pp's loan; chat starts one chat@3 call of key at attempt.
type proofChat struct {
	h        *Host
	provider *inference.Provider
	subject  inference.Subject
	epoch    string
}

func newProofChat(t *testing.T, pp *promisePipe) proofChat {
	t.Helper()
	engine := &slotEngine{slots: map[int]string{}, staging: t.TempDir()}
	h, provider, subject, _ := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	if pp != nil {
		h.engines["engine"].loan = &engineLoan{ended: pp.proof}
	}
	window := provider.GetChatHistoryWindow(subject)
	return proofChat{h: h, provider: provider, subject: subject, epoch: window.Window.HistoryEpoch}
}

func (c proofChat) start(t *testing.T, key string, attempt int64) wire.ChatAdmission {
	t.Helper()
	return c.provider.StartV3(t.Context(), c.subject, wire.RequestV3{Identity: acceptance.RequestIdentity{Key: key, Attempt: attempt, HistoryEpoch: c.epoch},
		Conversation: "proof", Target: wire.ChatTarget{Model: "fixture"}, Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser,
			Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: key}}}}}})
}

// until reads request's events from cursor until one satisfies want, or
// until waitMs passes with none; it answers that event and the next cursor.
func (c proofChat) until(t *testing.T, request string, cursor int64, waitMs int64, want func(wire.ChatEvent) bool) (*wire.ChatEvent, int64) {
	t.Helper()
	deadline := time.Now().Add(time.Duration(waitMs) * time.Millisecond)
	for {
		page := c.provider.ObserveV3(t.Context(), c.subject, request, cursor, 256, 65536, max(1, time.Until(deadline).Milliseconds()))
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observation: %s", page.Outcome)
		}
		for _, e := range page.Events {
			cursor++
			if want(e) {
				return &e, cursor
			}
		}
		if page.AtEnd || time.Now().After(deadline) || t.Context().Err() != nil {
			return nil, cursor
		}
	}
}

func isText(e wire.ChatEvent) bool { return e.Part != nil && e.Part.Text != "" }
func isEnd(e wire.ChatEvent) bool  { return e.End != nil }

// testWait is the longest a test waits for an event it expects.
const testWait = int64(30000)

// The cause byte p releases the held terminal states and reading goes on; the
// cause byte after it ends the loan.
func TestProofThenReturnOnOnePipe(t *testing.T) {
	pp := newPromisePipe(t)
	if !pp.proof.pending() {
		t.Fatal("a loan with a promise part is not pending proof before p")
	}
	pp.write(t, 'p')
	if err := pp.proof.settle(t.Context()); err != nil {
		t.Fatalf("after p the held terminal state settled with %v", err)
	}
	if pp.proof.pending() || pp.proof.Ended() {
		t.Fatalf("after p: pending %v, ended %v; want released and still lent", pp.proof.pending(), pp.proof.Ended())
	}
	pp.write(t, 'r')
	if line := pp.line(t); !strings.Contains(line, "cause 'r'") {
		t.Fatalf("the reader wrote %q", line)
	}
	if !pp.proof.Ended() || pp.proof.failedNow() {
		t.Fatalf("after r: ended %v, failed %v; want ended and not failed", pp.proof.Ended(), pp.proof.failedNow())
	}
	select {
	case line := <-pp.lines:
		t.Fatalf("p and r wrote a second line %q", line)
	default:
	}
}

// A loan with proven false and no promise part, lent after its fill and
// before its proof ended, holds Done like a promise: until its release byte.
// u releases it as p does and logs one line; a loan with proven true holds
// nothing.
func TestAnUnprovenLoanHoldsDoneUntilItsReleaseByte(t *testing.T) {
	device := []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryDevice}}
	if pp := newLoanPipe(t, &lend2.Loan{ID: "proven-loan", Proven: true, Parts: device}); pp.proof.pending() {
		t.Fatal("a proven loan holds Done")
	}
	pp := newLoanPipe(t, &lend2.Loan{ID: "unproven-loan", Parts: device})
	if !pp.proof.pending() {
		t.Fatal("a loan with proven false and no promise part holds no Done")
	}
	pp.write(t, 'u')
	if err := pp.proof.settle(t.Context()); err != nil {
		t.Fatalf("after u the held terminal state settled with %v", err)
	}
	if line := pp.line(t); !strings.Contains(line, "released unproven") {
		t.Fatalf("the reader wrote %q", line)
	}
	if pp.proof.pending() || pp.proof.Ended() {
		t.Fatalf("after u: pending %v, ended %v; want released and still lent", pp.proof.pending(), pp.proof.Ended())
	}
}

// A call that read a part whose proof is pending streams its
// tokens, and Done follows p.
func TestTerminalStateWaitsForProof(t *testing.T) {
	pp := newPromisePipe(t)
	c := newProofChat(t, pp)
	admission := c.start(t, "short answer", 0)
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("admission %+v", admission)
	}
	text, cursor := c.until(t, admission.Request, 0, testWait, isText)
	if text == nil {
		t.Fatal("no token arrived while the proof was pending")
	}
	if end, _ := c.until(t, admission.Request, cursor, 300, isEnd); end != nil {
		t.Fatalf("the call ended %s before the proof", end.End.Outcome)
	}
	pp.write(t, 'p')
	end, _ := c.until(t, admission.Request, cursor, testWait, isEnd)
	if end == nil || end.End.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("after p the call ended %+v, want completed", end)
	}
}

// The cause byte d ends a call that read the part failed with part:proof_failed,
// and history marks the answer failed: the same request's next attempt is
// admitted as a retry of a failed answer.
func TestProofFailureFailsTheAnswer(t *testing.T) {
	pp := newPromisePipe(t)
	c := newProofChat(t, pp)
	admission := c.start(t, "damaged", 0)
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("admission %+v", admission)
	}
	text, cursor := c.until(t, admission.Request, 0, testWait, isText)
	if text == nil {
		t.Fatal("no token arrived while the proof was pending")
	}
	pp.write(t, 'd')
	end, _ := c.until(t, admission.Request, cursor, testWait, isEnd)
	if end == nil || end.End.Outcome != wire.ChatResultOutcomeFailed || end.End.Cause != ProofFailed {
		t.Fatalf("after d the call ended %+v, want failed %s", end, ProofFailed)
	}
	if line := pp.line(t); !strings.Contains(line, ProofFailed) {
		t.Fatalf("the reader wrote %q", line)
	}
	if retry := c.start(t, "damaged", 1); retry.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("the failed answer's next attempt: %+v, want accepted", retry)
	}
}

// A lender that exits mid-proof releases the held Done with one
// line; the next load proves the part again.
func TestDeadLenderReleasesDone(t *testing.T) {
	pp := newPromisePipe(t)
	c := newProofChat(t, pp)
	admission := c.start(t, "lender exits", 0)
	text, cursor := c.until(t, admission.Request, 0, testWait, isText)
	if text == nil {
		t.Fatal("no token arrived while the proof was pending")
	}
	pp.exit()
	end, _ := c.until(t, admission.Request, cursor, testWait, isEnd)
	if end == nil || end.End.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("after the lender exited the call ended %+v, want completed", end)
	}
	if line := pp.line(t); !strings.Contains(line, "exited") || !strings.Contains(line, "waited for its proof") {
		t.Fatalf("the reader wrote %q", line)
	}
	time.Sleep(50 * time.Millisecond)
	select {
	case line := <-pp.lines:
		t.Fatalf("a second line %q", line)
	default:
	}
}

// A call that began after p read proven bytes; a later d leaves
// it Done, and its history entry stays completed.
func TestCallThatDidNotReadThePartStaysDone(t *testing.T) {
	pp := newPromisePipe(t)
	pp.write(t, 'p')
	if err := pp.proof.settle(t.Context()); err != nil {
		t.Fatal(err)
	}
	c := newProofChat(t, pp)
	admission := c.start(t, "proven", 0)
	end, _ := c.until(t, admission.Request, 0, testWait, isEnd)
	if end == nil || end.End.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("the call ended %+v, want completed", end)
	}
	pp.write(t, 'd')
	pp.line(t)
	if pp.proof.failedNow() {
		t.Fatal("d after p failed the launch's proof")
	}
	if retry := c.start(t, "proven", 1); retry.Outcome != wire.ChatStartOutcomeConflict {
		t.Fatalf("a retry of the completed answer: %+v, want conflict", retry)
	}
}

// The engine reads its fill byte on ready and the model host reads
// p on the ended pipe; neither waits on the other's byte.
func TestEngineAndHostReadTheirOwnBytes(t *testing.T) {
	pp := newPromisePipe(t)
	var readyReader, readyWriter windows.Handle
	if err := windows.CreatePipe(&readyReader, &readyWriter, nil, 0); err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(readyWriter)
	ready := os.NewFile(uintptr(readyReader), "ready")
	defer ready.Close()
	filled := make(chan byte, 1)
	go func() {
		var b [1]byte
		if n, _ := ready.Read(b[:]); n == 1 {
			filled <- b[0]
		}
	}()
	pp.write(t, 'p')
	if err := pp.proof.settle(t.Context()); err != nil {
		t.Fatalf("the host's proof waited on the engine's byte: %v", err)
	}
	var n uint32
	if err := windows.WriteFile(readyWriter, []byte{1}, &n, nil); err != nil {
		t.Fatal(err)
	}
	select {
	case <-filled:
	case <-t.Context().Done():
		t.Fatal("the engine's fill byte never arrived")
	}
	if pp.proof.Ended() {
		t.Fatal("the fill byte ended the loan")
	}
}

// blockedWrap holds a seal inside its key wrap until release closes.
type blockedWrap struct {
	*testKeyWrap
	entered, release chan struct{}
}

func (w blockedWrap) WrapKey(ctx context.Context, scope string, key, aad []byte) ([]byte, error) {
	w.entered <- struct{}{}
	<-w.release
	return w.testKeyWrap.WrapKey(ctx, scope, key, aad)
}

// The cause byte d drops the prompt-cache envelopes saved for the model and its
// engine build, and a save of them in progress, and keeps another model's
// envelopes and its save in progress.
func TestProofFailureDropsSavedPromptCache(t *testing.T) {
	pp := newPromisePipe(t)
	wrap := newTestKeyWrap(t)
	store := &promptStore{dir: t.TempDir(), wrap: wrap}
	const build = "b10825-oa.1"
	key := func(model, scope string) promptKey {
		return promptKey{Kind: "conversation", Partition: "app", Scope: scope, Model: model, Engine: build}
	}
	state := filepath.Join(t.TempDir(), "slot")
	if err := os.WriteFile(state, []byte("slot state"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, k := range []promptKey{key("model", "one"), key("model", "two"), key("other", "one")} {
		if err := store.seal(t.Context(), k, []string{state}); err != nil {
			t.Fatal(err)
		}
	}
	blocked := blockedWrap{testKeyWrap: wrap, entered: make(chan struct{}, 2), release: make(chan struct{})}
	store.wrap = blocked
	saving := make(chan error, 2)
	for _, k := range []promptKey{key("model", "in progress"), key("other", "in progress")} {
		go func() { saving <- store.seal(context.Background(), k, []string{state}) }()
		<-blocked.entered
	}
	p := &Process{loan: &engineLoan{ended: pp.proof}, exited: make(chan struct{}),
		prompts: &enginePrompts{store: store, model: "model", engine: build}}
	h := &Host{engines: map[string]*Process{}, hosts: map[string]string{}}
	stopped := make(chan struct{})
	go func() { h.stopEndedWhenIdle("fixture", p); close(stopped) }()
	pp.write(t, 'd')
	select {
	case <-stopped:
	case <-t.Context().Done():
		t.Fatal("d did not reach the failure path")
	}
	close(blocked.release)
	for range 2 {
		if err := <-saving; err != nil {
			t.Fatalf("a save in progress answered %v", err)
		}
	}
	var left []string
	found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
	for _, path := range found {
		if k, ok := envelopeKey(path); ok {
			left = append(left, k.Model+"/"+k.Scope)
		}
	}
	slices.Sort(left)
	if !slices.Equal(left, []string{"other/in progress", "other/one"}) {
		t.Fatalf("envelopes left after d: %v, want only the other model's two", left)
	}
}

// The cause byte d stops an engine whose proof failed at once, in use or not, and
// the next call loads the model again rather than finding it ended.
func TestProofFailureReloadsAtTheNextCall(t *testing.T) {
	requireEnginePeer(t)
	const model = "tiny:1b"
	var reader, writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { windows.CloseHandle(writer) })
	// Each loan lends fresh handles; the first carries a promise part
	// and the ended pipe, which watch reads. The fake engine takes the
	// mapping.
	lends := 0
	borrowing := &lendEach{lend: func() lend2.LendResult {
		section, lease, leaseReader := lentHandles(t)
		t.Cleanup(func() { windows.CloseHandle(leaseReader) })
		backing := lend2.BackingSection
		loan := &lend2.Loan{ID: "promise-loan", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory,
			Lease: int64(lease), Parts: []lend2.Part{{Role: "weights", Digest: loanModel,
				Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(section)}}}
		result := lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: loan}
		if lends++; lends == 1 {
			ended := int64(reader)
			result.Ended = &ended
			promised, promisedWriter, promisedLease := lentHandles(t)
			var ready, filled windows.Handle
			if err := windows.CreatePipe(&ready, &filled, nil, 0); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				windows.CloseHandle(filled)
				windows.CloseHandle(promisedLease)
				windows.CloseHandle(windows.Handle(promisedWriter))
			})
			readyHandle := int64(ready)
			loan.Parts = append(loan.Parts, lend2.Part{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryPromise,
				Handle: int64(promised), Ready: &readyHandle})
		}
		return result
	}}
	lines := make(chan string, 16)
	h := composed(t, newFakeLeases(), func(options *Options) {
		options.Engine.Pin.Loans = true
		options.Engine.Borrowing = borrowing
		options.Engine.fixture = append(options.Engine.fixture, "--fake-loan-argument")
		// The engine is in use throughout: d stops it all the same.
		options.Active = func(string) bool { return true }
		options.OnError = func(err error) {
			if strings.Contains(err.Error(), "promise-loan") {
				lines <- err.Error()
			}
		}
	})
	go h.Run(t.Context())
	if _, err := h.Ensure(t.Context(), model); err != nil {
		t.Fatal(err)
	}
	pid := h.resources.PID(model)
	var n uint32
	if err := windows.WriteFile(writer, []byte{'d'}, &n, nil); err != nil {
		t.Fatal(err)
	}
	if line := <-lines; !strings.Contains(line, ProofFailed) {
		t.Fatalf("the reader wrote %q", line)
	}
	ticker := time.NewTicker(time.Millisecond)
	defer ticker.Stop()
	for h.Loaded(model) && h.resources.PID(model) == pid {
		select {
		case <-ticker.C:
		case <-t.Context().Done():
			t.Fatal("an engine in use kept running after its proof failed")
		}
	}
	if _, err := h.Ensure(t.Context(), model); err != nil {
		t.Fatalf("the next call after a failed proof answered %v, want a new load", err)
	}
	if h.resources.PID(model) == pid || lends != 2 {
		t.Fatalf("the next call ran on engine %d after %d loans, want a new engine on a second loan", h.resources.PID(model), lends)
	}
}

// lendEach lends what lend answers on each call.
type lendEach struct {
	fakeBorrowing
	lend func() lend2.LendResult
}

func (b *lendEach) Lend(store, model, launch string, accepts []lend2.Delivery, devices []lend2.DeviceHandle, resourceLease string) (lend2.LendResult, error) {
	return b.lend(), nil
}

// On the oa-engine path, a chat-engine turn that began while the
// proof was pending streams its text, holds its tool call and its end, and
// ends failed with part:proof_failed on d, with no tool call sent.
func TestAnEngineTurnHoldsItsEndForTheProof(t *testing.T) {
	if _, err := exec.LookPath("g++"); err != nil && os.Getenv("CXX") == "" {
		t.Skip("C++ unavailable")
	}
	pp := newPromisePipe(t)
	ch := startChatEngine(t)
	s := &ChatService{Context: t.Context(), Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Proof: pp.proof}, Server: "modelhost"}
	window, _ := s.GetHistoryWindow()
	admission, _ := s.Start(wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "k", HistoryEpoch: window.Window.HistoryEpoch},
		Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "hi"}}}}}})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var events []wire.ChatEvent
	read := func(waitMs int64, want func(wire.ChatEvent) bool) *wire.ChatEvent {
		deadline := time.Now().Add(time.Duration(waitMs) * time.Millisecond)
		for time.Now().Before(deadline) {
			page, _ := s.Observe(admission.Request, int64(len(events)), 256, 65536, max(1, time.Until(deadline).Milliseconds()))
			for _, e := range page.Events {
				events = append(events, e)
				if want(e) {
					return &e
				}
			}
		}
		return nil
	}
	if read(testWait, isText) == nil {
		t.Fatal("no text arrived while the proof was pending")
	}
	if end := read(300, isEnd); end != nil {
		t.Fatalf("the turn ended %s before the proof", end.End.Outcome)
	}
	pp.write(t, 'd')
	end := read(testWait, isEnd)
	if end == nil || end.End.Outcome != wire.ChatResultOutcomeFailed || end.End.Cause != ProofFailed {
		t.Fatalf("after d the turn ended %+v, want failed %s", end, ProofFailed)
	}
	// The engine answered with a tool call; it never reached the caller.
	for _, e := range events {
		if e.Part != nil && e.Part.Kind == wire.ChatPartKindToolCall {
			t.Fatalf("a tool call from a turn whose proof failed reached the caller: %+v", e.Part)
		}
	}
}

// toolEngine streams a word, then one tool call in two argument pieces,
// then the tool_calls finish, as llama-server does.
type toolEngine struct{}

func (toolEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, chunk := range []string{
		`{"choices":[{"delta":{"content":"running"}}]}`,
		`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"bash","arguments":"{\"command\":"}}]}}]}`,
		`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"ls\"}"}}]}}]}`,
		`{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
	} {
		fmt.Fprintf(w, "data: %s\n\n", chunk)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}

const toolArguments, toolFirstPiece = `{"command":"ls"}`, `{"command":`

// toolChat starts one call that asks for the bash tool, on chat@1 or
// chat@3, and reads it through seen: the text so far, the tool call's
// arguments so far, and the end once it came.
type toolChat struct {
	text, arguments string
	end             string
	ended           bool
}

func (c proofChat) toolCall(t *testing.T, chat3 bool) (read func(waitMs int64, until func(toolChat) bool) toolChat) {
	t.Helper()
	tool := "bash"
	var seen toolChat
	cursor := int64(0)
	if chat3 {
		admission := c.provider.StartV3(t.Context(), c.subject, wire.RequestV3{Identity: acceptance.RequestIdentity{Key: "tool", HistoryEpoch: c.epoch},
			Conversation: "proof", Target: wire.ChatTarget{Model: "fixture"}, Content: wire.ChatContent{
				Tools:    []wire.ChatTool{{Name: tool, Description: "runs a command", Parameters: `{"type":"object"}`}},
				Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "list"}}}}}})
		if admission.Outcome != wire.ChatStartOutcomeAccepted {
			t.Fatalf("admission %+v", admission)
		}
		return func(waitMs int64, until func(toolChat) bool) toolChat {
			deadline := time.Now().Add(time.Duration(waitMs) * time.Millisecond)
			for !until(seen) && !seen.ended && time.Now().Before(deadline) {
				page := c.provider.ObserveV3(t.Context(), c.subject, admission.Request, cursor, 256, 65536, max(1, time.Until(deadline).Milliseconds()))
				for _, e := range page.Events {
					switch {
					case e.Part != nil && e.Part.Kind == wire.ChatPartKindToolCall:
						seen.arguments += e.Part.Arguments
					case e.Part != nil:
						seen.text += e.Part.Text
					case e.End != nil:
						seen.ended, seen.end = true, e.End.Outcome.String()+" "+e.End.Cause
					}
				}
				cursor = page.Next
			}
			return seen
		}
	}
	admission := c.provider.Start(t.Context(), c.subject, wire.Request{Model: "fixture",
		Tools:    []wire.Tool{{Name: tool, Description: "runs a command", Parameters: `{"type":"object"}`}},
		Messages: []wire.Message{{Role: wire.RoleUser, Parts: []wire.Part{{Kind: wire.PartKindText, Text: "list"}}}}})
	if admission.Outcome != wire.StartOutcomeAccepted {
		t.Fatalf("admission %+v", admission)
	}
	return func(waitMs int64, until func(toolChat) bool) toolChat {
		deadline := time.Now().Add(time.Duration(waitMs) * time.Millisecond)
		for !until(seen) && !seen.ended && time.Now().Before(deadline) {
			page := c.provider.Observe(t.Context(), c.subject, admission.Operation, cursor, 256, 65536, max(1, time.Until(deadline).Milliseconds()))
			for _, d := range page.Deltas {
				switch {
				case d.Part != nil && d.Part.Kind == wire.PartKindToolCall:
					seen.arguments += d.Part.Arguments
				case d.Part != nil:
					seen.text += d.Part.Text
				case d.End != nil:
					seen.ended, seen.end = true, d.End.Outcome.String()+" "+d.End.Reason
				}
			}
			cursor = page.Next
		}
		return seen
	}
}

// A tool run cannot be taken back, so a tool call is complete only
// after the model's bytes are proven. Text streams while the proof is
// pending; the argument piece that completes the call waits for it. On p
// the call arrives complete; on d the caller never sees a complete call.
func TestAToolCallCompletesOnlyAfterTheProof(t *testing.T) {
	for _, shape := range []string{"chat@1", "chat@3"} {
		for _, proof := range []byte{'p', 'd'} {
			t.Run(shape+" "+string(proof), func(t *testing.T) {
				pp := newPromisePipe(t)
				engine := toolEngine{}
				h, provider, subject, _ := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
				h.engines["engine"].loan = &engineLoan{ended: pp.proof}
				c := proofChat{h: h, provider: provider, subject: subject, epoch: provider.GetChatHistoryWindow(subject).Window.HistoryEpoch}
				read := c.toolCall(t, shape == "chat@3")
				seen := read(testWait, func(s toolChat) bool { return s.arguments == toolFirstPiece })
				if seen.text != "running" || seen.arguments != toolFirstPiece {
					t.Fatalf("while the proof was pending: %+v, want the text and the first argument piece", seen)
				}
				if seen = read(300, func(toolChat) bool { return false }); seen.arguments != toolFirstPiece || seen.ended {
					t.Fatalf("before the proof the caller saw %+v", seen)
				}
				pp.write(t, proof)
				seen = read(testWait, func(toolChat) bool { return false })
				switch {
				case proof == 'p' && (seen.arguments != toolArguments || !strings.HasPrefix(seen.end, "completed")):
					t.Fatalf("after p: %+v, want the whole call and completed", seen)
				case proof == 'd' && (json.Valid([]byte(seen.arguments)) || !strings.Contains(seen.end, ProofFailed)):
					t.Fatalf("after d: %+v, want no complete call and %s", seen, ProofFailed)
				}
			})
		}
	}
	// chat@4 runs on the oa-engine path, its earlier message read from a
	// stored list; the engine answers with text and one tool call.
	if _, err := exec.LookPath("g++"); err != nil && os.Getenv("CXX") == "" {
		t.Skip("C++ unavailable")
	}
	earlier := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "earlier"}}}
	list := append(append([]byte("["), wire.EncodeChatMessageAt(&earlier, 1)...), ']')
	sum := sha256.Sum256(list)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	stored := func(_ context.Context, d string) (io.ReadCloser, error) {
		if d != digest {
			return nil, errStoreLacksContent
		}
		return io.NopCloser(bytes.NewReader(list)), nil
	}
	ch := startChatEngine(t)
	for _, proof := range []byte{'p', 'd'} {
		t.Run("chat@4 "+string(proof), func(t *testing.T) {
			pp := newPromisePipe(t)
			s := &ChatService{Context: t.Context(), Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Proof: pp.proof, Stored: stored}, Server: "modelhost"}
			window, _ := s.GetHistoryWindow()
			admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: "k", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1},
				Content: wire.ChatContentV4{MessageLists: []string{digest},
					Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "hi"}}}}}})
			if admission.Outcome != wire.ChatStartOutcomeAccepted {
				t.Fatalf("start: %+v", admission)
			}
			var events []wire.ChatEvent
			read := func(waitMs int64, want func(wire.ChatEvent) bool) *wire.ChatEvent {
				deadline := time.Now().Add(time.Duration(waitMs) * time.Millisecond)
				for time.Now().Before(deadline) {
					page, _ := s.Observe(admission.Request, int64(len(events)), 256, 65536, max(1, time.Until(deadline).Milliseconds()))
					for _, e := range page.Events {
						events = append(events, e)
						if want(e) {
							return &e
						}
					}
				}
				return nil
			}
			if read(testWait, isText) == nil {
				t.Fatal("no text arrived while the proof was pending")
			}
			if end := read(300, isEnd); end != nil {
				t.Fatalf("the turn ended %s before the proof", end.End.Outcome)
			}
			pp.write(t, proof)
			end := read(testWait, isEnd)
			calls := 0
			for _, e := range events {
				if e.Part != nil && e.Part.Kind == wire.ChatPartKindToolCall {
					calls++
				}
			}
			switch {
			case end == nil:
				t.Fatal("no end after the proof")
			case proof == 'p' && (end.End.Outcome != wire.ChatResultOutcomeCompleted || calls != 1):
				t.Fatalf("after p: %+v with %d tool calls, want completed with one", end.End, calls)
			case proof == 'd' && (end.End.Outcome != wire.ChatResultOutcomeFailed || end.End.Cause != ProofFailed || calls != 0):
				t.Fatalf("after d: %+v with %d tool calls, want failed %s with none", end.End, calls, ProofFailed)
			}
		})
	}
}

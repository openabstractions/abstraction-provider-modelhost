package host

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// storedTexts is a stand-in for the runtime's sealed store: content by
// digest, read in pieces, counting the readers still open.
type storedTexts struct {
	mu      sync.Mutex
	objects map[string][]byte
	open    atomic.Int32
	closed  chan struct{}
}

// waitClosed waits until no stored reader is open, or the test ends.
func (s *storedTexts) waitClosed(t *testing.T) {
	for s.open.Load() != 0 {
		select {
		case <-s.closed:
		case <-t.Context().Done():
			t.Fatalf("%d stored readers stay open", s.open.Load())
		}
	}
}

func (s *storedTexts) put(b []byte) string {
	sum := sha256.Sum256(b)
	d := "sha256:" + hex.EncodeToString(sum[:])
	s.mu.Lock()
	s.objects[d] = b
	s.mu.Unlock()
	return d
}

func (s *storedTexts) Open(_ context.Context, digest string) (io.ReadCloser, error) {
	s.mu.Lock()
	b, ok := s.objects[digest]
	s.mu.Unlock()
	if !ok {
		return nil, errStoreLacksContent
	}
	s.open.Add(1)
	return &storedReader{r: bytes.NewReader(b), done: &s.open, closed: s.closed}, nil
}

type storedReader struct {
	r      *bytes.Reader
	done   *atomic.Int32
	closed chan struct{}
	ended  bool
}

func (r *storedReader) Read(p []byte) (int, error) { return r.r.Read(p) }
func (r *storedReader) Close() error {
	if !r.ended {
		r.ended = true
		r.done.Add(-1)
		select {
		case r.closed <- struct{}{}:
		default:
		}
	}
	return nil
}

// fnv is FNV-1a 64 over the bytes the engine should read on texts.
type fnv struct{ hash, length uint64 }

func (f *fnv) Write(p []byte) (int, error) {
	if f.hash == 0 {
		f.hash = 1469598103934665603
	}
	for _, b := range p {
		f.hash = (f.hash ^ uint64(b)) * 1099511628211
	}
	f.length += uint64(len(p))
	return len(p), nil
}

// TestChatEngineStoredStream sends a chat of 80 MiB, past every limit a
// request had, as stored message lists, a 3 MiB stored tool result and a
// 100 KiB stored tool call, through ChatService to the C++ stand-in engine:
// the engine reads every texts byte equal, counts every message and history
// call, and returns 17 calls on tool_calls, the last with 100 KiB of
// arguments. A cancel in the middle of the texts stream ends the turn and
// closes every stored reader.
func TestChatEngineStoredStream(t *testing.T) {
	ch := startChatEngine(t)
	store := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	want := &fnv{}
	tool := wire.ChatTool{Name: "stream", Description: "streams", Parameters: `{"type":"object"}`}
	io.WriteString(want, tool.Description+tool.Parameters)
	piece := strings.Repeat("abcdefgh", 300<<10>>3)
	var lists []string
	var list [][]byte
	var listBytes int
	messages, calls := 0, 0
	flush := func() {
		if len(list) > 0 {
			lists = append(lists, store.put(append(append([]byte("["), bytes.Join(list, []byte(","))...), ']')))
			list, listBytes = nil, 0
		}
	}
	add := func(m wire.ChatMessage, texts ...string) {
		enc := wire.EncodeChatMessageAt(&m, 1)
		if listBytes+len(enc)+2 > storedListMax {
			flush()
		}
		list = append(list, enc)
		listBytes += len(enc) + 1
		messages++
		for _, s := range texts {
			io.WriteString(want, s)
		}
	}
	for total := 0; total < 80<<20; total += len(piece) {
		text := fmt.Sprintf("%d:%s", messages, piece)
		add(wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}, text)
	}
	args := `{"q":"` + strings.Repeat("z", 100<<10) + `"}`
	result := strings.Repeat("r", 3<<20)
	call := wire.ChatMessage{Role: wire.RoleAssistant, Parts: []wire.ChatInputPart{
		{Kind: wire.PartKindToolCall, CallID: "h1", Name: "look", Digest: store.put([]byte(args))},
		{Kind: wire.PartKindToolCall, CallID: "h2", Name: "look", Arguments: "{}"},
	}}
	add(call, args)
	calls += 2
	add(wire.ChatMessage{Role: wire.RoleTool, Parts: []wire.ChatInputPart{{Kind: wire.PartKindToolResult, CallID: "h1", Digest: store.put([]byte(result))}}}, result)
	flush()
	content := wire.ChatContentV4{
		MessageLists: lists,
		Messages:     []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "and now?"}}}},
		Tools:        []wire.ChatTool{tool},
	}
	io.WriteString(want, "and now?")
	messages++

	s := &ChatService{Context: t.Context(), Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Stored: store.Open}, Server: "modelhost"}
	run := func(key string, stop func()) []wire.ChatEvent {
		window, _ := s.GetHistoryWindow()
		admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: key, HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content})
		if admission.Outcome != wire.ChatStartOutcomeAccepted {
			t.Fatalf("start: %+v", admission)
		}
		if stop != nil {
			s.Cancel(admission.Request)
		}
		var events []wire.ChatEvent
		for page := (wire.ChatPage{}); !page.AtEnd; {
			page, _ = s.Observe(admission.Request, int64(len(events)), 256, 1<<20, 30000)
			if page.Outcome != wire.PageOutcomePage {
				t.Fatalf("observe: %+v", page)
			}
			events = append(events, page.Events...)
		}
		return events
	}

	events := run("whole", nil)
	var text string
	var got []string
	for _, e := range events {
		if e.Part != nil && e.Part.Kind == wire.ChatPartKindText {
			text += e.Part.Text
		}
		if e.Part != nil && e.Part.Kind == wire.ChatPartKindToolCall {
			got = append(got, e.Part.CallID+":"+fmt.Sprint(len(e.Part.Arguments)))
		}
	}
	if expect := fmt.Sprintf("%d %d %d %d", messages, calls, want.length, want.hash); text != expect {
		t.Fatalf("the engine read %q, want %q", text, expect)
	}
	if len(got) != 17 || got[16] != fmt.Sprintf("s17:%d", 100*1024) {
		t.Fatalf("tool calls %v", got)
	}
	if end := events[len(events)-1].End; end == nil || end.Outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("end %+v", events[len(events)-1])
	}
	store.waitClosed(t)

	// A cancel right after Start, while the texts stream runs, ends the turn
	// cancelled and frees every stored reader.
	cancelled := run("cancel", func() {})
	if end := cancelled[len(cancelled)-1].End; end == nil || end.Outcome != wire.ChatResultOutcomeCancelled {
		t.Fatalf("cancelled end %+v", cancelled[len(cancelled)-1])
	}
	store.waitClosed(t)
}

// TestChatEngineSlowEngineHoldsAWindow sends a 64 MiB stored chat to a
// stand-in engine that reads slowly: the host sends only as the engine
// takes its chunks, so the engine's peak memory stays far below the chat.
func TestChatEngineSlowEngineHoldsAWindow(t *testing.T) {
	ch := startChatEngine(t)
	store := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	piece := strings.Repeat("s", 300<<10)
	var lists []string
	var want int
	for want < 64<<20 {
		m := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: piece}}}
		enc := wire.EncodeChatMessageAt(&m, 1)
		lists = append(lists, store.put([]byte("["+string(enc)+","+string(enc)+","+string(enc)+"]")))
		want += 3 * len(piece)
	}
	tool := wire.ChatTool{Name: "slow", Description: "d", Parameters: "{}"}
	want++ // the inline "?"; the engine skips the tool texts
	content := wire.ChatContentV4{MessageLists: lists, Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "?"}}}}, Tools: []wire.ChatTool{tool}}
	s := &ChatService{Context: t.Context(), Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Stored: store.Open}, Server: "modelhost"}
	window, _ := s.GetHistoryWindow()
	admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: "slow", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var text string
	var n int64
	for page := (wire.ChatPage{}); !page.AtEnd; {
		page, _ = s.Observe(admission.Request, n, 256, 1<<20, 30000)
		n += int64(len(page.Events))
		for _, e := range page.Events {
			if e.Part != nil && e.Part.Kind == wire.ChatPartKindText {
				text += e.Part.Text
			}
		}
	}
	var length, base, peak int
	if _, err := fmt.Sscan(text, &length, &base, &peak); err != nil || length != want {
		t.Fatalf("the engine answered %q, want %d bytes", text, want)
	}
	t.Logf("a 64 MiB chat to a slow engine: engine peak %d MiB, %d MiB at the handler's start", peak, base)
	// Each input stream (messages, texts, calls) may hold one frame's bytes
	// unacknowledged; the engine's reader holds no more than two frames each.
	const inputs, frameMiB = 3, 1
	if peak-base > 2*inputs*frameMiB {
		t.Fatalf("the slow engine grew %d MiB while reading a 64 MiB chat; its input queue held more than two frames per stream", peak-base)
	}
}

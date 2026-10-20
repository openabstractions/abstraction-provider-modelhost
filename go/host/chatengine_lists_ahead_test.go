package host

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// gatedStore answers each open only once the test releases it, and records
// how many opens were waiting at once.
type gatedStore struct {
	*storedTexts
	mu      sync.Mutex
	waiting int
	most    int
	gate    chan struct{}
	failing string
}

func (s *gatedStore) Open(ctx context.Context, digest string) (io.ReadCloser, error) {
	s.mu.Lock()
	s.waiting++
	s.most = max(s.most, s.waiting)
	s.mu.Unlock()
	defer func() { s.mu.Lock(); s.waiting--; s.mu.Unlock() }()
	select {
	case <-s.gate:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if digest == s.failing {
		return nil, errors.New("storage went away")
	}
	return s.storedTexts.Open(ctx, digest)
}

func listsOf(store *storedTexts, n int) ([]string, []string) {
	var digests, texts []string
	for i := range n {
		text := fmt.Sprintf("list %d", i)
		m := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}
		digests = append(digests, store.put(append(append([]byte("["), wire.EncodeChatMessageAt(&m, 1)...), ']')))
		texts = append(texts, text)
	}
	return digests, texts
}

// Later lists are opened while earlier ones are handed out, the messages
// keep the lists' order, and a later list's error comes only at its turn.
func TestChatEngineReadsListsAheadInOrder(t *testing.T) {
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, want := listsOf(texts, 12)
	store := &gatedStore{storedTexts: texts, gate: make(chan struct{}), failing: digests[9]}
	go func() {
		for {
			select {
			case store.gate <- struct{}{}:
			case <-t.Context().Done():
				return
			}
		}
	}()
	turn := ChatEngineTurn{Stored: store.Open}
	var got []string
	err := turn.eachMessage(t.Context(), wire.ChatContentV4{MessageLists: digests}, nil, func(m *wire.ChatMessage, _ bool) error {
		got = append(got, m.Parts[0].Text)
		return nil
	})
	if !errors.Is(err, errStoredUnavailable) {
		t.Fatalf("the failing tenth list answered %v", err)
	}
	if fmt.Sprint(got) != fmt.Sprint(want[:9]) {
		t.Fatalf("messages %v, want the first nine lists in order", got)
	}
	texts.waitClosed(t)
	store.mu.Lock()
	defer store.mu.Unlock()
	if store.waiting != 0 {
		t.Fatalf("%d list reads outlived the turn", store.waiting)
	}
}

// A consumer waiting for lists has more than one read in flight.
func TestChatEngineListReadsOverlap(t *testing.T) {
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, _ := listsOf(texts, 8)
	store := &gatedStore{storedTexts: texts, gate: make(chan struct{})}
	turn := ChatEngineTurn{Stored: store.Open}
	done := make(chan error, 1)
	go func() {
		done <- turn.eachMessage(t.Context(), wire.ChatContentV4{MessageLists: digests}, nil, func(*wire.ChatMessage, bool) error { return nil })
	}()
	// Nothing is released until two opens wait together.
	for {
		store.mu.Lock()
		w := store.waiting
		store.mu.Unlock()
		if w >= 2 {
			break
		}
		if t.Context().Err() != nil {
			t.Fatal("the turn never had two list reads in flight")
		}
	}
	close(store.gate)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

// A turn cancelled while lists are read leaves no reader behind.
func TestChatEngineCancelledTurnLeavesNoListReader(t *testing.T) {
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, _ := listsOf(texts, 8)
	store := &gatedStore{storedTexts: texts, gate: make(chan struct{})}
	close(store.gate)
	ctx, cancel := context.WithCancel(t.Context())
	turn := ChatEngineTurn{Stored: store.Open}
	first := true
	err := turn.eachMessage(ctx, wire.ChatContentV4{MessageLists: digests}, nil, func(*wire.ChatMessage, bool) error {
		if first {
			first = false
			cancel()
		}
		return nil
	})
	if !errors.Is(err, context.Canceled) && !errors.Is(err, errStoredUnavailable) {
		t.Fatalf("the cancelled turn answered %v", err)
	}
	texts.waitClosed(t)
	store.mu.Lock()
	defer store.mu.Unlock()
	if store.waiting != 0 {
		t.Fatalf("%d list reads outlived the cancelled turn", store.waiting)
	}
}

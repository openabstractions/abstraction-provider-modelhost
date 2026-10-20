package host

import (
	"context"
	"io"
	"sync/atomic"
	"testing"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// lateList is how long every eighth list's open waits, so that it heads the
// window while the lists behind it arrive; the others open at once.
const lateList = 20 * time.Millisecond

// slowMessage is how long the turn takes to use one message: slower than an
// open, so arrived lists wait behind it as they do behind a busy engine.
const slowMessage = 2 * time.Millisecond

// The lists read ahead and not yet used never exceed the turn's share of
// its read budget, however late the head of the window is.
func TestListsAheadStayInsideTheShare(t *testing.T) {
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, _ := listsOf(texts, 96)
	late := map[string]bool{}
	for i, d := range digests {
		late[d] = i%8 == 0
	}
	var opened, used, most atomic.Int64
	open := func(ctx context.Context, digest string) (io.ReadCloser, error) {
		if n := opened.Add(1) - used.Load(); n > most.Load() {
			most.Store(n)
		}
		if late[digest] {
			time.Sleep(lateList)
		}
		return texts.Open(ctx, digest)
	}
	const share = 4
	turn := ChatEngineTurn{Stored: open, Reads: NewContentBudget(share)}
	ctx, _, leave := turn.joinReads(t.Context())
	defer leave()
	err := turn.eachMessage(ctx, wire.ChatContentV4{MessageLists: digests}, nil, func(*wire.ChatMessage, bool) error {
		time.Sleep(slowMessage)
		used.Add(1)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	// One open may start after the window's last use and before the next.
	if got := most.Load(); got > share+1 {
		t.Fatalf("%d lists were opened and not used with a share of %d", got, share)
	}
	texts.waitClosed(t)
}

// Two turns that join halfway cut the first turn's share of a 12-call
// budget to 4; the lists it reads ahead narrow to the new share.
func TestListsAheadFollowAShrinkingShare(t *testing.T) {
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, _ := listsOf(texts, 96)
	late := map[string]bool{}
	for i, d := range digests {
		late[d] = i%8 == 0
	}
	const total, shrinkAt = 12, 40
	budget := NewContentBudget(total)
	var opened, used, most atomic.Int64
	open := func(ctx context.Context, digest string) (io.ReadCloser, error) {
		n := opened.Add(1)
		if u := used.Load(); u > shrinkAt+total {
			if o := n - u; o > most.Load() {
				most.Store(o)
			}
		}
		if late[digest] {
			time.Sleep(lateList)
		}
		return texts.Open(ctx, digest)
	}
	turn := ChatEngineTurn{Stored: open, Reads: budget}
	ctx, _, leave := turn.joinReads(t.Context())
	defer leave()
	err := turn.eachMessage(ctx, wire.ChatContentV4{MessageLists: digests}, nil, func(*wire.ChatMessage, bool) error {
		time.Sleep(slowMessage)
		if used.Add(1) == shrinkAt {
			for range 2 {
				_, _, other := budget.join(t.Context())
				t.Cleanup(other)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := most.Load(); got > total/3+1 {
		t.Fatalf("%d lists were opened and not used after the share fell to %d", got, total/3)
	}
	texts.waitClosed(t)
}

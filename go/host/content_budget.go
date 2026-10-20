package host

import (
	"context"
	"github.com/openabstractions/abstraction-identity/go/budget"
	"sync"

	framing "github.com/openabstractions/abstraction-identity/go/abstraction/ipc/framing"
)

// ContentBudget is a process's calls in flight on its content channel, shared
// by the turns reading now. Each turn may hold an equal share; one turn alone
// may hold all of it. A turn over its share takes no new slot, so a turn that
// joins gets its share as the others finish reads.
type ContentBudget struct {
	total int
	mu    sync.Mutex
	used  int
	turns int
	most  int
	wake  chan struct{}
}

// NewContentBudget answers a budget of total calls at once.
func NewContentBudget(total int) *ContentBudget {
	return &ContentBudget{total: max(total, 1), wake: make(chan struct{})}
}

// contentReads is the content channel's own limit of calls at once: the model
// host holds one content channel.
var contentReads = NewContentBudget(int(framing.ChannelCallsInFlight))

// join counts a turn in until leave; its reads under the returned context take
// their slots from its share.
func (b *ContentBudget) join(ctx context.Context) (context.Context, *turnSlots, func()) {
	b.mu.Lock()
	b.turns++
	b.mu.Unlock()
	s := &turnSlots{b: b}
	return budget.WithCalls(ctx, s), s, func() {
		b.mu.Lock()
		b.turns--
		b.signalLocked()
		b.mu.Unlock()
	}
}

func (b *ContentBudget) signalLocked() {
	close(b.wake)
	b.wake = make(chan struct{})
}

// turnSlots is one turn's draw on a ContentBudget.
type turnSlots struct {
	b    *ContentBudget
	held int
	// one holds the turn to one call at a time.
	one bool
}

func (s *turnSlots) shareLocked() int {
	if s.one {
		return 1
	}
	return max(s.b.total/max(s.b.turns, 1), 1)
}

func (s *turnSlots) freeLocked() bool {
	return s.b.used < s.b.total && s.held < s.shareLocked()
}

// Share answers the calls the turn may have in flight now.
func (s *turnSlots) Share() int {
	s.b.mu.Lock()
	defer s.b.mu.Unlock()
	return s.shareLocked()
}

func (s *turnSlots) takeLocked() {
	s.b.used++
	s.b.most = max(s.b.most, s.b.used)
	s.held++
}

func (s *turnSlots) Take(ctx context.Context) error {
	for {
		s.b.mu.Lock()
		if s.freeLocked() {
			s.takeLocked()
			s.b.mu.Unlock()
			return nil
		}
		wake := s.b.wake
		s.b.mu.Unlock()
		select {
		case <-wake:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (s *turnSlots) TryTake() bool {
	s.b.mu.Lock()
	defer s.b.mu.Unlock()
	if !s.freeLocked() {
		return false
	}
	s.takeLocked()
	return true
}

func (s *turnSlots) Give() {
	s.b.mu.Lock()
	s.b.used--
	s.held--
	s.b.signalLocked()
	s.b.mu.Unlock()
}

func (s *turnSlots) Free() bool {
	s.b.mu.Lock()
	defer s.b.mu.Unlock()
	return s.freeLocked()
}

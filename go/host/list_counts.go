package host

import (
	"unsafe"

	"github.com/openabstractions/abstraction-facade/go-core/bydigest"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine/base"
)

// ListCounts keeps, by list digest, the records planning a stored list made:
// its messages with their byte counts, and its tool calls. The records follow
// from the list's bytes alone, which its digest names. It holds a bounded
// number of bytes of records, counted by what each entry takes, and forgets
// the least recently used list first.
type ListCounts = bydigest.Remembered[*listCount]

// NewListCounts answers an empty ListCounts holding at most limit bytes.
func NewListCounts(limit int64) *ListCounts { return bydigest.New[*listCount](limit) }

// listCountsLimit is a thousandth of the engine's resident memory, or one
// frame when it is unknown.
func listCountsLimit(loaded *base.Loaded) int64 {
	var resident int64
	if loaded != nil {
		for _, d := range loaded.Resident {
			resident += d.Used
		}
	}
	if resident <= 0 {
		return storedListMax
	}
	// A cost nobody notices beside the engine, growing with what it can hold.
	return resident / 1000
}

type listCount struct {
	messages []*engine.Message
	calls    []*engine.ToolCall
}

// size is what c takes in memory.
func (c *listCount) size() int64 {
	n := int64(unsafe.Sizeof(*c)) + int64(len("sha256:")+64)
	n += int64(cap(c.messages)+cap(c.calls)) * int64(unsafe.Sizeof(uintptr(0)))
	for _, m := range c.messages {
		n += int64(unsafe.Sizeof(*m)) + int64(len(m.ToolCallID))
		if m.CallCount != nil {
			n += int64(unsafe.Sizeof(*m.CallCount))
		}
	}
	for _, call := range c.calls {
		n += int64(unsafe.Sizeof(*call)) + int64(len(call.ID)+len(call.Name)+len(call.Arguments))
		if call.ArgumentsBytes != nil {
			n += int64(unsafe.Sizeof(*call.ArgumentsBytes))
		}
	}
	return n
}

type planMark struct{ messages, calls, media int }

// listHooks lets eachMessage hand a known list over whole and report where
// each read list starts and ends.
type listHooks struct {
	known func(digest string) bool
	use   func(digest string)
	start func(digest string)
	done  func(digest string)
}

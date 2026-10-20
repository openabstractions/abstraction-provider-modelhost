package host

import (
	"context"
	"sync"
	"time"

	res "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

// grantNotes is the lease service the holder calls, keeping the lease it
// last labelled with each model's name. The holder labels a lease with the
// model's name (Options.Label) as soon as Acquire grants it, before it
// starts the engine (holder loadLocked; resource RES-L10). An engine's
// launch reads the lease it starts under there and names it in its borrow
// as resource_lease, so model residency joins it to the model's lease
// groups (storage STO-N8; provider kit KIT-MR14).
type grantNotes struct {
	Leases
	mu       sync.Mutex
	labelled map[string]string
}

// Label notes lease under text, then labels it.
func (g *grantNotes) Label(lease, text string) (res.LeaseChange, error) {
	g.mu.Lock()
	g.labelled[text] = lease
	g.mu.Unlock()
	return g.Leases.Label(lease, text)
}

// AcquireWatched reports the acquire's waiting word through the lease
// service when it offers the word, and is a plain Acquire otherwise
// (resource RES-L8).
func (g *grantNotes) AcquireWatched(ctx context.Context, resource string, amount int64, wait time.Duration, onWord func(string)) (res.AcquireResult, error) {
	if watched, ok := g.Leases.(holder.WatchedLeases); ok {
		return watched.AcquireWatched(ctx, resource, amount, wait, onWord)
	}
	return g.Leases.Acquire(resource, amount, wait)
}

// lease is the lease last labelled name, "" for none.
func (g *grantNotes) lease(name string) string {
	if g == nil {
		return ""
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.labelled[name]
}

// tableReader is the holder's own table read (holder tableReader).
type tableReader interface {
	Holders(string, bool) (res.ResourceState, error)
}

// noteLeases wraps l in grantNotes and keeps each optional service l
// offers the holder, the no-yield acquire and the table read, so the
// holder's choices are the ones it makes over l.
func noteLeases(l Leases) (Leases, *grantNotes) {
	g := &grantNotes{Leases: l, labelled: map[string]string{}}
	free, isFree := l.(holder.FreeLeases)
	table, isTable := l.(tableReader)
	switch {
	case isFree && isTable:
		return struct {
			*grantNotes
			holder.FreeLeases
			tableReader
		}{g, free, table}, g
	case isFree:
		return struct {
			*grantNotes
			holder.FreeLeases
		}{g, free}, g
	case isTable:
		return struct {
			*grantNotes
			tableReader
		}{g, table}, g
	}
	return g, g
}

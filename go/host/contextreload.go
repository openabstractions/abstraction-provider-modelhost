package host

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/openabstractions/abstraction-resource/go/holder"
)

// contextState is the model host's side of decision D's reload (2026-11-08).
// loaded is the context plan each loaded name runs; stale names a loaded
// model whose family's chosen context changed, unloaded once no request uses
// it so the next request loads at the new size.
type contextState struct {
	mu     sync.Mutex
	loaded map[string]enginePlan
	stale  map[string]bool
	// pending wakes contextLoop when a change leaves a stale model in use.
	pending chan struct{}
}

// pendingSignal is the channel that wakes contextLoop.
func (c *contextState) pendingSignal() chan struct{} {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pending == nil {
		c.pending = make(chan struct{}, 1)
	}
	return c.pending
}

// staleCount is how many changed models still wait to unload.
func (c *contextState) staleCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.stale)
}

// recordContextLoad keeps the plan name's current launch runs.
func (h *Host) recordContextLoad(name string, plan *enginePlan) {
	c := &h.context
	c.mu.Lock()
	defer c.mu.Unlock()
	if plan == nil {
		delete(c.loaded, name)
		return
	}
	if c.loaded == nil {
		c.loaded = map[string]enginePlan{}
	}
	c.loaded[name] = *plan
}

// LoadedContexts are the per-conversation context each loaded curated model
// runs now: the plan its engine started with. The model host states it on
// Describe beside the resident names. The runtime reports that actual context
// to clients (MODELHOST-H10 and ROUTE-D14). Residency comes from the holder's
// resident list, which takes no component lock: a load holds its component
// lock until the engine is ready, and the runtime's two-second readiness probe
// must finish without waiting for the load (R28 incident in commit 6aa7581b2f).
func (h *Host) LoadedContexts() map[string]int64 {
	resident := map[string]bool{}
	for _, name := range h.Residents() {
		resident[name] = true
	}
	c := &h.context
	c.mu.Lock()
	defer c.mu.Unlock()
	out := map[string]int64{}
	for name, plan := range c.loaded {
		if plan.family != "" && plan.context > 0 && resident[name] {
			out[name] = plan.context
		}
	}
	return out
}

// offerSmallerContext is err, a load of name that did not fit, with the
// next smaller per-conversation size the person may choose for its family.
// The plan is never lowered here: the context drops below the model's only
// by the person's choice (architect ruling BB of 2026-12-03, section 2). Any
// other error, and a plan with no smaller size, is err unchanged.
func (h *Host) offerSmallerContext(name string, err error) error {
	word := WordOf(err)
	if word != EngineDoesNotFit && word != holder.WordInsufficient {
		return err
	}
	c := &h.context
	c.mu.Lock()
	plan, ok := c.loaded[name]
	c.mu.Unlock()
	if !ok || plan.family == "" || plan.smaller <= 0 {
		return err
	}
	if h.loadLogger != nil {
		h.loadLogger.Warn("model context does not fit; a smaller context is offered", "family", plan.family, "model", name,
			"context", plan.context, "slots", plan.slots, "offered_context", plan.smaller)
	}
	return refuse(word, "%v; choose a context of %d tokens per conversation for %s to load it on this computer", err, plan.smaller, name)
}

// ContextChanged tells the host that the person's context for family
// changed. Each loaded model of that family is unloaded once no request uses it; the next request loads it at
// the new size.
func (h *Host) ContextChanged(family string) {
	c := &h.context
	c.mu.Lock()
	for name, plan := range c.loaded {
		if plan.family == family && h.Loaded(name) {
			if c.stale == nil {
				c.stale = map[string]bool{}
			}
			c.stale[name] = true
		}
	}
	c.mu.Unlock()
	h.applyContextChanges()
	if c.staleCount() > 0 {
		select {
		case c.pendingSignal() <- struct{}{}:
		default:
		}
	}
}

// applyContextChanges unloads each stale model that no request uses and
// keeps the others for the next pass.
func (h *Host) applyContextChanges() {
	c := &h.context
	c.mu.Lock()
	names := make([]string, 0, len(c.stale))
	for name := range c.stale {
		names = append(names, name)
	}
	c.mu.Unlock()
	slices.Sort(names)
	for _, name := range names {
		unloaded, busy := h.resources.UnloadIdle(name, "context changed")
		if busy {
			continue
		}
		c.mu.Lock()
		delete(c.stale, name)
		c.mu.Unlock()
		if unloaded && h.loadLogger != nil {
			h.loadLogger.Info("model context changed; unloaded for the next load", "model", name)
		}
	}
}

// contextLoop applies pending context changes each renew interval while a
// changed model is still in use, which is how it unloads once its request
// ends. With no change pending it waits without a timer.
func (h *Host) contextLoop(ctx context.Context) {
	every := h.options.Renew
	if every <= 0 {
		every = DefaultRenew
	}
	pending := h.context.pendingSignal()
	for {
		select {
		case <-ctx.Done():
			return
		case <-pending:
		}
		timer := time.NewTimer(every)
		for h.context.staleCount() > 0 {
			select {
			case <-ctx.Done():
				timer.Stop()
				return
			case <-timer.C:
			}
			h.applyContextChanges()
			timer.Reset(every)
		}
		timer.Stop()
	}
}

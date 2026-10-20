package host

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"sync"
	"sync/atomic"
	"time"

	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

type cacheSlot struct {
	scope     string
	partition string
	busy      bool
	used      uint64
	occupied  bool
	cost      time.Duration
	costKnown bool
	keep      float64
	// persist is set when the conversation's request allowed its prompt
	// to be kept (inference ExecutionCacheScope's mayPersist).
	persist bool
	// saved is the turn, a used value, whose state the store keeps: a
	// conversation saved after its last turn is not written again.
	saved uint64
}

// cacheSlots belongs to one engine launch. In-flight requests keep their slot
// until the response body closes. Equal admitted resident-slot sizes reduce
// GreedyDual-Size to measured refill cost plus the inflation value; no per-state
// byte measurement is invented. No slot identity or plaintext is written to disk.
type cacheSlots struct {
	mu        sync.Mutex
	slots     []cacheSlot
	clock     uint64
	inflation float64
	changed   chan struct{}
}

type cacheSlotLease struct {
	id          int
	reused      bool
	release     func(bool)
	observe     func(time.Duration, bool)
	cachePrompt bool
	evicted     bool
	cause       string
	// displaced is the conversation the slot held for another, which may be
	// kept on disk; it is saved before this lease's request runs, unless the
	// store still keeps its last turn. Nil when the slot held none.
	displaced *heldConversation
}

func newCacheSlots(n int) *cacheSlots {
	return &cacheSlots{slots: make([]cacheSlot, n), changed: make(chan struct{})}
}

func (s *cacheSlots) acquire(ctx context.Context, scope string) (int, bool, func(bool), error) {
	lease, err := s.reserve(ctx, scope)
	if err != nil {
		return 0, false, nil, err
	}
	return lease.id, lease.reused, lease.release, nil
}

func (s *cacheSlots) reserve(ctx context.Context, scope string, partitions ...string) (*cacheSlotLease, error) {
	partition := ""
	if len(partitions) > 0 {
		partition = partitions[0]
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		s.mu.Lock()
		chosen, matching := -1, false
		for i, slot := range s.slots {
			if scope != "" && slot.scope == scope && slot.partition == partition {
				chosen, matching = i, true
				break
			}
			if !slot.busy && (chosen < 0 || cacheSlotLess(slot, s.slots[chosen])) {
				chosen = i
			}
		}
		if chosen >= 0 && !s.slots[chosen].busy {
			lease := s.takeLocked(chosen, scope, partition, matching)
			s.mu.Unlock()
			return lease, nil
		}
		changed := s.changed
		s.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// takeLocked gives the caller slot chosen for scope and partition. s.mu is
// held by the caller and stays held.
func (s *cacheSlots) takeLocked(chosen int, scope, partition string, matching bool) *cacheSlotLease {
	s.clock++
	previous := s.slots[chosen]
	if !matching && previous.occupied {
		s.inflation = max(s.inflation, previous.keep)
	}
	current := cacheSlot{scope: scope, partition: partition, busy: true, used: s.clock, occupied: true, keep: s.inflation}
	if matching {
		current.cost, current.costKnown = previous.cost, previous.costKnown
		current.keep += float64(current.cost)
	}
	s.slots[chosen] = current
	epoch := s.clock
	var once sync.Once
	var lease *cacheSlotLease
	lease = &cacheSlotLease{id: chosen, reused: matching, cachePrompt: partition != "" && (!previous.occupied || previous.partition == partition), evicted: previous.scope != "" && !matching, cause: "not_resident"}
	if !matching && previous.occupied && previous.persist && previous.scope != "" && previous.partition != "" {
		lease.displaced = &heldConversation{id: chosen, scope: previous.scope, partition: previous.partition, turn: previous.used, saved: previous.saved == previous.used}
	}
	switch {
	case partition == "":
		lease.cause = "missing_partition"
	case matching:
		lease.cause = "resident"
	case previous.occupied && previous.partition != partition:
		lease.cause = "program_change"
	case scope == "":
		lease.cause = "unlabelled"
	}
	lease.observe = func(elapsed time.Duration, miss bool) {
		if elapsed < 0 {
			return
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		slot := &s.slots[chosen]
		if !slot.busy || slot.used != epoch {
			return
		}
		// Warm hits refresh recency with the saved refill cost; their
		// cheap latency never replaces a long conversation's cost.
		if miss {
			slot.cost, slot.costKnown = elapsed, true
		}
		slot.keep = s.inflation + float64(slot.cost)
	}
	lease.release = func(complete bool) {
		once.Do(func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			s.slots[chosen].busy = false
			// A canceled or failed request on a slot that held only its own
			// program's prompts leaves only that program's tokens there,
			// whatever the engine finished: the conversation keeps its slot
			// and its next turn reuses the prefix the engine still holds
			// (an interrupted OpenCode turn). A failure on a slot that held
			// another program may have left that program's tokens, so it
			// keeps no evidence.
			if !complete && !lease.cachePrompt {
				s.slots[chosen].scope = ""
				s.slots[chosen].partition = ""
				s.slots[chosen].cost, s.slots[chosen].costKnown = 0, false
			}
			s.slots[chosen].keep = s.inflation + float64(s.slots[chosen].cost)
			close(s.changed)
			s.changed = make(chan struct{})
		})
	}
	return lease
}

// setPersist records whether the conversation lease holds may be kept on
// disk; it applies only while that lease still holds the slot.
func (s *cacheSlots) setPersist(lease *cacheSlotLease, persist bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot := &s.slots[lease.id]; slot.busy {
		slot.persist = persist
	}
}

// heldConversation is one resident conversation a stopping engine saves.
type heldConversation struct {
	id               int
	scope, partition string
	// turn is the slot's used value when it was listed; saved is set when
	// the store was given that turn's state.
	turn  uint64
	saved bool
}

// persisted are the idle slots holding a conversation that may be kept.
// forgetPersisted keeps every conversation the engine holds now from being
// saved: Clear removed what was saved, and a running request keeps its
// context without being saved later.
func (s *cacheSlots) forgetPersisted() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.slots {
		s.slots[i].persist = false
	}
}

func (s *cacheSlots) persisted() []heldConversation {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []heldConversation
	for i, slot := range s.slots {
		if slot.occupied && !slot.busy && slot.persist && slot.scope != "" && slot.partition != "" {
			out = append(out, heldConversation{id: i, scope: slot.scope, partition: slot.partition, turn: slot.used, saved: slot.saved == slot.used})
		}
	}
	return out
}

// markSaved records that the store keeps held's state, while the slot
// still holds that turn.
func (s *cacheSlots) markSaved(held heldConversation) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot := &s.slots[held.id]; slot.used == held.turn && !slot.busy {
		slot.saved = held.turn
	}
}

// errSlotHeld is a title request on an engine whose resident slots all hold
// a conversation or are its only slot; running it would evict that
// conversation's prompt cache. The guard moves it to another model
// (titleElsewhere) or answers 503.
var errSlotHeld = errors.New("modelhost: every resident cache slot holds a conversation")

// reserveSide reserves a slot for a title request, which carries no
// conversation. It takes only a slot holding no conversation: one an earlier
// title request used, else the highest-numbered empty slot (conversations
// take the lowest). An engine with one slot keeps it for its conversation,
// since an unpinned prefix warm may hold it, unless only is set: a title
// moved to this engine may take its only slot when no conversation holds it.
// With no such slot it answers errSlotHeld at once; a busy candidate is
// waited for.
func (s *cacheSlots) reserveSide(ctx context.Context, partition string, only bool) (*cacheSlotLease, error) {
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		s.mu.Lock()
		chosen, waiting := -1, false
		if len(s.slots) > 1 || only {
			for i := len(s.slots) - 1; i >= 0; i-- {
				slot := s.slots[i]
				if slot.scope != "" {
					continue
				}
				if slot.busy {
					waiting = true
					continue
				}
				if chosen < 0 || slot.occupied && !s.slots[chosen].occupied {
					chosen = i
				}
			}
		}
		if chosen >= 0 {
			lease := s.takeLocked(chosen, "", partition, false)
			s.mu.Unlock()
			return lease, nil
		}
		if !waiting {
			s.mu.Unlock()
			return nil, errSlotHeld
		}
		changed := s.changed
		s.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// cacheSlotLess orders eviction victims: an empty slot, then a slot no
// conversation holds (a title's, an unlabelled request's or a failed one's),
// then the conversation with the least keep value.
func cacheSlotLess(a, b cacheSlot) bool {
	if a.occupied != b.occupied {
		return !a.occupied
	}
	if (a.scope == "") != (b.scope == "") {
		return a.scope == ""
	}
	if a.keep != b.keep {
		return a.keep < b.keep
	}
	return a.used < b.used
}

func (h *Host) prepareCacheRequest(ctx context.Context, host, path string, raw []byte) ([]byte, func(bool), error) {
	scope, affinity, _ := inference.ExecutionCacheScope(ctx)
	partition := inference.ExecutionCachePartition(ctx)
	if !affinity || partition == "" {
		scope = ""
	}
	use, _ := inference.ExecutionUse(ctx)
	return h.prepareScopedCacheRequest(ctx, host, path, raw, scope, partition, use)
}

func (h *Host) prepareScopedCacheRequest(ctx context.Context, host, path string, raw []byte, scope, partition string, uses ...wire.ChatUse) ([]byte, func(bool), error) {
	if path != "/v1/chat/completions" {
		return raw, nil, nil
	}
	h.engineMu.Lock()
	p := h.engines[host]
	var slots *cacheSlots
	var settings requestSettings
	var prompts *enginePrompts
	if p != nil {
		prompts = p.prompts
		slots = p.cacheSlots
		if len(uses) != 0 {
			settings = p.requestSettings[uses[0].String()]
		}
	}
	h.engineMu.Unlock()
	if slots == nil {
		if len(settings.ChatTemplateKwargs) != 0 || bytes.Contains(raw, []byte(`"reasoning_effort"`)) {
			var body map[string]any
			if err := json.Unmarshal(raw, &body); err != nil {
				return nil, nil, err
			}
			mergeRequestSettings(body, settings)
			passReasoning(body)
			out, err := encodeJSON(body)
			return out, nil, err
		}
		return raw, nil, nil
	}
	// A title request carries no conversation; it runs beside the resident
	// conversations and never in their slot (CC-OPENCODE-TITLE-MODEL).
	var lease *cacheSlotLease
	var err error
	if len(uses) != 0 && uses[0] == wire.ChatUseTitle {
		// A title moved to this engine (titleElsewhere) may take its only
		// slot; a title on its own model's engine leaves that to the chat.
		moved, _ := ctx.Value(titleMovedKey{}).(bool)
		lease, err = slots.reserveSide(ctx, partition, moved)
	} else {
		lease, err = slots.reserve(ctx, scope, partition)
	}
	if err != nil {
		return nil, nil, err
	}
	// The conversation the slot held for another is saved before the slot
	// serves this request. The save is the engine's: a caller that gives
	// up meanwhile does not cut it short.
	if held := lease.displaced; held != nil && prompts != nil {
		saving, cancel := p.serving()
		h.saveConversation(saving, host, p, *held)
		cancel()
	}
	// A conversation's request that takes a slot not holding it first gets
	// back what the persisted prompt cache kept of it.
	if _, _, persist := inference.ExecutionCacheScope(ctx); scope != "" && partition != "" && (len(uses) == 0 || uses[0] != wire.ChatUseTitle) {
		slots.setPersist(lease, persist)
		if persist && !lease.reused && prompts != nil {
			h.restorePrompt(ctx, "http://"+host, prompts, lease.id, prompts.key("conversation", partition, scope, ""))
		}
	}
	var once sync.Once
	release := func(complete bool) {
		once.Do(func() {
			observation := inference.ExecutionObservation{Restore: "miss", Cause: lease.cause, Evicted: lease.evicted}
			if lease.reused {
				observation.Restore = "hit"
			}
			if !complete {
				observation.Restore, observation.Cause = "miss", "request_failed"
			}
			if cost := inference.ReportExecutionObservation(ctx, observation); complete && cost != nil && *cost <= int64((1<<63-1)/time.Millisecond) {
				lease.observe(time.Duration(*cost)*time.Millisecond, !lease.reused)
			}
			lease.release(complete)
		})
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		release(false)
		return nil, nil, err
	}
	body["id_slot"], body["cache_prompt"] = lease.id, lease.cachePrompt
	mergeRequestSettings(body, settings)
	passReasoning(body)
	out, err := encodeJSON(body)
	if err != nil {
		release(false)
		return nil, nil, err
	}
	return out, release, nil
}

// passReasoning passes a request's reasoning choice to llama.cpp as its
// switch: reasoning_effort "none" turns thinking off. Every other field,
// a named reasoning_budget_tokens included, reaches the engine as sent, and
// a request that names nothing reaches it unchanged.
func passReasoning(body map[string]any) {
	if effort, _ := body["reasoning_effort"].(string); effort == "none" {
		thinkingOff(body)
	}
}

// thinkingOff asks the engine for an answer without a reasoning section:
// llama.cpp reads chat_template_kwargs enable_thinking false as its own
// switch, and a thinking template opens and closes an empty section.
func thinkingOff(body map[string]any) {
	kwargs, _ := body["chat_template_kwargs"].(map[string]any)
	if kwargs == nil {
		kwargs = map[string]any{}
	}
	kwargs["enable_thinking"] = false
	body["chat_template_kwargs"] = kwargs
}

func mergeRequestSettings(body map[string]any, settings requestSettings) {
	kwargs, _ := body["chat_template_kwargs"].(map[string]any)
	if kwargs == nil {
		kwargs = map[string]any{}
	}
	for name, value := range settings.ChatTemplateKwargs {
		kwargs[name] = value
	}
	kwargs["preserve_thinking"] = true
	body["chat_template_kwargs"] = kwargs
}

type cacheResponseBody struct {
	io.ReadCloser
	release  func(bool)
	complete bool
	failed   atomic.Bool
	ctx      context.Context
}

func (b *cacheResponseBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err != nil && err != io.EOF {
		b.failed.Store(true)
	}
	return n, err
}
func (b *cacheResponseBody) Close() error {
	err := b.ReadCloser.Close()
	b.release(b.complete && !b.failed.Load() && err == nil && b.ctx.Err() == nil)
	return err
}

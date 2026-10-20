package host

import (
	"context"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	res "github.com/openabstractions/abstraction-resource/go/client"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
)

// idleClock is a host clock the test moves forward.
type idleClock struct{ offset atomic.Int64 }

var idleEpoch = time.Date(2026, 11, 10, 9, 0, 0, 0, time.UTC)

func (c *idleClock) now() time.Time          { return idleEpoch.Add(time.Duration(c.offset.Load())) }
func (c *idleClock) advance(d time.Duration) { c.offset.Add(int64(d)) }
func (c *idleClock) adjust(o *Options) {
	o.Now = c.now
	o.Idle = DefaultIdle
	o.Renew = 20 * time.Millisecond
}
func waitIdleSweeps(t *testing.T, h *Host, name string, loaded bool) bool {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if h.Loaded(name) != loaded {
			return false
		}
		time.Sleep(20 * time.Millisecond)
	}
	return true
}

// familyHost is a host whose one model is the curated Qwen3.6 35B, on clock.
func familyHost(t *testing.T, leases *fakeLeases, clock *idleClock) *Host {
	t.Helper()
	requireEnginePeer(t)
	entry := profileEntry(t, modelwire.CatalogUseCode)
	if entry.Family != contextFamily {
		t.Fatalf("curated entry %s", entry.Family)
	}
	return composed(t, leases, func(o *Options) {
		clock.adjust(o)
		o.Engine.cache = nil
		original := o.Source.(fakeSource)
		object := original.objects["fake/tiny"]
		object.Size = entry.DownloadBytes
		original.objects["fake/tiny"] = object
		o.Source = defaultProofSource{Source: original, current: true, proof: content.Object{Locator: object.Locator, Size: object.Size, Modified: "current", Digest: entry.Digest, Evidence: content.EvidenceHashed}}
		o.Capacity = func(context.Context) int64 { return 128 << 30 }
	})
}

// A resident has no idle deadline, curated family or not.
func TestChatHasNoIdleDeadline(t *testing.T) {
	requireEnginePeer(t)
	for _, profile := range []bool{false, true} {
		leases := newFakeLeases()
		clock := &idleClock{}
		var h *Host
		if profile {
			h = familyHost(t, leases, clock)
		} else {
			h = composed(t, leases, clock.adjust)
		}
		if _, err := h.Ensure(t.Context(), "tiny:1b"); err != nil {
			t.Fatal(err)
		}
		go h.Run(t.Context())
		clock.advance(24 * time.Hour)
		if !waitIdleSweeps(t, h, "tiny:1b", true) || !h.resources.Loaded()[0].UnloadAt.IsZero() {
			t.Fatalf("profile=%t: idle eviction or deadline", profile)
		}
	}
}

// A longer idle time changes no yield (MODELHOST-H7), and an idle resident
// holds no wake lease: its only lease is the card.
func TestALongIdleResidentStillYieldsAndHoldsNoWakeLease(t *testing.T) {
	leases := newFakeLeases()
	clock := &idleClock{}
	h := familyHost(t, leases, clock)
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	lease := h.Lease("tiny:1b")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go h.Run(ctx)
	clock.advance(10 * time.Minute)
	if !waitIdleSweeps(t, h, "tiny:1b", true) {
		t.Fatal("unloaded within its idle time")
	}
	leases.mu.Lock()
	resources := slices.Clone(leases.resources)
	amount := leases.amounts[lease]
	leases.mu.Unlock()
	if !slices.Equal(resources, []string{"card:0"}) {
		t.Fatalf("an idle resident acquired %v, want the card alone and no wake lease", resources)
	}
	leases.pending <- res.YieldRequest{ID: "picture", Resource: "card:0", Amount: amount, Reason: "a picture job", Lease: lease}
	deadline := time.Now().Add(10 * time.Second)
	for {
		_, released, answers := leases.counts()
		if !h.Loaded("tiny:1b") && len(released) == 1 && slices.Equal(answers, []string{"picture=yielded"}) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("yield during the long idle time: loaded=%v released=%v answers=%v", h.Loaded("tiny:1b"), released, answers)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

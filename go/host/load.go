package host

import (
	"context"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-resource/go/gpufault"
	"github.com/openabstractions/abstraction-resource/go/holder"
	"sync/atomic"
	"time"
)

// modelLoad owns one bounded attempt independently of its callers' waits.
// The holder owns all process, lease, readiness and yield supervision.
type modelLoad struct {
	done     chan struct{}
	err      error
	waiters  atomic.Int32
	retry    bool
	progress *sharedLoadProgress
	bytes    int64
	started  bool
	readyAt  time.Time
}

// LoadTiming is the Ensure caller's own wait, measured by the host clock. Load
// classification is present when the holder proved readiness during this wait
// or found an existing residency.
// This owner has no page-cache, adoption/lending or cache-restore observation.
type LoadTiming struct {
	Milliseconds int64
	State        string
	Bytes        *int64
}

type loadTimingKey struct{}

// EnsureMeasured preserves Ensure's loading/lifetime owner and returns its
// observations without another resolution, process or resource operation.
func (h *Host) EnsureMeasured(ctx context.Context, name string) (string, LoadTiming, error) {
	return h.ensureMeasured(ctx, name, false)
}

// EnsureSpeculativeMeasured uses the same no-yield loading owner as
// EnsureSpeculative and preserves its observations through execution preparation.
func (h *Host) EnsureSpeculativeMeasured(ctx context.Context, name string) (string, LoadTiming, error) {
	return h.ensureMeasured(ctx, name, true)
}

func (h *Host) ensureMeasured(ctx context.Context, name string, speculative bool) (string, LoadTiming, error) {
	started := h.options.Now()
	var timing LoadTiming
	base, err := h.ensureShared(context.WithValue(ctx, loadTimingKey{}, &timing), name, speculative)
	if elapsed := h.options.Now().Sub(started); elapsed >= 0 {
		timing.Milliseconds = elapsed.Milliseconds()
	}
	return base, timing, err
}

const loadFailureRetry = 30 * time.Second

// resetDuringLoad reports whether the Guard recorded a driver reset within
// its window of a leased load's failure (RES-G2). The reset stops the
// engine through the holder after its record is made, so the record is read
// as it stands, with no wait for a later one: a load that failed for its
// own reason reads its own word at once.
func (h *Host) resetDuringLoad() bool {
	gpu := h.options.GPU
	if gpu == nil {
		return false
	}
	now, cancel := context.WithCancel(context.Background())
	cancel()
	_, reset := gpu.Classify(now, time.Now())
	return reset
}

type modelLoadFailure struct {
	err   error
	until time.Time
}

func (h *Host) logLoad(name, phase, word string, elapsed time.Duration) {
	if h.loadLogger != nil {
		h.loadLogger.Info("model load", "family", name, "phase", phase, "duration_ms", elapsed.Milliseconds(), "result", word)
	}
}

func (h *Host) ensureShared(ctx context.Context, name string, speculative bool) (string, error) {
	waitStarted := time.Now()
	model, ok := h.allow[name]
	if !ok {
		return "", refuse(Unavailable, "no model called %q is hosted here", name)
	}
	if ctx.Err() != nil {
		return "", refuse(Unavailable, "%v", ctx.Err())
	}
	// A loan its lender ended stops the engine at this request, which reads
	// unavailable; the next request loads the model again.
	// A loan whose proof failed was stopped at once, and this request
	// loads the model again.
	if ended, failed := h.loanEndState(name); failed {
		h.resources.Unload(name, "the proof of a part its model read failed")
	} else if ended {
		h.resources.Unload(name, "its lender ended its loan")
		return "", refuse(LoanEnded, "the lender of %s ended its loan; the next request loads it again", name)
	}
	// A request for the model a preparation loads takes its engine over; a
	// request for another model stops the preparation, which unloads.
	if !speculative {
		if h.preparing(name) {
			h.cancelPrepare(errPrepareTakenOver)
		} else {
			h.cancelPrepare(fmt.Errorf("%w: a request for another model", errPrepareCancelled))
		}
	}
	// A request waits here while the model yields at its request boundary
	// (resource RES-L3); a preload never waits behind a yield.
	if !speculative {
		if err := h.resources.Pass(ctx, name); err != nil {
			return "", refuse(Unavailable, "%v", err)
		}
	}
	standing := 0
	if speculative {
		standing = 1
	}
	h.loadMu.Lock()
	if h.loadClosed {
		h.loadMu.Unlock()
		return "", refuse(Unavailable, "model host closed")
	}
	if h.loadCtx == nil {
		h.loadCtx, h.loadCancel = context.WithCancel(context.Background())
		h.loads = make(map[string][2]*modelLoad)
		h.loadFailures = make(map[string]modelLoadFailure)
	}
	if failed, ok := h.loadFailures[name]; ok {
		if h.options.Now().Before(failed.until) {
			h.loadMu.Unlock()
			return "", failed.err
		}
		delete(h.loadFailures, name)
	}
	pair := h.loads[name]
	load := pair[standing]
	created := load == nil
	if load == nil {
		progress := &sharedLoadProgress{}
		if other := pair[1-standing]; other != nil {
			progress = other.progress
		}
		load = &modelLoad{done: make(chan struct{}), progress: progress}
		load.waiters.Add(1)
		pair[standing] = load
		h.loads[name] = pair
		owner, cancel := context.WithCancel(h.loadCtx)
		owner = context.WithValue(owner, modelLoadKey{}, load)
		h.loadWG.Add(1)
		go func() {
			defer h.loadWG.Done()
			defer cancel()
			var amount, charged int64
			var leased atomic.Bool
			started := time.Now()
			h.logLoad(name, "start", "started", 0)
			ensure := func(ctx context.Context, name string, prepare func() (holder.Component, error)) error {
				return h.resources.EnsureWithWaiter(ctx, name, prepare, func() bool { return load.waiters.Load() > 0 })
			}
			if speculative {
				ensure = h.resources.EnsureSpeculative
			}
			err := ensure(owner, name, h.component(owner, name, model, &amount, &charged, &leased))
			reset := err != nil && leased.Load() && h.resetDuringLoad()
			if reset {
				err = refuse(gpufault.WordReset, "the graphics driver reset while %s was loading; the next request loads it again once the driver settles", name)
			} else if err != nil && !speculative {
				// The context stays the model's or the person's; a load that
				// did not fit offers the next smaller size (ruling BB §2).
				err = h.offerSmallerContext(name, h.mapFailure(name, charged, err))
			}
			retry := errors.Is(err, holder.ErrSpeculativeCancelled)
			var failure *holder.Failure
			if speculative && errors.As(err, &failure) && failure.Word() == holder.WordHeld {
				err = refuse(resourcesHeld, "loading %s would ask a holder of %s to yield", name, h.options.Resource)
			} else if err != nil {
				err = h.mapFailure(name, charged, err)
			}
			phase, word := "ready", "ready"
			if err != nil {
				phase = "failed"
				word = WordOf(err)
				if word == "" {
					word = Unavailable
				}
			}
			h.logLoad(name, phase, word, time.Since(started))
			h.loadMu.Lock()
			load.err = err
			load.bytes = amount
			load.retry = retry
			// The immutable Host is rebuilt for declaration/pin changes. A
			// bounded retry keeps failed engine starts/readiness from repeatedly
			// reacquiring the card. Pre-lease refusals can be retried at once,
			// and so can a load a driver reset stopped: the Guard refuses
			// gpu:resetting until the reset settles (RES-G4).
			// A preparation's failed load refuses no person's request.
			if err != nil && leased.Load() && !retry && !reset && !(speculative && h.preparing(name)) {
				h.loadFailures[name] = modelLoadFailure{err: err, until: h.options.Now().Add(loadFailureRetry)}
			} else if err == nil {
				delete(h.loadFailures, name)
				if !speculative {
					h.loadWG.Go(func() { h.recordUse(name) })
				}
			}
			pair := h.loads[name]
			pair[standing] = nil
			if pair[0] == nil && pair[1] == nil {
				delete(h.loads, name)
			} else {
				h.loads[name] = pair
			}
			close(load.done)
			h.loadMu.Unlock()
		}()
	}
	if !created {
		load.waiters.Add(1)
	}
	h.loadMu.Unlock()
	defer load.waiters.Add(-1)
	var phases <-chan uint64
	var unsubscribe func()
	callback, _ := ctx.Value(loadProgressCallbackKey{}).(func(string))
	if callback != nil {
		phases, unsubscribe = load.progress.subscribe()
		defer unsubscribe()
	}
	// Separate standing waiters preserve the holder's promotion of a
	// speculative load when real work arrives. Its component lock still
	// permits only one actual engine start across both paths.
	for {
		select {
		case phase := <-phases:
			if ctx.Err() == nil {
				callback(loadPhaseName(phase))
			}
		case <-load.done:
			// Drain genuine phases already observed before readiness completed.
			for phases != nil && ctx.Err() == nil {
				select {
				case phase := <-phases:
					callback(loadPhaseName(phase))
				default:
					phases = nil
				}
			}
			if load.retry && !speculative && ctx.Err() == nil {
				if unsubscribe != nil {
					unsubscribe()
				}
				return h.ensureShared(ctx, name, speculative)
			}
			if timing, ok := ctx.Value(loadTimingKey{}).(*LoadTiming); ok {
				if load.err == nil && ctx.Err() == nil {
					switch {
					case !load.started:
						timing.State = "loaded"
					case load.readyAt.After(waitStarted):
						timing.State = "cold"
					case !load.readyAt.IsZero():
						timing.State = "loaded"
					}
				}
				if load.bytes > 0 {
					value := load.bytes
					timing.Bytes = &value
				}
			}
			if load.err != nil {
				return "", load.err
			}
			return h.bases[name], nil
		case <-ctx.Done():
			return "", refuse("engine:loading", "%s is loading; try again shortly", name)
		}
	}
}

// Resources names the resource-table entry the host's residency lease holds,
// such as card:0.
func (h *Host) Resources() []string {
	return []string{h.options.Resource}
}

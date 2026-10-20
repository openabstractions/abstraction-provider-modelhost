package main

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/openabstractions/abstraction-resource/go/instrument"
	"github.com/openabstractions/abstraction-resource/go/platform"
)

// The system's own needs for a resident's memory. Every resident holds
// system memory (mapped weights, the RAM prompt cache, context checkpoints)
// and answers the operating system's low-memory notice. A resident on a
// discrete card, which a held model keeps powered, also answers the
// power-saving mode. Each notice stops every resident no call runs on or
// waits for; each stop is logged with its cause.

const (
	causeMemoryPressure = "system memory pressure"
	causePowerSaving    = "system power-saving mode"
)

// systemNeeds names the notices that concern resource.
func systemNeeds(resource string, unified func() (bool, error)) (memory, power bool) {
	if !strings.HasPrefix(resource, "card:") {
		return true, false
	}
	shared, err := unified()
	if err != nil {
		// Unknown: both notices apply, and each still spares a resident in use.
		return true, true
	}
	return true, !shared
}

// fallbackIdle is the idle deadline a provider keeps where the system
// offers no memory notice: without one, a quiet model would hold memory
// the system needs for as long as the provider runs.
const fallbackIdle = 30 * time.Minute

// systemNotices are the system's notices a provider's residents answer.
type systemNotices struct {
	memory, power *platform.Notice
}

// openSystemNeeds opens the notices that concern resource. A notice the
// system does not offer is reported once.
func openSystemNeeds(resource string, report func(error)) *systemNotices {
	memory, power := systemNeeds(resource, instrument.AdapterUnified)
	n := &systemNotices{}
	if memory {
		notice, err := platform.WatchMemoryPressure()
		if err != nil {
			report(fmt.Errorf("modelhost: the memory-pressure notice is not watched: %w", err))
		}
		n.memory = notice
	}
	if power {
		notice, err := platform.WatchPowerSaving()
		if err != nil {
			report(fmt.Errorf("modelhost: the power-saving notice is not watched: %w", err))
		}
		n.power = notice
	}
	return n
}

// idle is the idle deadline the provider's holder keeps: the operator's
// set, or fallbackIdle where no memory notice is watched, which is
// reported once.
func (n *systemNotices) idle(set time.Duration, report func(error)) time.Duration {
	if set > 0 || n.memory != nil {
		return set
	}
	report(fmt.Errorf("modelhost: without the system's memory notice, a model nothing uses unloads after %v", fallbackIdle))
	return fallbackIdle
}

// watch yields quiet residents on each notice until ctx ends. A resident
// in use answers the notice when its calls end, if the need still stands.
func (n *systemNotices) watch(ctx context.Context, yield func(cause string, still func() bool) []string) {
	var memory, power <-chan struct{}
	var memoryStill, powerStill func() bool
	if n.memory != nil {
		memory, memoryStill = n.memory.C, n.memory.Standing
	}
	if n.power != nil {
		power, powerStill = n.power.C, n.power.Standing
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-memory:
			yield(causeMemoryPressure, memoryStill)
		case <-power:
			yield(causePowerSaving, powerStill)
		}
	}
}

// stop ends the watched notices.
func (n *systemNotices) stop() {
	for _, notice := range []*platform.Notice{n.memory, n.power} {
		if notice != nil {
			notice.Stop()
		}
	}
}

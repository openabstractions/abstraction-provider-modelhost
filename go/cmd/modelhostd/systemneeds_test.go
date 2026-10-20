package main

import (
	"errors"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-resource/go/platform"
)

// Every resident answers memory pressure, since each holds system memory; a
// discrete card also answers power-saving mode. An unknown card answers both.
func TestSystemNeedsFollowTheMemoryTheResidentHolds(t *testing.T) {
	for _, c := range []struct {
		resource      string
		unified       bool
		err           error
		memory, power bool
	}{
		{"card:0", true, nil, true, false},
		{"card:0", false, nil, true, true},
		{"card:0", false, errors.New("unknown"), true, true},
		{"memory", false, nil, true, false},
	} {
		memory, power := systemNeeds(c.resource, func() (bool, error) { return c.unified, c.err })
		if memory != c.memory || power != c.power {
			t.Fatalf("%+v: memory %t power %t", c, memory, power)
		}
	}
}

// Where the system offers no memory notice, a quiet model keeps an idle
// deadline, said once; with the notice, it keeps none unless the operator
// set one.
func TestNoMemoryNoticeKeepsAnIdleDeadline(t *testing.T) {
	var said []error
	report := func(err error) { said = append(said, err) }
	if got := (&systemNotices{}).idle(0, report); got != fallbackIdle || len(said) != 1 {
		t.Fatalf("without a notice: idle %v, said %v", got, said)
	}
	if got := (&systemNotices{}).idle(time.Hour, report); got != time.Hour || len(said) != 1 {
		t.Fatalf("an operator's deadline: idle %v, said %v", got, said)
	}
	watched := &systemNotices{memory: &platform.Notice{}}
	if got := watched.idle(0, report); got != 0 || len(said) != 1 {
		t.Fatalf("with a notice: idle %v, said %v", got, said)
	}
}

package host

// A loan's end and its proof, as its lender tells them. The lender gives the caller of Lend the read end of the loan's ended pipe,
// which the model host alone reads. One goroutine per loan blocks on it:
//   - p or u on a loan with proven false: the loan was proven, trusted by
//     its bound record, or released unproven; the held terminal states are
//     released and reading goes on;
//   - d before a release byte: the proof failed; the calls that read the loan's parts end
//     failed, the engine stops at once, and what it computed is dropped;
//   - any other cause byte: the loan ended; the engine stops at its request
//     boundary;
//   - end of file alone: the lender exited; the engine keeps serving, a held
//     terminal state is released, and one line is logged.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"sync/atomic"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// endedProven is the byte a lender writes on a loan's ended pipe, before
// any cause, once every lent byte matched its digest or a bound record
// trusts the file; it ends nothing.
const endedProven = 'p'

// endedUnproven is the byte a lender writes on a loan's ended pipe, before
// any cause, once its proof stopped without a verdict; it ends nothing.
const endedUnproven = 'u'

// LoanEnded is the refusal word of a request on a model whose lender ended
// its loan: the engine stops at that request, which reads unavailable.
const LoanEnded = "loan:ended"

// endedDamaged is the cause byte of a loan whose bytes did not match their
// digest.
const endedDamaged = 'd'

// loanEnded is one launch's loans' end and proof: ended is set once any of
// their lenders wrote a cause byte; the proof is pending while a loan with
// proven false has neither a release byte nor an end, and failed once one wrote d
// before p.
type loanEnded struct {
	ended atomic.Bool
	once  sync.Once
	fired chan struct{}

	mu sync.Mutex
	// promises counts the loans whose proof is pending; proven closes when
	// it returns to zero.
	promises   int
	proven     chan struct{}
	failOnce   sync.Once
	failed     chan struct{}
	failedFlag atomic.Bool
}

func newLoanEnded() *loanEnded {
	proven := make(chan struct{})
	close(proven)
	return &loanEnded{fired: make(chan struct{}), proven: proven, failed: make(chan struct{})}
}

// promise counts one more loan whose proof is pending.
func (e *loanEnded) promise() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.promises == 0 {
		e.proven = make(chan struct{})
	}
	e.promises++
}

// prove ends one loan's pending proof: by p, by an end before it or by the
// lender's exit.
func (e *loanEnded) prove() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.promises--; e.promises == 0 {
		close(e.proven)
	}
}

// fail marks the launch's proof failed; it is final.
func (e *loanEnded) fail() {
	e.failOnce.Do(func() {
		e.failedFlag.Store(true)
		close(e.failed)
	})
}

// pending reports whether a proof is pending now: a call that begins now
// reads a part whose proof is pending. A nil loanEnded has none.
func (e *loanEnded) pending() bool {
	if e == nil || e.failedNow() {
		return e != nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.promises > 0
}

// failedNow reports whether a proof of the launch failed.
func (e *loanEnded) failedNow() bool { return e != nil && e.failedFlag.Load() }

// Failed closes when a proof of the launch failed; a nil loanEnded's never
// closes.
func (e *loanEnded) Failed() <-chan struct{} {
	if e == nil {
		return nil
	}
	return e.failed
}

// settle waits until no proof of the launch is pending: nil once every
// proof held or its lender ended without one, errProofFailed once one
// failed, and ctx's error when the caller stops waiting first.
func (e *loanEnded) settle(ctx context.Context) error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	proven := e.proven
	e.mu.Unlock()
	select {
	case <-e.failed:
		return errProofFailed
	case <-proven:
		if e.failedNow() {
			return errProofFailed
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Ended loads the flag; it reads memory and never waits. A nil loanEnded,
// a launch with no loan, never ends.
func (e *loanEnded) Ended() bool { return e != nil && e.ended.Load() }

// Fired closes when the flag is set; a nil loanEnded's never closes.
func (e *loanEnded) Fired() <-chan struct{} {
	if e == nil {
		return nil
	}
	return e.fired
}

func (e *loanEnded) set() {
	e.once.Do(func() {
		e.ended.Store(true)
		close(e.fired)
	})
}

// discardEnded closes the read end of result's ended pipe, for a loan this
// provider gives back before any engine uses it.
func discardEnded(result lend2.LendResult) {
	if result.Ended != nil && *result.Ended != 0 {
		//unchecked: this provider's own read end of a loan it gives back
		os.NewFile(uintptr(*result.Ended), "loan ended").Close()
	}
}

// watch reads the ended pipe of result's loan into e on its own goroutine,
// which owns the read end and closes it once the pipe ends. A result
// without the pipe, from a lender that made none, is watched by nothing.
// log receives the one line of a lender that exited, or of a cause. It is
// called once the loan is prepared for its engine; a loan given back
// before that discards the pipe instead.
func (e *loanEnded) watch(result lend2.LendResult, log func(error)) {
	if result.Ended == nil || *result.Ended == 0 {
		return
	}
	id := ""
	promised := false
	if result.Loan != nil {
		id = result.Loan.ID
		promised = !result.Loan.Proven
	}
	// The count is taken before the engine starts, so no call on it begins
	// before its proof is pending.
	if promised {
		e.promise()
	}
	f := os.NewFile(uintptr(*result.Ended), "loan ended")
	go func() {
		//unchecked: this provider's own read end, closed once the pipe ended
		defer f.Close()
		// unproven ends the loan's pending proof without a p: a dead lender
		// or an end fails open, and the next load proves the part again.
		unproven := func() string {
			if !promised {
				return ""
			}
			promised = false
			e.prove()
			return "; the answers that waited for its proof end as they ended"
		}
		var b [1]byte
		for {
			n, err := f.Read(b[:])
			switch {
			case n == 1 && (b[0] == endedProven || b[0] == endedUnproven):
				// The loan was proven, trusted or released unproven; the
				// pipe stays open for a later cause byte.
				if promised && b[0] == endedUnproven {
					log(fmt.Errorf("modelhost: loan %s was released unproven; the answers that waited for its proof end as they ended", id))
				}
				if promised {
					promised = false
					e.prove()
				}
				continue
			case n == 1 && b[0] == endedDamaged && promised:
				e.fail()
				e.set()
				log(fmt.Errorf("modelhost: the proof of loan %s failed; the calls that read it end %s and its engine stops", id, ProofFailed))
			case n == 1:
				e.set()
				log(fmt.Errorf("modelhost: the lender ended loan %s (cause %q); its engine stops at its next request%s", id, b[0], unproven()))
			case err == nil || errors.Is(err, io.EOF):
				log(fmt.Errorf("modelhost: the lender of loan %s exited; its engine keeps serving the bytes it holds%s", id, unproven()))
			default:
				log(fmt.Errorf("modelhost: reading the ended pipe of loan %s: %w; its engine keeps serving%s", id, err, unproven()))
			}
			return
		}
	}()
}

//go:build windows

package host

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// slowLender lends one loan once it has answered fill Describe checks: a
// lender still working on a borrow that outlasts every fixed limit. Each
// Lend waits under the context the borrow sends it with; silent makes every
// check fail.
type slowLender struct {
	fakeBorrowing
	fill   int64
	checks atomic.Int64
	silent bool
	mu     sync.Mutex
	lends  int
	filled chan struct{}
	once   sync.Once
}

func (s *slowLender) ContextLending(ctx context.Context) lend2.Lending {
	return &contextSlowLender{slowLender: s, ctx: ctx}
}

func (s *slowLender) Alive(context.Context) error {
	if s.silent {
		return errors.New("no answer")
	}
	if s.checks.Add(1) >= s.fill {
		s.once.Do(func() { close(s.filled) })
	}
	return nil
}

type contextSlowLender struct {
	*slowLender
	ctx context.Context
}

func (c *contextSlowLender) Lend(store, model, launch string, accepts []lend2.Delivery, devices []lend2.DeviceHandle, resourceLease string) (lend2.LendResult, error) {
	c.mu.Lock()
	c.lends++
	c.mu.Unlock()
	select {
	case <-c.filled:
		return c.result, nil
	case <-c.ctx.Done():
		return lend2.LendResult{}, context.Cause(c.ctx)
	}
}

func slowLoan(t *testing.T) lend2.LendResult {
	section, lease, leaseReader := lentHandles(t)
	t.Cleanup(func() { windows.CloseHandle(leaseReader) })
	backing := lend2.BackingSection
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: &lend2.Loan{ID: "loan-1", Program: "modelhost", Object: loanModel,
		Residence: lend2.ResidenceMemory, Proven: true, Lease: int64(lease),
		Parts: []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(section)}}}}
}

// A borrow waits for a lender that keeps answering as long as the load
// waits, however long its fill takes: one Lend, and the engine starts from
// the loan.
func TestABorrowWaitsForALenderThatStillAnswers(t *testing.T) {
	lender := &slowLender{fill: 20, filled: make(chan struct{})}
	lender.result = slowLoan(t)
	e := Engine{Pin: EnginePin{Loans: true}, Borrowing: lender, loadCtx: t.Context(), lenderCheck: time.Millisecond}
	lent, err := e.borrow(loanModel, "chat", "")
	if err != nil {
		t.Fatalf("borrow = %v; want the loan", err)
	}
	defer lent.close()
	if lender.lends != 1 || !strings.HasPrefix(lent.argument, "oa-loan:") {
		t.Fatalf("%d Lend calls, argument %q; want one Lend and an oa-loan argument", lender.lends, lent.argument)
	}
	if n := lender.checks.Load(); n < lender.fill {
		t.Fatalf("the lender answered %d checks; want at least %d before its loan", n, lender.fill)
	}
}

// A lender that stops answering ends the borrow; the launch then reads the
// model file and the fallback line names the silent lender.
func TestABorrowEndsWhenItsLenderStopsAnswering(t *testing.T) {
	lender := &slowLender{silent: true, filled: make(chan struct{})}
	e := Engine{Pin: EnginePin{Loans: true}, Borrowing: lender, loadCtx: t.Context(), lenderCheck: time.Millisecond}
	lent, err := e.borrow(loanModel, "chat", "")
	if lent != nil || !errors.Is(err, errLenderSilent) {
		t.Fatalf("borrow = %v, %v; want errLenderSilent", lent, err)
	}
}

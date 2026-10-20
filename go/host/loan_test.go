package host

import (
	"context"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"testing"
	"time"

	res "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
	router "github.com/openabstractions/abstraction-router/go"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// fakeBorrowing answers each Borrow with result and err and records the
// calls.
type fakeBorrowing struct {
	result  lend2.LendResult
	err     error
	calls   []string
	accepts []lend2.Delivery
	devices []lend2.DeviceHandle
	leases  []string
}

func (f *fakeBorrowing) Return(string) (lend2.ReturnResult, error) {
	return lend2.ReturnResult{Outcome: lend2.ReturnOutcomeUnknown}, nil
}

func (f *fakeBorrowing) Loans(string, int64) (lend2.LoanPage, error) {
	return lend2.LoanPage{Outcome: lend2.LoansOutcomePage, Loans: []lend2.Loan{}, Complete: true}, nil
}

func (f *fakeBorrowing) Lend(store, model, launch string, accepts []lend2.Delivery, devices []lend2.DeviceHandle, resourceLease string) (lend2.LendResult, error) {
	f.calls = append(f.calls, model+" "+launch)
	f.accepts, f.devices = accepts, devices
	f.leases = append(f.leases, resourceLease)
	return f.result, f.err
}

const loanModel = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

// A launch borrows only when model residency is configured, the pinned
// engine is OA's build that takes oa-loan, the model has a manifest id and
// no projector; otherwise the engine reads the model file and the lender is
// never asked.
func TestALaunchBorrowsOnlyForAnEngineThatTakesLoans(t *testing.T) {
	cases := map[string]func(*Engine, *string){
		"no residency":      func(e *Engine, _ *string) { e.Borrowing = nil },
		"publisher's build": func(e *Engine, _ *string) { e.Pin.Loans = false },
		"no manifest id":    func(_ *Engine, model *string) { *model = "" },
		"vision projector":  func(e *Engine, _ *string) { e.projector = `C:\models\mmproj.gguf` },
	}
	for name, change := range cases {
		fake := &fakeBorrowing{}
		e := Engine{Pin: EnginePin{Loans: true}, Borrowing: fake, loadCtx: t.Context()}
		model := loanModel
		change(&e, &model)
		if _, err := e.borrow(model, "chat", ""); !errors.Is(err, errNoLoan) || len(fake.calls) != 0 {
			t.Errorf("%s: borrow = %v after %d calls; want errNoLoan and no call", name, err, len(fake.calls))
		}
	}
}

// A refused or failed borrow is an error naming the outcome, which the
// launch records before reading the model file (fail open).
func TestARefusedBorrowNamesItsOutcome(t *testing.T) {
	refused := &fakeBorrowing{result: lend2.LendResult{Outcome: lend2.LendOutcomeUnavailable, Detail: "loan limit: 8 loans of this model in force"}}
	e := Engine{Pin: EnginePin{Loans: true}, Borrowing: refused, loadCtx: t.Context()}
	_, err := e.borrow(loanModel, "chat", "")
	if err == nil || errors.Is(err, errNoLoan) || !strings.Contains(err.Error(), "unavailable: loan limit") {
		t.Fatalf("borrow = %v", err)
	}
	if len(refused.calls) != 1 || refused.calls[0] != loanModel+" llama-server chat" {
		t.Fatalf("calls %q", refused.calls)
	}
	failed := &fakeBorrowing{err: errors.New("pipe closed")}
	e.Borrowing = failed
	if _, err := e.borrow(loanModel, strings.Repeat("é", 100), ""); err == nil || !strings.Contains(err.Error(), "pipe closed") {
		t.Fatalf("borrow over a failed call = %v", err)
	}
	if launch := strings.TrimPrefix(failed.calls[0], loanModel+" "); len(launch) > 128 || !strings.HasSuffix(launch, "é") {
		t.Fatalf("the launch name %q is not cut at a whole character within 128 bytes", launch)
	}
}

// A borrow takes mapping parts and, beside them, device parts with vk_nt
// handles (KIT-MR9, KIT-MB8), and names the engine's own resource lease
// (STO-N8), which model residency joins to the model's lease groups
// (KIT-MR14).
func TestABorrowAcceptsDevicePartsAndNamesTheEnginesLease(t *testing.T) {
	fake := &fakeBorrowing{result: lend2.LendResult{Outcome: lend2.LendOutcomeUnavailable}}
	e := Engine{Pin: EnginePin{Loans: true}, Borrowing: fake, loadCtx: t.Context()}
	if _, err := e.borrow(loanModel, "chat", "lease-7"); err == nil {
		t.Fatal("a refused borrow prepared a loan")
	}
	if !slices.Equal(fake.accepts, []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryDevice}) ||
		!slices.Equal(fake.devices, []lend2.DeviceHandle{lend2.DeviceHandleVkNt}) || !slices.Equal(fake.leases, []string{"lease-7"}) {
		t.Fatalf("Borrow accepts %v with devices %v and leases %v", fake.accepts, fake.devices, fake.leases)
	}
	// A build whose weights part lists promise takes device parts still
	// being filled, listed before device.
	e.Pin.Promise = true
	if _, err := e.borrow(loanModel, "chat", "lease-8"); err == nil {
		t.Fatal("a refused borrow prepared a loan")
	}
	if !slices.Equal(fake.accepts, []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryPromise, lend2.DeliveryDevice}) {
		t.Fatalf("a promise build's Borrow accepts %v", fake.accepts)
	}
}

// labelLeases is a lease service that grants lease-<n> and records labels;
// free adds the no-yield acquire, table the table read.
type labelLeases struct {
	n      int
	labels []string
}

func (l *labelLeases) Acquire(string, int64, time.Duration) (res.AcquireResult, error) {
	l.n++
	return res.AcquireResult{}, nil
}
func (l *labelLeases) BindProcess(string, int) (res.ProcessBindResult, error) {
	return res.ProcessBindResult{}, nil
}
func (l *labelLeases) Renew(string) (res.LeaseChange, error)   { return res.LeaseChange{}, nil }
func (l *labelLeases) Release(string) (res.LeaseChange, error) { return res.LeaseChange{}, nil }
func (l *labelLeases) Label(lease, text string) (res.LeaseChange, error) {
	l.labels = append(l.labels, lease+"="+text)
	return res.LeaseChange{Applied: true}, nil
}
func (l *labelLeases) Observe(context.Context, string, time.Duration) (res.YieldPage, error) {
	return res.YieldPage{}, nil
}
func (l *labelLeases) Answer(context.Context, string, res.YieldAnswer, string) (res.AnswerResult, error) {
	return res.AnswerResult{}, nil
}

type freeLabelLeases struct{ labelLeases }

func (*freeLabelLeases) AcquireFree(string, int64) (res.AcquireFreeResult, error) {
	return res.AcquireFreeResult{}, nil
}

type tableLabelLeases struct{ freeLabelLeases }

func (*tableLabelLeases) Holders(string, bool) (res.ResourceState, error) {
	return res.ResourceState{}, nil
}

// The holder's lease service notes the lease it labels with each model's
// name, passes the label on, and keeps exactly the optional services the
// wrapped one offers, so the holder chooses as it did.
func TestTheHoldersLeasesNoteEachEnginesLease(t *testing.T) {
	for name, c := range map[string]struct {
		leases      Leases
		free, table bool
	}{
		"plain":           {&labelLeases{}, false, false},
		"no-yield":        {&freeLabelLeases{}, true, false},
		"no-yield, table": {&tableLabelLeases{}, true, true},
	} {
		wrapped, notes := noteLeases(c.leases)
		if _, free := wrapped.(holder.FreeLeases); free != c.free {
			t.Errorf("%s: the no-yield acquire is %v, want %v", name, free, c.free)
		}
		if _, table := wrapped.(tableReader); table != c.table {
			t.Errorf("%s: the table read is %v, want %v", name, table, c.table)
		}
		if got := notes.lease("chat"); got != "" {
			t.Errorf("%s: a lease noted before any label: %q", name, got)
		}
		wrapped.Label("lease-1", "chat")
		wrapped.Label("lease-2", "embed")
		wrapped.Label("lease-3", "chat")
		if notes.lease("chat") != "lease-3" || notes.lease("embed") != "lease-2" {
			t.Errorf("%s: noted %q and %q", name, notes.lease("chat"), notes.lease("embed"))
		}
	}
	var none *grantNotes
	if none.lease("chat") != "" {
		t.Fatal("no notes named a lease")
	}
}

// Ruling BB section 5: a loaded model's row says what loaded it. A launch
// with a loan reads oa; any other reads engine with one named reason, and
// the router's resident facts carry both to the model's row.
func TestALoadedModelSaysWhetherOAOrTheEngineLoadedIt(t *testing.T) {
	cases := map[string]struct {
		change func(*Engine, *string)
		reason string
	}{
		"publisher's build": {func(e *Engine, _ *string) { e.Pin.Loans = false }, "this engine build reads model files"},
		"no residency":      {func(e *Engine, _ *string) { e.Borrowing = nil }, "model residency is not installed beside the model host"},
		"no manifest id":    {func(_ *Engine, model *string) { *model = "" }, "the model is not in OA's model store"},
		"refused":           {func(e *Engine, _ *string) { e.Borrowing.(*fakeBorrowing).err = errors.New("pipe closed") }, "OA could not lend the model: borrow " + loanModel + ": pipe closed"},
	}
	for name, c := range cases {
		e := Engine{Pin: EnginePin{Loans: true}, Borrowing: &fakeBorrowing{}, loadCtx: t.Context()}
		model := loanModel
		c.change(&e, &model)
		lent, err := e.borrow(model, "chat", "")
		if by, reason := loadedBy(lent, err); by != router.LoadedByEngine || reason != c.reason {
			t.Errorf("%s: loaded by %q with %q, want engine with %q", name, by, reason, c.reason)
		}
	}
	if by, reason := loadedBy(&engineLoan{}, nil); by != router.LoadedByOA || reason != "" {
		t.Fatalf("a launch with a loan reads loaded by %q with %q", by, reason)
	}

	facts := router.ResidentModelCapabilities([]string{"qwen", "small"}, nil, []router.ResidentModel{
		{Model: "qwen", LoadedBy: router.LoadedByOA}, {Model: "small", LoadedBy: router.LoadedByEngine, LoadReason: "this engine build reads model files"}})
	got := router.ParseResidentModelCapabilities(facts)
	if len(got) != 2 || got[0].LoadedBy != router.LoadedByOA || got[1].LoadedBy != router.LoadedByEngine || got[1].LoadReason != "this engine build reads model files" {
		t.Fatalf("the router read %+v from %v", got, facts)
	}
}

// A launch that reads its model file writes one line saying why: the
// reason no loan was asked for, or the lender's refusal.
func TestALoanFallbackWritesOneLineWithItsReason(t *testing.T) {
	var out strings.Builder
	e := Engine{logger: slog.New(slog.NewTextHandler(&out, nil))}
	e.recordLoanFallback("chat", noLoan("this engine build reads model files"))
	e.recordLoanFallback("chat", errors.New("modelhost: borrow m: refused: rule"))
	e.recordLoanFallback("chat", nil)
	got := out.String()
	if strings.Count(got, "\n") != 2 ||
		!strings.Contains(got, `msg="no model loan; the engine reads the model file" model=chat reason="this engine build reads model files"`) ||
		!strings.Contains(got, `msg="model loan refused; the engine reads the model file" model=chat error="modelhost: borrow m: refused: rule"`) {
		t.Fatalf("log:\n%s", got)
	}
}

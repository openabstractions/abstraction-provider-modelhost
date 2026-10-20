package host

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/residency"
	router "github.com/openabstractions/abstraction-router/go"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// ResidencyBorrowing is model residency's loan@1 service (storage's generated
// Borrowing, abstraction.storage/loan@1; STO-N3) on endpoint, trusted only
// when the server is program, run by this account. Handles it lends arrive
// in this process, duplicated there by the lender (KIT-MR5).
func ResidencyBorrowing(endpoint, program string, timeout time.Duration) (lend2.Lending, error) {
	principal, err := identity.Self()
	if err != nil {
		return nil, err
	}
	return lend2.NewLendingClient(listen.FrameClient{Endpoint: endpoint, Timeout: timeout, MaxFrame: residency.MaxFrameBytes,
		Server: &listen.ServerExpectation{Principal: principal, Program: identity.CanonicalProgramPath(program)}}), nil
}

// engineLoan is one loan made for one launch: the encoded Loan the engine
// reads from its oa-loan handle, and the handles the launch passes to the
// engine through supervision's handle list (FAC-P1). This provider closes
// its own copies after start. The lender's document is held until the
// holder has tried to bind the engine to its lease, or discarded if the
// engine never reaches that point. The engine's exit ends its loan (KIT-MB4).
type engineLoan struct {
	id          string
	model       string
	argument    string
	inherit     []uintptr
	closeCopies func()
	finish      func(deliver bool)
	// ended is set when the lender ends the loan; every loan of
	// one launch shares it.
	ended *loanEnded
}

func (l *engineLoan) handOver(deliver bool) {
	if l != nil {
		l.finish(deliver)
	}
}

func (l *engineLoan) close() {
	if l != nil {
		l.finish(false)
		l.closeCopies()
	}
}

// errNoLoan is a launch with no loan to make: no lender, an engine that
// takes no oa-loan model, or a model with a vision projector, which the
// engine reads by path in 0.9.0.
var errNoLoan = errors.New("modelhost: no model loan for this launch")

// engineLoans is the loans of one launch as one: their arguments are each
// part's own, and their handles, hand-over and close act on every loan.
func engineLoans(loans []*engineLoan) *engineLoan {
	all := &engineLoan{}
	for _, l := range loans {
		all.inherit = append(all.inherit, l.inherit...)
		all.ended = cmp.Or(all.ended, l.ended)
	}
	all.finish = func(deliver bool) {
		for _, l := range loans {
			l.handOver(deliver)
		}
	}
	all.closeCopies = func() {
		for _, l := range loans {
			l.closeCopies()
		}
	}
	return all
}

// noLoan is errNoLoan with the one-line reason the model's row shows.
type noLoan string

func (r noLoan) Error() string      { return string(r) }
func (noLoan) Is(target error) bool { return target == errNoLoan }

// loadedBy is what loaded a launch's model for the model's row (router
// ResidentModel loaded_by, ruling BB section 5): OA when lent is set, else
// the engine, with the reason in one line.
func loadedBy(lent *engineLoan, err error) (string, string) {
	if lent != nil {
		return router.LoadedByOA, ""
	}
	reason := "the model was read from its file"
	var r noLoan
	if errors.As(err, &r) {
		reason = string(r)
	} else if err != nil {
		reason = "OA could not lend the model: " + strings.TrimPrefix(err.Error(), "modelhost: ")
	}
	if len(reason) > 256 {
		reason = reason[:253] + "..."
	}
	return router.LoadedByEngine, strings.ToValidUTF8(reason, "")
}

// borrow asks e's lender for model and prepares the launch's handles. The
// engine takes mapping parts and, beside its weights mapping, device parts
// with vk_nt handles, which OA's llama.cpp imports (KIT-MB8, KIT-MR9).
// lease is the engine's own abstraction.resource lease, "" for none
// (STO-N8). Any failure leaves nothing open; the caller launches the engine
// on the model file instead (fail open: the loan carries no authority).
func (e Engine) borrow(model, alias, lease string) (*engineLoan, error) {
	switch {
	case !e.Pin.Loans:
		return nil, noLoan("this engine build reads model files")
	case e.Borrowing == nil:
		return nil, noLoan("model residency is not installed beside the model host")
	case model == "":
		return nil, noLoan("the model is not in OA's model store")
	case e.projector != "":
		return nil, noLoan("the engine reads a model with a vision projector from its file")
	}
	launch := "llama-server"
	if alias != "" {
		launch += " " + alias
	}
	for len(launch) > 128 {
		_, size := utf8.DecodeLastRuneInString(launch)
		launch = launch[:len(launch)-size]
	}
	lender := e.Borrowing
	if dated, ok := lender.(interface {
		WithContext(context.Context) *lend2.LendingClient
	}); ok && e.loadCtx != nil {
		// The borrow waits for the lender's fill as long as the load's
		// caller waits; a load with no deadline of its own waits as long as
		// it waits for its engine. A caller who stops waiting ends the
		// call, and the lender stops a fill nobody waits for, so the engine
		// and the lender never both read the model file.
		ctx := e.loadCtx
		if _, ok := ctx.Deadline(); !ok {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, cmp.Or(e.Ready, DefaultReady))
			defer cancel()
		}
		lender = dated.WithContext(ctx)
	}
	// A build that waits on ready pipes takes its device parts as promises,
	// listed before device.
	accepts := []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryDevice}
	if e.Pin.Promise {
		accepts = []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryPromise, lend2.DeliveryDevice}
	}
	result, err := lender.Lend("", model, launch, accepts, []lend2.DeviceHandle{lend2.DeviceHandleVkNt}, lease)
	if err != nil {
		return nil, fmt.Errorf("modelhost: borrow %s: %w", model, err)
	}
	if result.Outcome != lend2.LendOutcomeLent || result.Loan == nil {
		return nil, fmt.Errorf("modelhost: borrow %s: %s: %s", model, result.Outcome, result.Detail)
	}
	lent, err := prepareLoan(result.Loan, "weights")
	if err != nil {
		discardEnded(result)
		return nil, err
	}
	// A launch whose model is pinned by content skips the file's proof
	// against the pin (Files.LaunchPlaced): the loan must lend those bytes.
	if pin := e.modelPin; pin != nil && !lendsPinned(result.Loan, *pin) {
		lent.close()
		discardEnded(result)
		return nil, fmt.Errorf("modelhost: borrow %s: the loan's weights are not the pinned model content", model)
	}
	lent.ended = newLoanEnded()
	lent.ended.watch(result, e.logEnded)
	return lent, nil
}

// lendsPinned reports whether l's weights mapping is pin's content: its
// sha256 digest and length.
func lendsPinned(l *lend2.Loan, pin programfiles.Placed) bool {
	for _, p := range l.Parts {
		if p.Role == "weights" && p.Delivery == lend2.DeliveryMapping {
			return p.Digest == "sha256:"+pin.SHA256 && p.Length == pin.Size
		}
	}
	return false
}

// loanHandles are the distinct handles l names in this process: its parts'
// and its lease.
func loanHandles(l *lend2.Loan) []uintptr {
	seen := map[int64]bool{}
	var handles []uintptr
	for _, h := range append(partHandles(l), l.Lease) {
		if !seen[h] {
			seen[h] = true
			handles = append(handles, uintptr(h))
		}
	}
	return handles
}

func partHandles(l *lend2.Loan) []int64 {
	handles := make([]int64, 0, len(l.Parts))
	for _, p := range l.Parts {
		handles = append(handles, p.Handle)
		// A promised part's ready pipe goes to the engine beside the part.
		if p.Ready != nil {
			handles = append(handles, *p.Ready)
		}
	}
	return handles
}

// lendsMapping reports whether l lends a part of role an engine maps; an
// empty role is any part.
func lendsMapping(l *lend2.Loan, role string) bool {
	return slices.ContainsFunc(l.Parts, func(p lend2.Part) bool {
		return p.Delivery == lend2.DeliveryMapping && (role == "" || p.Role == role)
	})
}

// logEnded reports the line an ended pipe's reader writes.
func (e Engine) logEnded(err error) {
	if e.report != nil {
		e.report(err)
	}
}

package host

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	facade "github.com/openabstractions/abstraction-facade/go/abstraction/facade"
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
// in this process, duplicated there by the lender (KIT-MR5). A zero
// timeout leaves a call without a deadline of its own; its context, or a
// watchedLending, ends it.
func ResidencyBorrowing(endpoint, program string, timeout time.Duration) (lend2.Lending, error) {
	principal, err := identity.Self()
	if err != nil {
		return nil, err
	}
	frames := listen.FrameClient{Endpoint: endpoint, Timeout: timeout, MaxFrame: residency.MaxFrameBytes,
		Server: &listen.ServerExpectation{Principal: principal, Program: identity.CanonicalProgramPath(program)}}
	return residencyLending{LendingClient: lend2.NewLendingClient(frames), describe: func(ctx context.Context) (facade.Description, error) {
		if ctx == nil {
			return facade.NewEndpointClient(frames).Describe()
		}
		return facade.NewEndpointClient(frames.WithContext(ctx)).Describe()
	}}, nil
}

// residencyLending is the lender's lend@2 client. Before a Lend with
// give_up_after it asks the lender's Describe whether it takes that
// argument.
type residencyLending struct {
	*lend2.LendingClient
	ctx      context.Context
	describe func(context.Context) (facade.Description, error)
}

// ContextLending is the client that sends each call, Describe included,
// under ctx.
func (r residencyLending) ContextLending(ctx context.Context) lend2.Lending {
	return residencyLending{LendingClient: r.LendingClient.WithContext(ctx), ctx: ctx, describe: r.describe}
}

// LendWithGiveUpAfter lends with give_up_after when the lender's Describe
// lists it; an older lender answers unknown_field.
func (r residencyLending) LendWithGiveUpAfter(store, object, program string, accepts []lend2.Delivery, devices []lend2.DeviceHandle, resourceLease string, giveUpAfter *bool) (lend2.LendResult, error) {
	d, err := r.describe(r.ctx)
	if err != nil {
		return lend2.LendResult{}, lend2.DispatchError("unknown_field")
	}
	return r.LendingClient.WithDescription(lendDescription(d)).LendWithGiveUpAfter(store, object, program, accepts, devices, resourceLease, giveUpAfter)
}

// Alive asks the lender's Describe under ctx; an error is a lender that
// does not answer.
func (r residencyLending) Alive(ctx context.Context) error {
	_, err := r.describe(ctx)
	return err
}

// lenderCheckEvery is how often a waiting borrow asks whether its lender
// still answers; a lender that misses lenderMisses answers in a row has
// stopped working on the borrow.
const (
	lenderCheckEvery = 15 * time.Second
	lenderMisses     = 2
)

// errLenderSilent ends a borrow whose lender no longer answers.
var errLenderSilent = errors.New("the lender no longer answers")

// watchedLending is lender sending each call under parent, for as long as
// the lender answers its Describe: a lender that misses lenderMisses checks
// in a row, every check apart, ends the call with errLenderSilent. A
// lender that closes the connection ends the call itself. stop ends the
// watch. ctx is the calls' context.
func watchedLending(lender lend2.Lending, parent context.Context, every time.Duration, record func(string, ...slog.Attr)) (lend2.Lending, context.Context, func()) {
	ctx, cancel := context.WithCancelCause(parent)
	every = cmp.Or(every, lenderCheckEvery)
	if alive, ok := lender.(interface{ Alive(context.Context) error }); ok {
		go func() {
			misses := 0
			tick := time.NewTicker(every)
			defer tick.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-tick.C:
				}
				check, done := context.WithTimeout(ctx, every)
				err := alive.Alive(check)
				done()
				if ctx.Err() != nil {
					return
				}
				if err == nil {
					misses = 0
					continue
				}
				if misses++; misses >= lenderMisses {
					if record != nil {
						record("the model lender no longer answers; the borrow ends", slog.String("error", err.Error()))
					}
					cancel(errLenderSilent)
					return
				}
			}
		}()
	}
	switch dated := lender.(type) {
	case interface {
		ContextLending(context.Context) lend2.Lending
	}:
		lender = dated.ContextLending(ctx)
	case interface {
		WithContext(context.Context) *lend2.LendingClient
	}:
		lender = dated.WithContext(ctx)
	}
	return lender, ctx, func() { cancel(nil) }
}

// lendDescription is d in lend@2's words, as WithDescription reads it.
func lendDescription(d facade.Description) lend2.EndpointDescription {
	out := lend2.EndpointDescription{Program: d.Program, Version: d.Version}
	if d.Outcome == facade.DescriptionOutcomeDescribed {
		out.Outcome = lend2.EndpointDescriptionOutcomeDescribed
	}
	for _, s := range d.Services {
		state := lend2.EndpointServiceState{Service: s.Contract, Reason: s.Why, Guarantees: s.Guarantees, Capabilities: s.Capabilities}
		if s.Readiness == facade.ServiceReadinessReady {
			state.Readiness = lend2.EndpointServiceReadinessReady
		}
		out.Services = append(out.Services, state)
	}
	return out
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
	// The borrow waits for the lender's fill as long as the load waits and
	// the lender answers. A caller who stops waiting ends the call, and the
	// lender stops a fill nobody waits for, so the engine and the lender
	// never both hold the model.
	lender, watched, stop := watchedLending(e.Borrowing, e.loadCtx, e.lenderCheck, e.record)
	defer stop()
	// A build that waits on ready pipes takes its device parts as promises,
	// listed before device.
	accepts := []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryDevice}
	if e.Pin.Promise {
		accepts = []lend2.Delivery{lend2.DeliveryMapping, lend2.DeliveryPromise, lend2.DeliveryDevice}
	}
	result, err := lendFor(lender, e.Preparation, model, launch, accepts, lease)
	if err != nil {
		if errors.Is(context.Cause(watched), errLenderSilent) {
			err = fmt.Errorf("%w: %w", errLenderSilent, err)
		}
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

// lendFor lends model for launch. A preparation's loan carries
// give_up_after; a lender older than that argument lends it as any other,
// and keeps the holding.
func lendFor(lender lend2.Lending, preparation bool, model, launch string, accepts []lend2.Delivery, lease string) (lend2.LendResult, error) {
	devices := []lend2.DeviceHandle{lend2.DeviceHandleVkNt}
	if flagged, ok := lender.(interface {
		LendWithGiveUpAfter(string, string, string, []lend2.Delivery, []lend2.DeviceHandle, string, *bool) (lend2.LendResult, error)
	}); ok && preparation {
		yes := true
		result, err := flagged.LendWithGiveUpAfter("", model, launch, accepts, devices, lease, &yes)
		var dispatch lend2.DispatchError
		if !errors.As(err, &dispatch) || dispatch != "unknown_field" {
			return result, err
		}
	}
	return lender.Lend("", model, launch, accepts, devices, lease)
}

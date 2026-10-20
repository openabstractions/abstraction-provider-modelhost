//go:build windows

package host

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	res "github.com/openabstractions/abstraction-resource/go/client"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

var getHandleInformation = windows.NewLazySystemDLL("kernel32.dll").NewProc("GetHandleInformation")
var peekLoanPipe = windows.NewLazySystemDLL("kernel32.dll").NewProc("PeekNamedPipe")

func availableLoanBytes(readEnd uintptr) (uint32, error) {
	var available uint32
	ok, _, err := peekLoanPipe.Call(readEnd, 0, 0, 0, uintptr(unsafe.Pointer(&available)), 0)
	if ok == 0 {
		return 0, err
	}
	return available, nil
}

// heldHandle reports whether h names an open handle of this process and
// whether it is inheritable.
func heldHandle(h uintptr) (open, inheritable bool) {
	var flags uint32
	if r, _, _ := getHandleInformation.Call(h, uintptr(unsafe.Pointer(&flags))); r == 0 {
		return false, false
	}
	return true, flags&windows.HANDLE_FLAG_INHERIT != 0
}

// lentHandles makes a section and a pipe write end standing in for the
// handles a lender duplicated into this process.
func lentHandles(t *testing.T) (section, lease uintptr, leaseReader windows.Handle) {
	t.Helper()
	s, err := windows.CreateFileMapping(windows.InvalidHandle, nil, windows.PAGE_READWRITE, 0, 4096, nil)
	if err != nil {
		t.Fatal(err)
	}
	var r, w windows.Handle
	if err := windows.CreatePipe(&r, &w, nil, 0); err != nil {
		t.Fatal(err)
	}
	return uintptr(s), uintptr(w), r
}

// A lent loan becomes the launch's oa-loan argument: a new pipe's read end,
// inheritable, from which the engine reads the encoded Loan to its end, and
// the lent handles, made inheritable for the handle list. close gives up
// this provider's copies of all of them; the lease's reader then sees the
// lease end.
func TestALoanBecomesTheEnginesOaLoanArgument(t *testing.T) {
	section, lease, leaseReader := lentHandles(t)
	defer windows.CloseHandle(leaseReader)
	backing := lend2.BackingSection
	l := &lend2.Loan{ID: "loan-1", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory, Proven: true, Lease: int64(lease),
		Parts: []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryMapping,
			Backing: &backing, Handle: int64(section)}}}
	lent, err := prepareLoan(l, "weights")
	if err != nil {
		t.Fatal(err)
	}
	var reader uintptr
	if _, err := fmt.Sscanf(lent.argument, "oa-loan:%d", &reader); err != nil {
		t.Fatalf("argument %q", lent.argument)
	}
	if len(lent.inherit) != 3 || lent.inherit[0] != reader {
		t.Fatalf("inherit %v, want the document's reader then the section and the lease", lent.inherit)
	}
	for _, h := range lent.inherit {
		if open, inheritable := heldHandle(h); !open || !inheritable {
			t.Fatalf("handle %#x: open %v, inheritable %v", h, open, inheritable)
		}
	}
	// Read the document through a duplicate, as the engine reads its own.
	var dup windows.Handle
	if err := windows.DuplicateHandle(windows.CurrentProcess(), windows.Handle(reader), windows.CurrentProcess(), &dup, 0, false, windows.DUPLICATE_SAME_ACCESS); err != nil {
		t.Fatal(err)
	}
	f := os.NewFile(uintptr(dup), "document")
	defer f.Close()
	defer lent.close()
	lent.closeCopies()
	if available, err := availableLoanBytes(f.Fd()); err != nil || available != 0 {
		t.Fatalf("prepared loan was readable: %d bytes, %v", available, err)
	}
	lent.handOver(true)
	document, err := io.ReadAll(f)
	if err != nil {
		t.Fatal(err)
	}
	got, err := lend2.Decode(document)
	if err != nil || got.ID != "loan-1" || got.Lease != int64(lease) || len(got.Parts) != 1 || got.Parts[0].Handle != int64(section) {
		t.Fatalf("the document decodes to %+v, %v", got, err)
	}
	for _, h := range lent.inherit {
		if open, _ := heldHandle(h); open {
			t.Fatalf("handle %#x is still open after close", h)
		}
	}
	var n uint32
	if err := windows.ReadFile(leaseReader, make([]byte, 1), &n, nil); err != windows.ERROR_BROKEN_PIPE {
		t.Fatalf("the lease's reader read %d bytes, %v; want the lease ended", n, err)
	}
}

func TestPreparedLoanCancellationDiscardsTheDocument(t *testing.T) {
	section, lease, leaseReader := lentHandles(t)
	defer windows.CloseHandle(leaseReader)
	backing := lend2.BackingSection
	lent, err := prepareLoan(&lend2.Loan{ID: "cancelled-loan", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory,
		Proven: true, Lease: int64(lease), Parts: []lend2.Part{{Role: "weights", Digest: loanModel,
			Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(section)}}}, "weights")
	if err != nil {
		t.Fatal(err)
	}
	defer lent.close()
	var reader windows.Handle
	if err := windows.DuplicateHandle(windows.CurrentProcess(), windows.Handle(lent.inherit[0]), windows.CurrentProcess(),
		&reader, 0, false, windows.DUPLICATE_SAME_ACCESS); err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(reader)
	lent.handOver(false)
	lent.close()
	lent.handOver(true)
	var got uint32
	if err := windows.ReadFile(reader, make([]byte, 1), &got, nil); err != windows.ERROR_BROKEN_PIPE || got != 0 {
		t.Fatalf("cancelled loan read %d bytes, %v; want an empty closed document", got, err)
	}
}

type loanBindingFixture struct {
	*fakeLeases
	check func(string, int) error
}

func (l *loanBindingFixture) BindProcess(lease string, pid int) (res.ProcessBindResult, error) {
	if err := l.check(lease, pid); err != nil {
		return res.ProcessBindResult{}, err
	}
	return l.fakeLeases.BindProcess(lease, pid)
}

func TestModelLoanHandoverFollowsTheBindAttempt(t *testing.T) {
	requireEnginePeer(t)
	for _, outcome := range []res.ProcessBindOutcome{res.ProcessBindOutcomeBound, res.ProcessBindOutcomeUnverifiable} {
		t.Run(outcome.String(), func(t *testing.T) {
			const model = "tiny:1b"
			section, lease, leaseReader := lentHandles(t)
			t.Cleanup(func() { windows.CloseHandle(leaseReader) })
			backing := lend2.BackingSection
			document := &lend2.Loan{ID: "fixture-loan", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory,
				Proven: true, Lease: int64(lease), Parts: []lend2.Part{{Role: "weights", Digest: loanModel,
					Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(section)}}}
			borrowing := &fakeBorrowing{result: lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: document}}
			t.Cleanup(func() {
				if len(borrowing.calls) == 0 {
					windows.CloseHandle(windows.Handle(section))
					windows.CloseHandle(windows.Handle(lease))
				}
			})
			leases := &loanBindingFixture{fakeLeases: newFakeLeases()}
			leases.bindOutcome = outcome
			var diagnostics, bindingCalls atomic.Int64
			type observation struct {
				reader windows.Handle
				lease  string
				err    error
			}
			observed := make(chan observation, 1)
			t.Cleanup(func() {
				select {
				case saved := <-observed:
					if saved.reader != 0 {
						windows.CloseHandle(saved.reader)
					}
				default:
				}
			})
			h := composed(t, leases.fakeLeases, func(options *Options) {
				options.Leases = leases
				options.Engine.Pin.Loans = true
				options.Engine.Borrowing = borrowing
				options.Engine.fixture = append(options.Engine.fixture, "--fake-loan-argument")
				options.OnError = func(err error) {
					if strings.Contains(err.Error(), "holder: binding ") {
						diagnostics.Add(1)
					}
				}
			})
			leases.check = func(lease string, pid int) (err error) {
				if bindingCalls.Add(1) != 1 {
					return errors.New("the fixture bound its engine twice")
				}
				var readEnd windows.Handle
				defer func() { observed <- observation{reader: readEnd, lease: lease, err: err} }()
				h.engineMu.Lock()
				started := h.engines[h.hosts[model]]
				h.engineMu.Unlock()
				if started == nil || started.PID() != pid || started.loan == nil {
					return errors.New("the bind did not name the fixture's loan recipient")
				}
				child, err := windows.OpenProcess(windows.PROCESS_DUP_HANDLE, false, uint32(pid))
				if err != nil {
					return err
				}
				defer windows.CloseHandle(child)
				if err := windows.DuplicateHandle(child, windows.Handle(started.loan.inherit[0]), windows.CurrentProcess(),
					&readEnd, 0, false, windows.DUPLICATE_SAME_ACCESS); err != nil {
					return err
				}
				if available, err := availableLoanBytes(uintptr(readEnd)); err != nil || available != 0 {
					return fmt.Errorf("loan pipe at bind: %d bytes, %v", available, err)
				}
				return nil
			}
			// Bound this local helper and loan receipt without waiting on a device.
			const handoverBudget = 10 * time.Second
			ctx, cancel := context.WithTimeout(t.Context(), handoverBudget)
			defer cancel()
			_, err := h.Ensure(ctx, model)
			if err != nil {
				t.Fatal(err)
			}
			var binding observation
			select {
			case binding = <-observed:
			default:
				t.Fatal("load completed without a binding attempt")
			}
			readEnd := binding.reader
			if readEnd != 0 {
				defer windows.CloseHandle(readEnd)
			}
			if binding.err != nil || binding.lease == "" || binding.lease != h.Lease(model) || readEnd == 0 ||
				len(borrowing.leases) != 1 || borrowing.leases[0] != binding.lease {
				t.Fatalf("binding=%v, lease=%q, borrowed=%v, pipe=%d", binding.err, binding.lease, borrowing.leases, readEnd)
			}
			wantReports := int64(0)
			if outcome != res.ProcessBindOutcomeBound {
				wantReports = 1
			}
			if bindingCalls.Load() != 1 || diagnostics.Load() != wantReports || !h.Loaded(model) {
				t.Fatalf("binding calls=%d, reports=%d, resident=%v", bindingCalls.Load(), diagnostics.Load(), h.Loaded(model))
			}
			want := lend2.Encode(document)
			ticker := time.NewTicker(time.Millisecond)
			defer ticker.Stop()
			for {
				available, err := availableLoanBytes(uintptr(readEnd))
				if err != nil || available > uint32(len(want)) {
					t.Fatalf("loan pipe after readiness: %d bytes, %v", available, err)
				}
				if available == uint32(len(want)) {
					break
				}
				select {
				case <-ticker.C:
				case <-ctx.Done():
					t.Fatal("the recipient did not get its loan after binding")
				}
			}
			got := make([]byte, len(want))
			var read uint32
			if err := windows.ReadFile(readEnd, got, &read, nil); err != nil || int(read) != len(want) || !bytes.Equal(got, want) {
				t.Fatalf("the recipient got %d loan bytes, %v", read, err)
			}
		})
	}
}

// A loan with no weights mapping is refused and every lent handle closed:
// the engine then reads the model file.
func TestALoanWithoutWeightsClosesWhatItWasLent(t *testing.T) {
	section, lease, leaseReader := lentHandles(t)
	defer windows.CloseHandle(leaseReader)
	backing := lend2.BackingSection
	l := &lend2.Loan{ID: "loan-2", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory, Lease: int64(lease),
		Parts: []lend2.Part{{Role: "projector", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryMapping,
			Backing: &backing, Handle: int64(section)}}}
	if _, err := prepareLoan(l, "weights"); err == nil {
		t.Fatal("a loan without weights was prepared")
	}
	for _, h := range []uintptr{section, lease} {
		if open, _ := heldHandle(h); open {
			t.Fatalf("handle %#x is still open", h)
		}
	}
}

// A model the provider pins by content (--model-content) is lent only as
// those bytes: a loan whose weights part names another digest or length is
// given back, every lent handle closed, and the launch reads the pinned file,
// which the launch proves against the pin as before.
func TestALoanOfOtherBytesThanThePinIsGivenBack(t *testing.T) {
	const pinned = "1111111111111111111111111111111111111111111111111111111111111111"
	lend := func(digest string, length int64) (*fakeBorrowing, []uintptr, windows.Handle) {
		section, lease, leaseReader := lentHandles(t)
		backing := lend2.BackingSection
		l := &lend2.Loan{ID: "loan-pin", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceMemory, Proven: true, Lease: int64(lease),
			Parts: []lend2.Part{{Role: "weights", Digest: digest, Length: length, Delivery: lend2.DeliveryMapping,
				Backing: &backing, Handle: int64(section)}}}
		return &fakeBorrowing{result: lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: l}}, []uintptr{section, lease}, leaseReader
	}
	pin := &programfiles.Placed{SHA256: pinned, Size: 4096}
	for name, c := range map[string]struct {
		digest string
		length int64
	}{
		"another digest": {loanModel, 4096},
		"another length": {"sha256:" + pinned, 8192},
	} {
		fake, handles, leaseReader := lend(c.digest, c.length)
		e := Engine{Pin: EnginePin{Loans: true}, Borrowing: fake, loadCtx: t.Context(), modelPin: pin}
		lent, err := e.borrow(loanModel, "chat", "")
		if err == nil || errors.Is(err, errNoLoan) {
			t.Fatalf("%s: borrow = %+v, %v; want the loan given back", name, lent, err)
		}
		for _, h := range handles {
			if open, _ := heldHandle(h); open {
				t.Fatalf("%s: lent handle %#x is still open", name, h)
			}
		}
		windows.CloseHandle(leaseReader)
	}
	fake, _, leaseReader := lend("sha256:"+pinned, 4096)
	defer windows.CloseHandle(leaseReader)
	e := Engine{Pin: EnginePin{Loans: true}, Borrowing: fake, loadCtx: t.Context(), modelPin: pin}
	lent, err := e.borrow(loanModel, "chat", "")
	if err != nil {
		t.Fatalf("a loan of the pinned bytes: %v", err)
	}
	lent.close()
}

// A loan's device parts are handles the engine imports: prepareLoan makes
// them inheritable for the handle list as it does the sections, and close
// gives up this provider's copies (KIT-MR9).
func TestALoansDevicePartsAreInheritedLikeItsSections(t *testing.T) {
	section, lease, leaseReader := lentHandles(t)
	defer windows.CloseHandle(leaseReader)
	device, err := windows.CreateEvent(nil, 0, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	file := lend2.BackingFile
	vk := lend2.DeviceHandleVkNt
	l := &lend2.Loan{ID: "loan-3", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceDevice, Proven: true, Lease: int64(lease),
		Parts: []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &file, Handle: int64(section)},
			{Role: "weights", Digest: loanModel, Length: 1024, Delivery: lend2.DeliveryDevice, Device: &vk, Handle: int64(device), Offset: 1024}}}
	lent, err := prepareLoan(l, "weights")
	if err != nil {
		t.Fatal(err)
	}
	if len(lent.inherit) != 4 {
		t.Fatalf("inherit %v, want the document's reader, the section, the device part and the lease", lent.inherit)
	}
	if open, inheritable := heldHandle(uintptr(device)); !open || !inheritable {
		t.Fatalf("the device part's handle: open %v, inheritable %v", open, inheritable)
	}
	lent.close()
	if open, _ := heldHandle(uintptr(device)); open {
		t.Fatal("the device part's handle is still open after close")
	}
}

// A promised part's ready pipe goes to the engine beside the part: it is
// inherited like the part's handle, and close gives up this provider's copy.
func TestAPromisedPartsReadyPipeIsInheritedBesideIt(t *testing.T) {
	section, lease, leaseReader := lentHandles(t)
	defer windows.CloseHandle(leaseReader)
	device, err := windows.CreateEvent(nil, 0, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	var ready, filled windows.Handle
	if err := windows.CreatePipe(&ready, &filled, nil, 0); err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(filled)
	file := lend2.BackingFile
	vk := lend2.DeviceHandleVkNt
	readyEnd := int64(ready)
	l := &lend2.Loan{ID: "loan-4", Program: "modelhost", Object: loanModel, Residence: lend2.ResidenceDevice, Proven: true, Lease: int64(lease),
		Parts: []lend2.Part{{Role: "weights", Digest: loanModel, Length: 4096, Delivery: lend2.DeliveryMapping, Backing: &file, Handle: int64(section)},
			{Role: "weights", Digest: loanModel, Length: 1024, Delivery: lend2.DeliveryPromise, Device: &vk, Handle: int64(device), Offset: 1024, Ready: &readyEnd}}}
	lent, err := prepareLoan(l, "weights")
	if err != nil {
		t.Fatal(err)
	}
	if len(lent.inherit) != 5 || !slices.Contains(lent.inherit, uintptr(ready)) {
		t.Fatalf("inherit %v, want the document's reader, the section, the promised part, its ready pipe and the lease", lent.inherit)
	}
	if open, inheritable := heldHandle(uintptr(ready)); !open || !inheritable {
		t.Fatalf("the ready pipe: open %v, inheritable %v", open, inheritable)
	}
	lent.close()
	if open, _ := heldHandle(uintptr(ready)); open {
		t.Fatal("the ready pipe is still open after close")
	}
}

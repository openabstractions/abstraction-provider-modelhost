//go:build windows

package host

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// prepareLoan makes l's handles inheritable for the launch's handle list and
// prepares the encoded Loan for a pipe whose read end the engine names as
// oa-loan:<N>. Handle values are kept across inheritance through the handle
// list, so the values the lender placed in this process are the engine's.
func prepareLoan(l *lend2.Loan, role string) (*engineLoan, error) {
	handles := loanHandles(l)
	var once sync.Once
	var reader windows.Handle
	closeAll := func() {
		once.Do(func() {
			for _, h := range handles {
				//unchecked: this provider's copy of a lent handle; the engine holds its own
				windows.CloseHandle(windows.Handle(h))
			}
			if reader != 0 {
				//unchecked: this provider's copy of the document's read end
				windows.CloseHandle(reader)
			}
		})
	}
	if !lendsMapping(l, role) {
		closeAll()
		if role != "" {
			return nil, fmt.Errorf("modelhost: the loan lends no %s mapping", role)
		}
		return nil, errors.New("modelhost: the loan lends no mapping")
	}
	for _, h := range handles {
		if err := windows.SetHandleInformation(windows.Handle(h), windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
			closeAll()
			return nil, fmt.Errorf("modelhost: a lent handle: %w", err)
		}
	}
	document := lend2.Encode(l)
	if len(document) > int(lend2.MaxLoanBytes) {
		closeAll()
		return nil, fmt.Errorf("modelhost: the loan document is %d bytes, past %d", len(document), lend2.MaxLoanBytes)
	}
	var writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, uint32(len(document))); err != nil {
		reader = 0
		closeAll()
		return nil, fmt.Errorf("modelhost: the loan pipe: %w", err)
	}
	if err := windows.SetHandleInformation(reader, windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
		//unchecked: the pipe's write end on a refused launch
		windows.CloseHandle(writer)
		closeAll()
		return nil, fmt.Errorf("modelhost: the loan pipe: %w", err)
	}
	var handover sync.Once
	finish := func(deliver bool) {
		handover.Do(func() {
			data := document
			document = nil
			if !deliver {
				//unchecked: this launch is giving up its unsent document
				windows.CloseHandle(writer)
				return
			}
			// The engine reads to EOF. A write it never reads ends when
			// the provider's read end and the engine's handles close.
			go func() {
				//unchecked: closing the write end is how the engine sees the document end
				defer windows.CloseHandle(writer)
				for len(data) > 0 {
					var n uint32
					if err := windows.WriteFile(writer, data, &n, nil); err != nil || n == 0 {
						return
					}
					data = data[n:]
				}
			}()
		})
	}
	inherit := append([]uintptr{uintptr(reader)}, handles...)
	return &engineLoan{id: l.ID, model: l.Object, argument: fmt.Sprintf("oa-loan:%d", uintptr(reader)),
		inherit: inherit, closeCopies: closeAll, finish: finish}, nil
}

// prepareLoanByRole splits a loan of a set into one document per role in
// roles, for an engine that reads one loan per argument. Each document
// carries the loan's id, a duplicate of its lease and that role's part
// alone; the loan ends when the last duplicate closes. Parts no role takes
// and this provider's own lease handle are closed here.
func prepareLoanByRole(l *lend2.Loan, roles []string) (map[string]*engineLoan, error) {
	self := windows.CurrentProcess()
	out := map[string]*engineLoan{}
	used := map[int64]bool{}
	fail := func(err error) (map[string]*engineLoan, error) {
		for _, d := range out {
			d.close()
		}
		for _, p := range l.Parts {
			if !used[p.Handle] {
				//unchecked: a lent part handle no document took
				windows.CloseHandle(windows.Handle(p.Handle))
				if p.Ready != nil {
					//unchecked: the ready pipe of a part no document took
					windows.CloseHandle(windows.Handle(*p.Ready))
				}
			}
		}
		//unchecked: this provider's lease copy
		windows.CloseHandle(windows.Handle(l.Lease))
		return nil, err
	}
	for _, role := range roles {
		i := slices.IndexFunc(l.Parts, func(p lend2.Part) bool { return p.Role == role })
		if i < 0 {
			return fail(fmt.Errorf("modelhost: the loan lends no %s part", role))
		}
		var lease windows.Handle
		if err := windows.DuplicateHandle(self, windows.Handle(l.Lease), self, &lease, 0, false, windows.DUPLICATE_SAME_ACCESS); err != nil {
			return fail(fmt.Errorf("modelhost: the loan's lease: %w", err))
		}
		one := *l
		one.Lease, one.Parts = int64(lease), []lend2.Part{l.Parts[i]}
		used[l.Parts[i].Handle] = true
		d, err := prepareLoan(&one, role)
		if err != nil {
			return fail(err)
		}
		out[role] = d
	}
	for _, p := range l.Parts {
		if !used[p.Handle] {
			//unchecked: a lent part handle no document took
			windows.CloseHandle(windows.Handle(p.Handle))
			if p.Ready != nil {
				//unchecked: the ready pipe of a part no document took
				windows.CloseHandle(windows.Handle(*p.Ready))
			}
		}
	}
	//unchecked: this provider's lease copy; each document holds its own duplicate
	windows.CloseHandle(windows.Handle(l.Lease))
	return out, nil
}

// handleReader reads a synchronous file handle from its current position.
type handleReader windows.Handle

func (h handleReader) Read(b []byte) (int, error) {
	var n uint32
	if err := windows.ReadFile(windows.Handle(h), b, &n, nil); err != nil {
		return int(n), err
	}
	if n == 0 && len(b) > 0 {
		return 0, io.EOF
	}
	return int(n), nil
}

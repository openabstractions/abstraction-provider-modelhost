//go:build windows

package host

import (
	"errors"
	"fmt"
	"sync"

	loan "github.com/openabstractions/abstraction-storage/go/abstraction/storage/loan"
	"golang.org/x/sys/windows"
)

// prepareLoan makes l's handles inheritable for the launch's handle list and
// prepares the encoded Loan for a pipe whose read end the engine names as
// oa-loan:<N>. Handle values are kept across inheritance through the handle
// list, so the values the lender placed in this process are the engine's.
func prepareLoan(l *loan.Loan, role string) (*engineLoan, error) {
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
	document := loan.Encode(l)
	if len(document) > int(loan.MaxLoanBytes) {
		closeAll()
		return nil, fmt.Errorf("modelhost: the loan document is %d bytes, past %d", len(document), loan.MaxLoanBytes)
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
	return &engineLoan{id: l.ID, model: l.Model, argument: fmt.Sprintf("oa-loan:%d", uintptr(reader)),
		inherit: inherit, closeCopies: closeAll, finish: finish}, nil
}

//go:build !windows

package host

import (
	"errors"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// prepareLoan: engineproc passes no extra handles to an engine outside
// Windows, and the lender lends nothing there (KIT-MR8). The engine reads
// the model file.
func prepareLoan(l *lend2.Loan, role string) (*engineLoan, error) {
	return nil, errors.New("modelhost: model loans reach an engine on Windows only")
}

// prepareLoanByRole: outside Windows the engine reads the model files.
func prepareLoanByRole(l *lend2.Loan, roles []string) (map[string]*engineLoan, error) {
	return nil, errors.New("modelhost: model loans reach an engine on Windows only")
}

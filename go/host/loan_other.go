//go:build !windows

package host

import (
	"errors"

	loan "github.com/openabstractions/abstraction-storage/go/abstraction/storage/loan"
)

// prepareLoan: engineproc passes no extra handles to an engine outside
// Windows, and the lender lends nothing there (KIT-MR8). The engine reads
// the model file.
func prepareLoan(l *loan.Loan, role string) (*engineLoan, error) {
	return nil, errors.New("modelhost: model loans reach an engine on Windows only")
}

package host

import (
	"testing"

	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

type flagLender struct {
	lend2.Lending
	older   bool
	flagged []bool
	plain   int
}

func (f *flagLender) Lend(string, string, string, []lend2.Delivery, []lend2.DeviceHandle, string) (lend2.LendResult, error) {
	f.plain++
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent}, nil
}

func (f *flagLender) LendWithGiveUpAfter(_, _, _ string, _ []lend2.Delivery, _ []lend2.DeviceHandle, _ string, giveUpAfter *bool) (lend2.LendResult, error) {
	if f.older {
		return lend2.LendResult{}, lend2.DispatchError("unknown_field")
	}
	f.flagged = append(f.flagged, giveUpAfter != nil && *giveUpAfter)
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent}, nil
}

// A preparation's loan carries give_up_after; any other launch's loan is a
// plain Lend, and a lender older than the argument lends a preparation as
// any other.
func TestAPreparationLendsWithGiveUpAfter(t *testing.T) {
	f := &flagLender{}
	if _, err := lendFor(f, true, "m", "llama-server", nil, ""); err != nil || len(f.flagged) != 1 || !f.flagged[0] || f.plain != 0 {
		t.Fatalf("a preparation: %v, flagged %v, plain %d", err, f.flagged, f.plain)
	}
	if _, err := lendFor(f, false, "m", "llama-server", nil, ""); err != nil || len(f.flagged) != 1 || f.plain != 1 {
		t.Fatalf("a launch: %v, flagged %v, plain %d", err, f.flagged, f.plain)
	}
	older := &flagLender{older: true}
	if r, err := lendFor(older, true, "m", "llama-server", nil, ""); err != nil || r.Outcome != lend2.LendOutcomeLent || older.plain != 1 {
		t.Fatalf("an older lender: %+v, %v, plain %d", r, err, older.plain)
	}
}

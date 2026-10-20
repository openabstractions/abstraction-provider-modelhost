package host

import (
	"os"
	"path/filepath"
	"testing"
)

// Two providers share the account's prompt-cache folder. One starts (its
// sweep runs) while the other is between finishing an envelope and putting
// it in place: the other's save must survive.
func TestReviewSiblingStartKeepsASaveInProgress(t *testing.T) {
	dir, wrap := t.TempDir(), newTestKeyWrap(t)
	starting := &promptStore{dir: dir, wrap: wrap}
	saving := &promptStore{dir: dir, wrap: wrap}
	saving.free = func(string) (uint64, error) {
		// The sibling provider starts now.
		starting.sweep("e", nil)
		return 1 << 40, nil
	}
	part := filepath.Join(t.TempDir(), "slot.bin")
	if err := os.WriteFile(part, []byte("state"), 0o600); err != nil {
		t.Fatal(err)
	}
	key := promptKey{Kind: "conversation", Partition: "p", Scope: "s", Model: "m", Engine: "e"}
	err := saving.seal(t.Context(), key, []string{part})
	if _, statErr := os.Stat(filepath.Join(dir, key.name())); err != nil || statErr != nil {
		t.Fatalf("the save in progress was lost when a sibling started: seal %v, envelope %v", err, statErr)
	}
}

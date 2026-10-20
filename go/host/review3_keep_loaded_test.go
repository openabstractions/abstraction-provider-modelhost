package host

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// An engine update leaves the earlier build installed, and that build's
// saved states fill the store's limit. A save of the build in use makes
// room from the least recently used states, whichever build saved them.
func TestReview3SaveMakesRoomFromAnUnusedBuildsStates(t *testing.T) {
	dir := t.TempDir()
	store := &promptStore{dir: dir, wrap: newTestKeyWrap(t)}
	part := filepath.Join(t.TempDir(), "slot.bin")
	if err := os.WriteFile(part, make([]byte, 4096), 0o600); err != nil {
		t.Fatal(err)
	}
	key := func(engine, scope string) promptKey {
		return promptKey{Kind: "conversation", Partition: "p", Scope: scope, Model: "m", Engine: engine}
	}
	earlier, current := "b1:"+strings.Repeat("a", 64), "b2:"+strings.Repeat("b", 64)
	used := time.Now().Add(-time.Hour)
	var held int64
	for i, scope := range []string{"s1", "s2", "s3"} {
		k := key(earlier, scope)
		if err := store.seal(t.Context(), k, []string{part}); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, k.name())
		at := used.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(path, at, at); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		held += info.Size()
	}
	store.max = held
	if err := store.seal(t.Context(), key(current, "s4"), []string{part}); err != nil {
		t.Fatal(err)
	}
	if !store.holds(key(current, "s4")) {
		t.Fatal("the build in use could not save: the states of an installed but unused build fill the store")
	}
	if store.holds(key(earlier, "s1")) {
		t.Fatal("the least recently used state stayed")
	}
	if !store.holds(key(earlier, "s2")) || !store.holds(key(earlier, "s3")) {
		t.Fatal("making room discarded more states than the save needed")
	}
}

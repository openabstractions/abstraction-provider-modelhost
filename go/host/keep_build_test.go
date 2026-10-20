package host

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Two engine builds share the account's prompt-cache folder. A provider's
// start keeps its own states and those of every build still installed,
// renames its own states saved under the old names, and deletes only the
// states no installed build reads. Making room for a save discards the
// least recently used states, whichever build saved them.
func TestTwoEngineBuildsKeepTheirOwnStates(t *testing.T) {
	const program = "llama-server.exe"
	providers := t.TempDir()
	state := filepath.Join(providers, "modelhost")
	other := filepath.Join(providers, "modelhost-other")
	installed := filepath.Join(t.TempDir(), "llama.cpp-b2")
	for _, dir := range []string{state, other, installed} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(installed, program), []byte("engine"), 0o600); err != nil {
		t.Fatal(err)
	}
	sha := strings.Repeat("b", 64)
	record := fmt.Sprintf("enginefiles record v2\nproved\t1\npin\tb2\nroot\t%s\nvolume\t0\n%s\t0\t0\t6\t0\t0\t0\t%s\n", installed, program, sha)
	if err := os.WriteFile(filepath.Join(other, "engine-llama.cpp-b2.files"), []byte(record), 0o600); err != nil {
		t.Fatal(err)
	}
	own, still, gone := "b1:"+strings.Repeat("a", 64), engineBuild("b2", sha), "b3:"+strings.Repeat("c", 64)

	dir := t.TempDir()
	store := &promptStore{dir: dir, wrap: newTestKeyWrap(t)}
	part := filepath.Join(t.TempDir(), "slot.bin")
	if err := os.WriteFile(part, make([]byte, 4096), 0o600); err != nil {
		t.Fatal(err)
	}
	key := func(engine, scope string) promptKey {
		return promptKey{Kind: "conversation", Partition: "p", Scope: scope, Model: "m", Engine: engine}
	}
	used := time.Now().Add(-time.Hour)
	for i, k := range []promptKey{key(still, "s"), key(gone, "s"), key(own, "old"), key(own, "s")} {
		if err := store.seal(t.Context(), k, []string{part}); err != nil {
			t.Fatal(err)
		}
		// The other build's state is the least recently used.
		at := used.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(filepath.Join(dir, k.name()), at, at); err != nil {
			t.Fatal(err)
		}
	}
	legacy := key(own, "s")
	if err := os.Rename(filepath.Join(dir, legacy.name()), filepath.Join(dir, legacy.legacyName())); err != nil {
		t.Fatal(err)
	}

	store.sweep(own, installedEngines(filepath.Join(state, "engine-llama.cpp-b1.files"), program))
	for _, k := range []promptKey{key(still, "s"), key(own, "old"), legacy} {
		if !store.holds(k) {
			t.Fatalf("the start lost the state of %s", k.Engine)
		}
	}
	if store.holds(key(gone, "s")) {
		t.Fatal("the state of a build no longer installed stays")
	}

	// The store's limit leaves room for one more state only by a discard:
	// the least recently used state goes, the other build's here.
	var held int64
	envelopes, _ := filepath.Glob(filepath.Join(dir, "*"+promptExt))
	for _, path := range envelopes {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		held += info.Size()
	}
	store.max = held + 1
	if err := store.seal(t.Context(), key(own, "new"), []string{part}); err != nil {
		t.Fatal(err)
	}
	if !store.holds(key(own, "new")) || store.holds(key(still, "s")) {
		t.Fatal("making room kept the least recently used state")
	}
}

// A save that stopped with its process leaves its lock file and its
// unfinished envelope; the next start removes both.
func TestCrashLeftoversLeaveNoLockFile(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"seal-1" + saveLockExt, "seal-1" + saveExt} {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	store := &promptStore{dir: dir, wrap: newTestKeyWrap(t)}
	store.sweep("e", nil)
	if left, _ := filepath.Glob(filepath.Join(dir, "seal-*")); len(left) != 0 {
		t.Fatalf("leftovers after a start: %v", left)
	}
}

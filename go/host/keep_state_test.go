package host

import (
	"bytes"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// slotLaunch gives the provider's one engine a fresh launch on store with
// the engine build build, as an engine start after an unload, a restart of
// OA or an update of OA does: the engine's slots hold nothing.
func slotLaunch(t *testing.T, h *Host, engine *slotEngine, store *promptStore, build string, slots int) *Process {
	t.Helper()
	engine.mu.Lock()
	defer engine.mu.Unlock()
	engine.staging = t.TempDir()
	engine.slots = map[int]string{}
	engine.restores = 0
	p := &Process{key: "fixture-key", cacheSlots: newCacheSlots(slots),
		prompts: &enginePrompts{store: store, staging: engine.staging, model: "model", engine: build, layout: "--spec-type=draft-mtp", draft: true}}
	h.engineMu.Lock()
	h.engines["engine"] = p
	h.engineMu.Unlock()
	return p
}

func lastFound(engine *slotEngine) (string, int) {
	engine.mu.Lock()
	defer engine.mu.Unlock()
	return engine.found[len(engine.found)-1], engine.restores
}

// Before a conversation's slot is given to another
// conversation, the conversation it holds is saved. With one slot, B takes
// A's slot; A's next turn restores what A had read instead of reading it
// again.
func TestEvictedSlotIsSavedFirst(t *testing.T) {
	engine := &slotEngine{slots: map[int]string{}}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t)}
	slotLaunch(t, h, engine, store, "b10825-oa.1", 1)
	for _, turn := range [][2]string{{"chat A read this", "A"}, {"chat B read this", "B"}, {"chat A again", "A"}} {
		if outcome, cause := call(turn[0], turn[1], false); outcome != wire.ChatResultOutcomeCompleted {
			t.Fatalf("%s: %s %s", turn[0], outcome, cause)
		}
	}
	if found, restores := lastFound(engine); found != "chat A read this" || restores != 1 {
		t.Fatalf("A's third turn found %q after %d restores, want what A had read", found, restores)
	}
	if left, _ := os.ReadDir(engine.staging); len(left) != 0 {
		t.Fatalf("plaintext slot files left in the launch folder: %v", left)
	}
}

// A chat's saved state survives a restart and an update of
// OA while the model and the engine build stay: the new provider's store
// keeps it at start, and the chat's next turn restores it, so the engine
// reads only the new turn. An update that brings another engine build
// discards it once at start, logged with its reason and size.
func TestSavedChatSurvivesAnUpdateOfOA(t *testing.T) {
	dir, wrap := t.TempDir(), newTestKeyWrap(t)
	const build = "b13171-oa.1:program-digest"
	logs := &lockedBuffer{}
	logger := slog.New(slog.NewTextHandler(logs, nil))

	engine := &slotEngine{slots: map[int]string{}}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	before := &promptStore{dir: dir, wrap: wrap, logger: logger}
	first := slotLaunch(t, h, engine, before, build, 1)
	if outcome, cause := call("a long chat read once", "agent 5", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("first turn: %s %s", outcome, cause)
	}
	// The planned stop of the update saves the conversation.
	h.saveConversations("engine", first)

	// The updated OA starts a new provider over the same private folder.
	engine2 := &slotEngine{slots: map[int]string{}}
	h2, _, _, call2 := chatSlotProvider(t, 1, streamingInProcess{handler: engine2})
	h2.warmClient = engineClient(h2, nil, streamingInProcess{handler: engine2})
	after := &promptStore{dir: dir, wrap: wrap, logger: logger}
	after.sweep(build, nil)
	slotLaunch(t, h2, engine2, after, build, 1)
	if outcome, cause := call2("the next turn", "agent 5", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("turn after the update: %s %s", outcome, cause)
	}
	if found, restores := lastFound(engine2); found != "a long chat read once" || restores != 1 {
		t.Fatalf("after the update the turn found %q after %d restores, want the saved chat", found, restores)
	}
	if strings.Contains(logs.String(), "discarded") {
		t.Fatalf("a compatible state was discarded:\n%s", logs.String())
	}

	// An update with another engine build discards the state once, logged.
	other := &promptStore{dir: dir, wrap: wrap, logger: logger}
	other.sweep("b14000-oa.1:other-digest", nil)
	if envelopes, _ := filepath.Glob(filepath.Join(dir, "*"+promptExt)); len(envelopes) != 0 {
		t.Fatalf("envelopes of another engine build stay: %v", envelopes)
	}
	if text := logs.String(); !strings.Contains(text, `reason="no installed engine build reads it"`) || !strings.Contains(text, "bytes=") {
		t.Fatalf("no discard line for the engine update:\n%s", text)
	}
}

// The store takes at most as much space as it leaves free on
// its volume, measured before each write. On a nearly full disk a new save
// discards the least recently used state first, with a log line naming the
// reason and size; a save that cannot fit even alone is discarded itself.
func TestStoreBudgetFollowsFreeSpace(t *testing.T) {
	dir := t.TempDir()
	logs := &lockedBuffer{}
	var free atomic.Uint64
	free.Store(1 << 40)
	store := &promptStore{dir: dir, wrap: newTestKeyWrap(t), logger: slog.New(slog.NewTextHandler(logs, nil)),
		free: func(string) (uint64, error) { return free.Load(), nil }}
	part := filepath.Join(t.TempDir(), "slot.bin")
	if err := os.WriteFile(part, bytes.Repeat([]byte("k"), 64<<10), 0o600); err != nil {
		t.Fatal(err)
	}
	seal := func(scope string) {
		t.Helper()
		if err := store.seal(t.Context(), promptKey{Kind: "conversation", Partition: "p", Scope: scope, Model: "m", Engine: "e"}, []string{part}); err != nil {
			t.Fatal(err)
		}
	}
	envelope := func(scope string) string {
		return filepath.Join(dir, promptKey{Kind: "conversation", Partition: "p", Scope: scope, Model: "m", Engine: "e"}.name())
	}
	// With room on the disk every chat is kept: the budget holds no fixed
	// number of its own.
	seal("oldest")
	seal("newer")
	for _, scope := range []string{"oldest", "newer"} {
		if _, err := os.Stat(envelope(scope)); err != nil {
			t.Fatalf("%s state with room on the disk: %v", scope, err)
		}
	}
	info, err := os.Stat(envelope("oldest"))
	if err != nil {
		t.Fatal(err)
	}
	size := uint64(info.Size())
	// The new envelope is on disk when free space is read: two of three
	// fit beside the space they leave free, three do not.
	free.Store(2*size + size/2)
	seal("newest")
	if _, err := os.Stat(envelope("oldest")); !os.IsNotExist(err) {
		t.Fatalf("the least recently used state stays: %v", err)
	}
	for _, scope := range []string{"newer", "newest"} {
		if _, err := os.Stat(envelope(scope)); err != nil {
			t.Fatalf("%s state: %v", scope, err)
		}
	}
	if text := logs.String(); !strings.Contains(text, "least recently used") || !strings.Contains(text, "bytes=") {
		t.Fatalf("no discard line:\n%s", text)
	}
	// A disk with no room for the state even alone keeps the others and
	// discards the new one, logged.
	free.Store(0)
	store.max = 3 * int64(size)
	if err := os.WriteFile(part, bytes.Repeat([]byte("k"), 256<<10), 0o600); err != nil {
		t.Fatal(err)
	}
	seal("too large")
	if _, err := os.Stat(envelope("too large")); !os.IsNotExist(err) {
		t.Fatalf("a state with no room was kept: %v", err)
	}
	for _, scope := range []string{"newer", "newest"} {
		if _, err := os.Stat(envelope(scope)); err != nil {
			t.Fatalf("%s state after the state with no room: %v", scope, err)
		}
	}
	if !strings.Contains(logs.String(), "no room") {
		t.Fatalf("no line for the state with no room:\n%s", logs.String())
	}
}

// Plaintext slot files a crashed launch left, and an
// unfinished save in the store, are deleted when the provider starts; a
// saved state of the same engine build stays.
func TestPlaintextLeftoversDeletedAtStart(t *testing.T) {
	requireEnginePeer(t)
	sockets, cache := socketFolder(t), t.TempDir()
	slots := filepath.Join(sockets, "0123abcd", "slots")
	if err := os.MkdirAll(slots, 0o700); err != nil {
		t.Fatal(err)
	}
	plaintext := filepath.Join(slots, "s-0-1.bin")
	unfinished := filepath.Join(cache, "seal-1.tmp")
	for _, f := range []string{plaintext, unfinished} {
		if err := os.WriteFile(f, []byte("a chat's text"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	wrap := newTestKeyWrap(t)
	var kept string
	composed(t, newFakeLeases(), func(o *Options) {
		o.Engine.Sockets = sockets
		o.KeyWrap, o.PromptCache = wrap, cache
		saved := &promptStore{dir: cache, wrap: wrap}
		part := filepath.Join(t.TempDir(), "slot.bin")
		if err := os.WriteFile(part, []byte("state"), 0o600); err != nil {
			t.Fatal(err)
		}
		key := promptKey{Kind: "conversation", Partition: "p", Scope: "s", Model: "m", Engine: o.Engine.promptEngine()}
		if err := saved.seal(t.Context(), key, []string{part}); err != nil {
			t.Fatal(err)
		}
		kept = filepath.Join(cache, key.name())
	})
	for _, f := range []string{plaintext, unfinished} {
		if _, err := os.Stat(f); !os.IsNotExist(err) {
			t.Fatalf("%s stays after the start: %v", f, err)
		}
	}
	if _, err := os.Stat(kept); err != nil {
		t.Fatalf("the saved state of the same engine build: %v", err)
	}
}

func engineSaves(engine *slotEngine) int {
	engine.mu.Lock()
	defer engine.mu.Unlock()
	return engine.saves
}

// A planned stop saves a chat once for each turn: a chat whose last turn
// the store already keeps is not written again.
func TestASavedTurnIsNotWrittenAgain(t *testing.T) {
	engine := &slotEngine{slots: map[int]string{}}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t)}
	p := slotLaunch(t, h, engine, store, "b10825-oa.1", 1)
	turn := func(prompt string) {
		t.Helper()
		if outcome, cause := call(prompt, "A", false); outcome != wire.ChatResultOutcomeCompleted {
			t.Fatalf("%s: %s %s", prompt, outcome, cause)
		}
	}
	turn("chat A read this")
	h.saveConversations("engine", p)
	h.saveConversations("engine", p)
	if saves := engineSaves(engine); saves != 1 {
		t.Fatalf("one turn was saved %d times", saves)
	}
	turn("chat A again")
	h.saveConversations("engine", p)
	if saves := engineSaves(engine); saves != 2 {
		t.Fatalf("the new turn was not saved: %d saves", saves)
	}
}

// Before the engine writes a save, old states make room for its plain file
// and its envelope, least recently used first; a save with no room is not
// written at all, and its discard is logged. The disk never fills.
func TestASaveMakesRoomBeforeTheEngineWrites(t *testing.T) {
	logs := &lockedBuffer{}
	var free atomic.Uint64
	free.Store(1 << 40)
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t), logger: slog.New(slog.NewTextHandler(logs, nil)),
		free: func(string) (uint64, error) { return free.Load(), nil }}
	engine := &slotEngine{slots: map[int]string{}}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	p := slotLaunch(t, h, engine, store, "b10825-oa.1", 1)
	turn := func(prompt, chat string) {
		t.Helper()
		if outcome, cause := call(prompt, chat, false); outcome != wire.ChatResultOutcomeCompleted {
			t.Fatalf("%s: %s %s", prompt, outcome, cause)
		}
		h.saveConversations("engine", p)
	}
	turn("chat A read this", "A")
	envelopes := func() []string {
		found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
		return found
	}
	kept := envelopes()
	if len(kept) != 1 {
		t.Fatalf("A's save kept %v", kept)
	}
	info, err := os.Stat(kept[0])
	if err != nil {
		t.Fatal(err)
	}
	size := uint64(info.Size())
	// B's save, estimated at A's size, needs room for its plain file and its
	// envelope beside A: A goes first.
	free.Store(2*size + size/2)
	turn("chat B read this", "B")
	if now := envelopes(); len(now) != 1 || now[0] == kept[0] {
		t.Fatalf("after B's save the store keeps %v; A's state was %s", now, kept[0])
	}
	if !strings.Contains(logs.String(), "least recently used") {
		t.Fatalf("no discard line for A:\n%s", logs.String())
	}
	// No room at all: the engine is not asked to write.
	saves := engineSaves(engine)
	free.Store(0)
	turn("chat C read this", "C")
	if engineSaves(engine) != saves {
		t.Fatal("the engine wrote a save the disk has no room for")
	}
	if !strings.Contains(logs.String(), "no room: the save and its plain file would fill the volume") {
		t.Fatalf("no discard line for the save without room:\n%s", logs.String())
	}
}

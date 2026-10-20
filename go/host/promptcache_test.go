package host

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	acceptance "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
)

// testKeyWrap wraps data keys with one AES-256-GCM key bound to the scope
// and the associated data, as the credentials service's wrap@1 does.
type testKeyWrap struct{ aead cipher.AEAD }

func newTestKeyWrap(t *testing.T) *testKeyWrap {
	t.Helper()
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		t.Fatal(err)
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		t.Fatal(err)
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		t.Fatal(err)
	}
	return &testKeyWrap{aead: aead}
}

func (w *testKeyWrap) WrapKey(_ context.Context, scope string, key, aad []byte) ([]byte, error) {
	nonce := make([]byte, w.aead.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return nil, err
	}
	return w.aead.Seal(nonce, nonce, key, append([]byte(scope+"\x00"), aad...)), nil
}

func (w *testKeyWrap) UnwrapKey(_ context.Context, scope string, wrapped, aad []byte) ([]byte, error) {
	n := w.aead.NonceSize()
	if len(wrapped) < n {
		return nil, errors.New("mismatch")
	}
	return w.aead.Open(nil, wrapped[:n], wrapped[n:], append([]byte(scope+"\x00"), aad...))
}

// slotEngine answers chat requests and llama-server's slot save and
// restore: a slot holds the last prompt it served, a save writes it and its
// draft sidecar into the launch's slot folder, and a restore reads them
// back. It records what each chat request found in its slot.
type slotEngine struct {
	mu       sync.Mutex
	staging  string
	slots    map[int]string
	found    []string
	restores int
}

func (e *slotEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if rest, ok := strings.CutPrefix(r.URL.Path, "/slots/"); ok {
		slot, err := strconv.Atoi(rest)
		var body struct {
			Filename string `json:"filename"`
		}
		if err != nil || json.NewDecoder(r.Body).Decode(&body) != nil || strings.ContainsAny(body.Filename, `/\`) {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		path := filepath.Join(e.staging, body.Filename)
		switch r.URL.Query().Get("action") {
		case "save":
			err = errors.Join(os.WriteFile(path, []byte(e.slots[slot]), 0o600), os.WriteFile(path+".draft", []byte("draft of "+e.slots[slot]), 0o600))
		case "restore":
			var target, draft []byte
			target, err = os.ReadFile(path)
			if err == nil {
				draft, err = os.ReadFile(path + ".draft")
			}
			if err == nil && string(draft) != "draft of "+string(target) {
				err = errors.New("the draft state differs")
			}
			if err == nil {
				e.slots[slot] = string(target)
				e.restores++
			}
		default:
			err = errors.New("unknown action")
		}
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		fmt.Fprint(w, "{}")
		return
	}
	var body struct {
		Messages []struct {
			Content string `json:"content"`
		} `json:"messages"`
		Slot *int `json:"id_slot"`
	}
	if r.URL.Path != "/v1/chat/completions" || json.NewDecoder(r.Body).Decode(&body) != nil || body.Slot == nil || len(body.Messages) == 0 {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	e.found = append(e.found, e.slots[*body.Slot])
	e.slots[*body.Slot] = body.Messages[len(body.Messages)-1].Content
	w.Header().Set("Content-Type", "text/event-stream")
	fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n")
	fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
}

// A conversation's slot survives an engine restart in the persisted prompt
// cache (ruling 13, ruling BB §3). The production chat@3 path gives the
// request its cache scope and partition; before the engine stops, the
// conversation's slot, with its draft state, is saved and sealed; after the
// restart its next turn restores it into the slot it takes, before the
// request reaches the engine. Another program's conversation of the same
// name finds nothing, no plaintext stays in the launch's slot folder, and a
// damaged envelope is a miss that is removed.
func TestAConversationResumesFromThePersistedPromptCacheAfterARestart(t *testing.T) {
	engine := &slotEngine{slots: map[int]string{}}
	h, provider, subject, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t), max: DefaultPromptCacheMax}
	launch := func() *Process {
		engine.mu.Lock()
		defer engine.mu.Unlock()
		engine.staging = t.TempDir()
		engine.slots = map[int]string{}
		engine.restores = 0
		p := &Process{key: "fixture-key", cacheSlots: newCacheSlots(1),
			prompts: &enginePrompts{store: store, staging: engine.staging, model: "model", engine: "b10825-oa.1", layout: "--spec-type=draft-mtp", draft: true}}
		h.engineMu.Lock()
		h.engines["engine"] = p
		h.engineMu.Unlock()
		return p
	}
	first := launch()
	if outcome, cause := call("turn one", "session", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("turn one: %s %s", outcome, cause)
	}
	h.saveConversations("engine", first)
	envelopes, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
	if len(envelopes) != 1 {
		t.Fatalf("envelopes after the stop: %v", envelopes)
	}
	if left, _ := os.ReadDir(engine.staging); len(left) != 0 {
		t.Fatalf("plaintext slot files left in the launch folder: %v", left)
	}

	launch()
	if outcome, cause := call("turn two", "session", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("turn two: %s %s", outcome, cause)
	}
	if engine.restores != 1 || engine.found[len(engine.found)-1] != "turn one" {
		t.Fatalf("after the restart the turn found %q with %d restores, want turn one restored", engine.found, engine.restores)
	}

	// Another program's conversation of the same name has its own partition.
	launch()
	other := subject
	other.Program = "another-program"
	if got := chatAs(t, provider, other, "their turn", "session"); got != wire.ChatResultOutcomeCompleted {
		t.Fatalf("another program's turn: %s", got)
	}
	if engine.restores != 0 || engine.found[len(engine.found)-1] != "" {
		t.Fatalf("another program restored %d slots and found %q", engine.restores, engine.found[len(engine.found)-1])
	}

	// A damaged envelope is a miss, and is removed.
	raw, err := os.ReadFile(envelopes[0])
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-1] ^= 1
	if err := os.WriteFile(envelopes[0], raw, 0o600); err != nil {
		t.Fatal(err)
	}
	launch()
	if outcome, cause := call("turn three", "session", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("turn three: %s %s", outcome, cause)
	}
	if engine.restores != 0 {
		t.Fatal("a damaged envelope was restored")
	}
	if _, err := os.Stat(envelopes[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the damaged envelope stays: %v", err)
	}
}

// chatAs runs one chat@3 turn of conversation for subject to its end.
func chatAs(t *testing.T, provider *inference.Provider, subject inference.Subject, text, conversation string) wire.ChatResultOutcome {
	t.Helper()
	window := provider.GetChatHistoryWindow(subject)
	if window.Window == nil {
		t.Fatal("history window unavailable")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	admission := provider.StartV3(ctx, subject, wire.RequestV3{Identity: acceptance.RequestIdentity{Key: text, HistoryEpoch: window.Window.HistoryEpoch},
		Conversation: conversation, Target: wire.ChatTarget{Model: "fixture"}, Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser,
			Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}}}})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("%s admission: %+v", text, admission)
	}
	for cursor := int64(0); ; {
		page := provider.ObserveV3(ctx, subject, admission.Request, cursor, 256, 65536, 1000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("%s observation: %s", text, page.Outcome)
		}
		for _, event := range page.Events {
			if event.End != nil {
				return event.End.Outcome
			}
		}
		cursor = page.Next
		if page.AtEnd {
			t.Fatalf("%s ended without a terminal event", text)
		}
	}
}

// Ruling 14: Faster replies turned off removes every persisted envelope and
// keeps none; turned on again, conversations are kept as before.
func TestTurningFasterRepliesOffRemovesThePersistedPromptCache(t *testing.T) {
	engine := &slotEngine{slots: map[int]string{}, staging: t.TempDir()}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t), max: DefaultPromptCacheMax}
	h.options.Engine.prompts = store
	p := &Process{key: "fixture-key", cacheSlots: newCacheSlots(1),
		prompts: &enginePrompts{store: store, staging: engine.staging, model: "model", engine: "b10825-oa.1", layout: ""}}
	h.engineMu.Lock()
	h.engines["engine"] = p
	h.engineMu.Unlock()
	envelopes := func() int {
		found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
		return len(found)
	}
	if outcome, cause := call("turn one", "session", false); outcome != wire.ChatResultOutcomeCompleted {
		t.Fatalf("turn one: %s %s", outcome, cause)
	}
	h.saveConversations("engine", p)
	if envelopes() != 1 {
		t.Fatalf("%d envelopes after the stop, want 1", envelopes())
	}
	if err := h.SetPromptCachePolicy(false, 0); err != nil {
		t.Fatal(err)
	}
	h.saveConversations("engine", p)
	if envelopes() != 0 {
		t.Fatalf("%d envelopes with Faster replies off", envelopes())
	}
	if err := h.SetPromptCachePolicy(true, 0); err != nil {
		t.Fatal(err)
	}
	h.saveConversations("engine", p)
	if envelopes() != 1 {
		t.Fatalf("%d envelopes with Faster replies on again, want 1", envelopes())
	}
}

// Batch-2 ruling of 2026-12-05, item 3: Clear is a fresh prompt_cache_clear
// token. The first time the model host sees a token it removes every
// persisted envelope, and the conversation the engine holds then is not
// saved at its stop. The same token, read again after a restart, clears
// nothing more.
func TestClearRemovesThePersistedPromptCacheOncePerToken(t *testing.T) {
	engine := &slotEngine{slots: map[int]string{}, staging: t.TempDir()}
	h, _, _, call := chatSlotProvider(t, 1, streamingInProcess{handler: engine})
	h.warmClient = engineClient(h, nil, streamingInProcess{handler: engine})
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t), max: DefaultPromptCacheMax}
	h.options.Engine.prompts = store
	p := &Process{key: "fixture-key", cacheSlots: newCacheSlots(1),
		prompts: &enginePrompts{store: store, staging: engine.staging, model: "model", engine: "b10825-oa.1", layout: ""}}
	h.engineMu.Lock()
	h.engines["engine"] = p
	h.engineMu.Unlock()
	envelopes := func() int {
		found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
		return len(found)
	}
	turn := func(prompt string) {
		t.Helper()
		if outcome, cause := call(prompt, "session", false); outcome != wire.ChatResultOutcomeCompleted {
			t.Fatalf("%s: %s %s", prompt, outcome, cause)
		}
	}
	turn("turn one")
	h.saveConversations("engine", p)
	if envelopes() != 1 {
		t.Fatalf("%d envelopes after the stop, want 1", envelopes())
	}
	if err := h.ClearPromptCacheOnce("token-1"); err != nil {
		t.Fatal(err)
	}
	h.saveConversations("engine", p)
	if envelopes() != 0 {
		t.Fatalf("%d envelopes after Clear and the engine's stop, want 0", envelopes())
	}
	turn("turn two")
	h.saveConversations("engine", p)
	if err := h.ClearPromptCacheOnce("token-1"); err != nil {
		t.Fatal(err)
	}
	if envelopes() != 1 {
		t.Fatalf("%d envelopes after the same token again, want the new conversation's 1", envelopes())
	}
	if err := h.ClearPromptCacheOnce(""); err != nil || envelopes() != 1 {
		t.Fatalf("no token cleared: %v, %d envelopes", err, envelopes())
	}
	if err := h.ClearPromptCacheOnce("token-2"); err != nil || envelopes() != 0 {
		t.Fatalf("a new token: %v, %d envelopes, want 0", err, envelopes())
	}
}

// clearingKeyWrap applies a Clear token while the first seal wraps its key,
// as the person's Clear arriving while an engine's conversation is sealed.
type clearingKeyWrap struct {
	*testKeyWrap
	store *promptStore
	token string
	err   error
}

func (w *clearingKeyWrap) WrapKey(ctx context.Context, scope string, key, aad []byte) ([]byte, error) {
	if w.token != "" {
		_, w.err = w.store.clearOnce(w.token)
		w.token = ""
	}
	return w.testKeyWrap.WrapKey(ctx, scope, key, aad)
}

// A Clear that lands while a conversation is being sealed leaves no envelope
// of it: the seal that began before the Clear keeps nothing (batch-2 ruling
// of 2026-12-05, item 3).
func TestClearDuringASealKeepsNothingOfIt(t *testing.T) {
	store := &promptStore{dir: t.TempDir(), max: DefaultPromptCacheMax}
	wrap := &clearingKeyWrap{testKeyWrap: newTestKeyWrap(t), store: store, token: "token-1"}
	store.wrap = wrap
	slot := filepath.Join(t.TempDir(), "s-0.bin")
	if err := os.WriteFile(slot, []byte("saved slot state"), 0o600); err != nil {
		t.Fatal(err)
	}
	key := promptKey{Kind: "conversation", Partition: "app", Scope: "session", Model: "model", Engine: "engine"}
	if err := store.seal(context.Background(), key, []string{slot}); err != nil {
		t.Fatal(err)
	}
	if wrap.err != nil {
		t.Fatal(wrap.err)
	}
	if found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt)); len(found) != 0 {
		t.Fatalf("the seal beside Clear kept %v", found)
	}
	if err := store.seal(context.Background(), key, []string{slot}); err != nil {
		t.Fatal(err)
	}
	if found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt)); len(found) != 1 {
		t.Fatalf("a seal after Clear kept %d envelopes, want 1", len(found))
	}
}

// refusingKeyWrap is wrap@1 refusing this model host once refused is set.
type refusingKeyWrap struct {
	*testKeyWrap
	refused bool
}

func (w *refusingKeyWrap) WrapKey(ctx context.Context, scope string, key, aad []byte) ([]byte, error) {
	if w.refused {
		return nil, ErrKeyWrapRefused
	}
	return w.testKeyWrap.WrapKey(ctx, scope, key, aad)
}

func (w *refusingKeyWrap) UnwrapKey(ctx context.Context, scope string, wrapped, aad []byte) ([]byte, error) {
	if w.refused {
		return nil, ErrKeyWrapRefused
	}
	return w.testKeyWrap.UnwrapKey(ctx, scope, wrapped, aad)
}

// A model host that wrap@1 refuses keeps its prompt cache in memory only:
// it writes no envelope, removes none, and reports the refusal once (batch-2
// addendum of 2026-12-05, A2).
func TestARefusedModelHostKeepsItsPromptCacheInMemoryOnly(t *testing.T) {
	wrap := &refusingKeyWrap{testKeyWrap: newTestKeyWrap(t)}
	store := &promptStore{dir: t.TempDir(), wrap: wrap, max: DefaultPromptCacheMax}
	slot := filepath.Join(t.TempDir(), "s-0.bin")
	if err := os.WriteFile(slot, []byte("saved slot state"), 0o600); err != nil {
		t.Fatal(err)
	}
	key := promptKey{Kind: "conversation", Partition: "app", Scope: "session", Model: "model", Engine: "engine"}
	if err := store.seal(context.Background(), key, []string{slot}); err != nil {
		t.Fatal(err)
	}
	envelopes := func() int {
		found, _ := filepath.Glob(filepath.Join(store.dir, "*"+promptExt))
		return len(found)
	}
	wrap.refused = true
	dest := []string{filepath.Join(t.TempDir(), "r-0.bin")}
	_, err := store.open(context.Background(), key, dest)
	if !errors.Is(err, ErrKeyWrapRefused) {
		t.Fatalf("the first refusal answered %v, want its one logged refusal", err)
	}
	if envelopes() != 1 {
		t.Fatalf("a refused restore left %d envelopes, want the existing 1", envelopes())
	}
	if err := store.seal(context.Background(), key, []string{slot}); !errors.Is(err, errPromptRefused) {
		t.Fatalf("a seal after the refusal answered %v, want the unlogged errPromptRefused", err)
	}
	if _, err := store.open(context.Background(), key, dest); !errors.Is(err, errPromptMiss) {
		t.Fatalf("a restore after the refusal answered %v, want a miss", err)
	}
	if envelopes() != 1 {
		t.Fatalf("%d envelopes after the refusal, want the existing 1", envelopes())
	}
}

// A model Setup or the inventory hosts without an explicit content pin
// keeps the persisted prompt cache when its source holds current hashed
// evidence for the launch's file: the envelope binds that digest and size.
// Stale evidence keeps no cache, and the launch gets no launch pin.
func TestAnUnpinnedModelWithHashedEvidenceKeepsThePersistedPromptCache(t *testing.T) {
	digest := strings.Repeat("c", 64)
	model := Model{Name: "qwen3.6-35b-a3b", Store: "oa-chat-fixture", Object: "sha256:" + strings.Repeat("d", 64)}
	object := Object{Store: model.Store, ID: model.Object, Locator: "model.gguf", Size: 42}
	proof := content.Object{Locator: object.Locator, Size: object.Size, Modified: "2026-12-06T00:00:00Z", Digest: "sha256:" + digest, Evidence: content.EvidenceHashed}
	store := &promptStore{dir: t.TempDir(), wrap: newTestKeyWrap(t), max: DefaultPromptCacheMax}
	h := &Host{options: Options{Engine: Engine{prompts: store}, Source: defaultProofSource{proof: proof, current: true}}}
	engine := h.modelEngine(model, object)
	if engine.modelPin != nil {
		t.Fatal("hashed evidence created a launch pin")
	}
	prompts := engine.promptsFor(nil, t.TempDir())
	if prompts == nil || prompts.model != digest+":42" {
		t.Fatalf("prompt cache for an unpinned model with hashed evidence = %+v", prompts)
	}
	h.options.Source = defaultProofSource{proof: proof, current: false}
	if prompts := h.modelEngine(model, object).promptsFor(nil, t.TempDir()); prompts != nil {
		t.Fatalf("stale evidence kept a prompt cache: %+v", prompts)
	}
}

// A launch with a draft context keeps a persisted prompt cache only on a
// build whose slot files carry the draft's state: the b10825 build in a
// <file>.draft sidecar, b13122 inside the slot file itself.
func TestPromptsForFindsTheDraftWhereTheBuildKeepsIt(t *testing.T) {
	cases := map[string]struct{ kept, sidecar bool }{
		"":                   {false, false},
		slotStateWithDraft:   {true, true},
		slotStateDraftInline: {true, false},
	}
	for state, want := range cases {
		e := Engine{prompts: &promptStore{}, promptModel: "model:1"}
		e.Pin.SlotState = state
		p := e.promptsFor([]string{"--spec-type", "draft-mtp", "--spec-draft-n-max", "3"}, t.TempDir())
		if (p != nil) != want.kept {
			t.Fatalf("slot_state %q: cache kept %v, wanted %v", state, p != nil, want.kept)
		}
		if p != nil && (len(p.files("s0")) == 2) != want.sidecar {
			t.Fatalf("slot_state %q: slot files %q", state, p.files("s0"))
		}
	}
}

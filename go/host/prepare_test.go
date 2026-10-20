package host

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// A downloaded model is prepared once: the host loads it at the lowest
// standing, posts one request per prepared size to its engine, stops the
// engine and records the preparation. The same event again does nothing.
func TestADownloadedModelIsPreparedOnce(t *testing.T) {
	requireEnginePeer(t)
	warmFile := filepath.Join(t.TempDir(), "warm.txt")
	book := &freeBook{fakeLeases: newFakeLeases()}
	finished := make(chan string, 4)
	h := freeHost(t, book, func(o *Options) {
		o.Engine.Pin.Promise = true
		o.Engine.fixture = []string{"--fake-warm-file", warmFile}
	})
	h.prep.adapters = func() (string, error) { return "PCI\\VEN_TEST 1.2.3", nil }
	h.prep.finished = func(name string) { finished <- name }

	h.PrepareAfterDownload("tiny:1b")
	select {
	case <-finished:
	case <-t.Context().Done():
		t.Fatal("the preparation did not end")
	}
	raw, err := os.ReadFile(warmFile)
	if err != nil {
		t.Fatal(err)
	}
	var lengths []int
	for _, line := range strings.Fields(string(raw)) {
		n, err := strconv.Atoi(line)
		if err != nil {
			t.Fatal(err)
		}
		lengths = append(lengths, n)
	}
	if !slices.Equal(lengths, prepareSizes) {
		t.Fatalf("the engine evaluated prompts of %v tokens; want %v", lengths, prepareSizes)
	}
	if h.Loaded("tiny:1b") {
		t.Fatal("the prepared model stays loaded")
	}
	if r := h.readPrepareRecord(); len(r.Prepared) != 1 || len(r.Used) != 0 {
		t.Fatalf("the record holds %+v; want one preparation and no use", r)
	}

	h.PrepareAfterDownload("tiny:1b")
	select {
	case <-finished:
	case <-t.Context().Done():
		t.Fatal("the second preparation did not end")
	}
	if again, _ := os.ReadFile(warmFile); len(again) != len(raw) {
		t.Fatalf("a prepared model was prepared again: %q", again)
	}
}

// preparedHost is a host whose engine takes promises, on a fixed card, with
// a second model, other:1b; finished hears each preparation's end.
func preparedHost(t *testing.T, book *freeBook, fixture []string, adjust func(*Options)) (*Host, <-chan string) {
	t.Helper()
	finished := make(chan string, 8)
	h := freeHost(t, book, func(o *Options) {
		o.Engine.Pin.Promise = true
		o.Engine.fixture = fixture
		other := weightsFile(t, 4096)
		source := o.Source.(fakeSource)
		source.objects["fake/other"] = Object{Store: "fake", ID: "other", Path: other, File: "model.gguf", Family: "tiny", Size: 4096}
		o.Models = append(o.Models, Model{Name: "other:1b", Store: "fake", Object: "other"})
		if adjust != nil {
			adjust(o)
		}
	})
	h.prep.adapters = func() (string, error) { return "PCI\\VEN_TEST 1.2.3", nil }
	h.prep.finished = func(name string) { finished <- name }
	return h, finished
}

func waitPrepared(t *testing.T, finished <-chan string) {
	t.Helper()
	select {
	case <-finished:
	case <-t.Context().Done():
		t.Fatal("the preparation did not end")
	}
}

// A request for another model stops a preparation in the middle of its
// request and unloads the prepared model: the preparation ends although the
// engine never answers that request.
func TestARequestForAnotherModelUnloadsThePreparation(t *testing.T) {
	requireEnginePeer(t)
	never := filepath.Join(t.TempDir(), "never")
	h, finished := preparedHost(t, &freeBook{fakeLeases: newFakeLeases()}, []string{"--fake-completion-gate", never}, nil)
	posting := make(chan struct{}, len(prepareSizes))
	h.prep.posting = func(int) { posting <- struct{}{} }

	h.PrepareAfterDownload("tiny:1b")
	select {
	case <-posting:
	case <-t.Context().Done():
		t.Fatal("the preparation posted nothing")
	}
	if _, err := h.Ensure(t.Context(), "other:1b"); err != nil {
		t.Fatal(err)
	}
	waitPrepared(t, finished)
	if h.Loaded("tiny:1b") {
		t.Fatal("the preparation's model stays loaded after a request for another model")
	}
	if !h.Loaded("other:1b") {
		t.Fatal("the request's model is not loaded")
	}
}

// A preparation's engine has the prompt store a request's engine has, so a
// request that takes it over keeps the person's saved conversations; the
// preparation itself drops none of them.
func TestAPreparationKeepsTheSavedPromptCache(t *testing.T) {
	requireEnginePeer(t)
	var saved *promptStore
	var key promptKey
	h, finished := preparedHost(t, &freeBook{fakeLeases: newFakeLeases()}, nil, func(o *Options) {
		wrap, cache := newTestKeyWrap(t), t.TempDir()
		o.KeyWrap, o.PromptCache = wrap, cache
		object := o.Source.(fakeSource).objects["fake/tiny"]
		raw, err := os.ReadFile(object.Path)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(raw)
		o.Models[0].Content = &programfiles.File{Size: object.Size, SHA256: hex.EncodeToString(sum[:])}
		saved = &promptStore{dir: cache, wrap: wrap}
		key = promptKey{Kind: "conversation", Partition: "p", Scope: "s",
			Model: o.Models[0].Content.SHA256 + ":" + strconv.FormatInt(object.Size, 10), Engine: o.Engine.promptEngine()}
		part := filepath.Join(t.TempDir(), "slot.bin")
		if err := os.WriteFile(part, []byte("state"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := saved.seal(t.Context(), key, []string{part}); err != nil {
			t.Fatal(err)
		}
	})
	stores := make(chan bool, len(prepareSizes))
	h.prep.posting = func(int) {
		h.engineMu.Lock()
		p := h.engines[h.hosts["tiny:1b"]]
		h.engineMu.Unlock()
		stores <- p != nil && p.prompts != nil
	}
	h.PrepareAfterDownload("tiny:1b")
	waitPrepared(t, finished)
	if !<-stores {
		t.Fatal("the preparation's engine has no prompt store; a request that takes it over loses the saved conversations")
	}
	if !saved.holds(key) {
		t.Fatal("the preparation dropped a saved conversation")
	}
}

// failingPreparation is a host whose engine fails its load, after one
// preparation of tiny:1b.
func failingPreparation(t *testing.T) (*Host, *freeBook, <-chan string) {
	t.Helper()
	book := &freeBook{fakeLeases: newFakeLeases()}
	h, finished := preparedHost(t, book, []string{"--fake-fail-line", "llama_model_load: error loading model"}, nil)
	h.PrepareAfterDownload("tiny:1b")
	waitPrepared(t, finished)
	return h, book, finished
}

// A failed preparation is recorded with its cause and not tried again
// while its key stays the same.
func TestAFailedPreparationDoesNotRepeatAtStart(t *testing.T) {
	requireEnginePeer(t)
	h, book, finished := failingPreparation(t)
	r := h.readPrepareRecord()
	if len(r.Failed) != 1 || r.Failed[0].Cause == "" || len(r.Prepared) != 0 {
		t.Fatalf("the record holds %+v; want one failure with its cause", r)
	}
	loads := book.freeCalls()
	h.PrepareAfterDownload("tiny:1b")
	waitPrepared(t, finished)
	if book.freeCalls() != loads {
		t.Fatal("a failed preparation was tried again under the same key")
	}
}

// A preparation's failed load leaves no refusal for the person's requests.
func TestAPreparationFailureDoesNotRefuseARequest(t *testing.T) {
	requireEnginePeer(t)
	h, _, _ := failingPreparation(t)
	h.loadMu.Lock()
	_, refused := h.loadFailures["tiny:1b"]
	h.loadMu.Unlock()
	if refused {
		t.Fatal("a preparation's failure refuses the person's requests")
	}
}

// On battery no preparation starts, and one that is running stops before
// its next request and unloads; the model stays queued.
func TestNoPreparationOnBattery(t *testing.T) {
	requireEnginePeer(t)
	h, finished := preparedHost(t, &freeBook{fakeLeases: newFakeLeases()}, nil, nil)
	var battery atomic.Bool
	battery.Store(true)
	h.prep.onBattery = battery.Load
	h.PrepareAfterDownload("tiny:1b")
	h.prep.mu.Lock()
	running, queued := h.prep.running, slices.Contains(h.prep.queue, "tiny:1b")
	h.prep.mu.Unlock()
	if running || !queued {
		t.Fatalf("on battery: running %v, queued %v; want queued and not running", running, queued)
	}

	battery.Store(false)
	h.prep.posting = func(int) { battery.Store(true) }
	h.startPrepare()
	waitPrepared(t, finished)
	if h.Loaded("tiny:1b") {
		t.Fatal("a preparation stopped on battery leaves its model loaded")
	}
	if r := h.readPrepareRecord(); len(r.Prepared) != 0 || len(r.Failed) != 0 {
		t.Fatalf("a preparation stopped on battery is recorded: %+v", r)
	}
	h.prep.mu.Lock()
	queued = slices.Contains(h.prep.queue, "tiny:1b")
	h.prep.mu.Unlock()
	if !queued {
		t.Fatal("a preparation stopped on battery is not queued again")
	}
}

// A preparation refused because another holder has the memory is no
// failure: it records nothing, stays queued, and runs when an engine's stop
// gives memory back.
func TestAPreparationWithoutFreeMemoryWaitsForMemory(t *testing.T) {
	requireEnginePeer(t)
	book := &freeBook{fakeLeases: newFakeLeases(), held: true}
	h, finished := preparedHost(t, book, nil, nil)
	h.PrepareAfterDownload("tiny:1b")
	waitPrepared(t, finished)
	if r := h.readPrepareRecord(); len(r.Prepared) != 0 || len(r.Failed) != 0 {
		t.Fatalf("a refusal for held memory is recorded: %+v", r)
	}
	h.prep.mu.Lock()
	queued := slices.Contains(h.prep.queue, "tiny:1b")
	h.prep.mu.Unlock()
	if !queued {
		t.Fatal("a preparation refused for held memory is not queued")
	}

	book.setHeld(false)
	if _, err := h.Ensure(t.Context(), "other:1b"); err != nil {
		t.Fatal(err)
	}
	h.Unload("other:1b", "its memory is given back")
	waitPrepared(t, finished)
	if r := h.readPrepareRecord(); len(r.Prepared) != 1 {
		t.Fatalf("after memory was given back the record holds %+v; want one preparation", r)
	}
}

// A request that takes a preparation's engine over keeps its model in
// memory: the host takes one loan of it without give_up_after, which marks
// the lender's holding kept after the flagged loan ends.
func TestATakenOverPreparationKeepsItsModelInMemory(t *testing.T) {
	requireEnginePeer(t)
	never := filepath.Join(t.TempDir(), "never")
	lender := &flagLender{}
	h, finished := preparedHost(t, &freeBook{fakeLeases: newFakeLeases()}, []string{"--fake-completion-gate", never}, func(o *Options) {
		o.Engine.Borrowing = lender
	})
	posting := make(chan struct{}, len(prepareSizes))
	h.prep.posting = func(int) {
		h.engineMu.Lock()
		// The stand-in engine reads its file; this names the model a lent
		// launch would have borrowed.
		h.engines[h.hosts["tiny:1b"]].loanModel = loanModel
		h.engineMu.Unlock()
		posting <- struct{}{}
	}
	h.PrepareAfterDownload("tiny:1b")
	select {
	case <-posting:
	case <-t.Context().Done():
		t.Fatal("the preparation posted nothing")
	}
	if _, err := h.Ensure(t.Context(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	waitPrepared(t, finished)
	if lender.plain != 1 || len(lender.flagged) != 0 {
		t.Fatalf("the takeover lent %d plain and %d flagged loans; want one plain loan", lender.plain, len(lender.flagged))
	}
	if !h.Loaded("tiny:1b") {
		t.Fatal("the request's engine stopped")
	}
}

// lockingHandler takes mu as the host logs a finished load, which is the last
// thing it does before it notes the model's use.
type lockingHandler struct {
	slog.Handler
	once *sync.Once
	mu   sync.Locker
}

func (l lockingHandler) Handle(ctx context.Context, r slog.Record) error {
	starts := false
	r.Attrs(func(a slog.Attr) bool {
		starts = starts || a.Key == "phase" && a.Value.String() == "start"
		return !starts
	})
	if r.Message == "model load" && !starts {
		l.once.Do(l.mu.Lock)
	}
	return l.Handler.Handle(ctx, r)
}

// earlyClose is how long a host that does not wait gets to close: such a host
// closed within 10 ms here. A slower one passes this step and fails on the
// record.
const earlyClose = time.Second

// Close returns after the note of a model's use is written, so nothing of the
// host writes its record later. The note waits here until Close has begun.
func TestCloseWaitsForTheNoteOfAUse(t *testing.T) {
	requireEnginePeer(t)
	h, _ := preparedHost(t, &freeBook{fakeLeases: newFakeLeases()}, nil, nil)
	h.loadLogger = slog.New(lockingHandler{h.loadLogger.Handler(), new(sync.Once), &h.context.mu})
	if _, err := h.Ensure(t.Context(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	closed := make(chan struct{})
	go func() { h.Close(); close(closed) }()
	select {
	case <-closed:
		t.Error("the host closed while its note of a use was still to be written")
	case <-time.After(earlyClose):
	}
	h.context.mu.Unlock()
	<-closed
	if r := h.readPrepareRecord(); len(r.Used) != 1 || r.Used[0].Model != "tiny:1b" {
		t.Fatalf("the closed host's record holds the uses %+v; want tiny:1b", r.Used)
	}
}

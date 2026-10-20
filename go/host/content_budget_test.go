package host

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine/base"
	storage "github.com/openabstractions/abstraction-storage/go"
	storageclient "github.com/openabstractions/abstraction-storage/go/client"
	storageservice "github.com/openabstractions/abstraction-storage/go/service"
)

// budgetStore serves stored lists over the storage service and its client,
// as the model host reads them.
func budgetStore(t *testing.T, lists int, size int) (func(context.Context, string) (io.ReadCloser, error), []string) {
	t.Helper()
	if runtime.GOOS == "darwin" {
		t.Skip("current Program proof limitation")
	}
	dir := t.TempDir()
	if runtime.GOOS != "windows" {
		if err := os.Chmod(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	root := filepath.Join(dir, "content")
	store, err := storage.NewContentStore("fixture", root)
	if err != nil {
		t.Fatal(err)
	}
	var digests []string
	for i := range lists {
		m := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: fmt.Sprintf("%d %s", i, strings.Repeat("x", size))}}}
		list := append(append([]byte("["), wire.EncodeChatMessageAt(&m, 1)...), ']')
		digest := digestOf(list)
		if err := os.WriteFile(filepath.Join(root, "blobs", "sha256-"+strings.TrimPrefix(digest, "sha256:")), list, 0o600); err != nil {
			t.Fatal(err)
		}
		digests = append(digests, digest)
	}
	allow := func(ctx context.Context, p *identity.Peer, _ string) error {
		if p == nil {
			return errors.New("denied")
		}
		return ctx.Err()
	}
	endpoint := listen.Endpoint(fmt.Sprintf("modelhost-budget-%d-%d", os.Getpid(), budgetSeq.Add(1)))
	h, err := storageservice.Listen(endpoint, store, allow)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- h.Serve(ctx) }()
	t.Cleanup(func() {
		cancel()
		h.Close()
		<-done
	})
	return StoredContent(storageclient.NewWithTransport(listen.FrameClient{Endpoint: endpoint})), digests
}

// Two turns that read many lists at once share the budget: the calls in
// flight never pass it, and both turns finish. A third chat's first read
// starts as the others finish reads, well inside one call's wait.
func TestChatEngineTurnsShareTheContentBudget(t *testing.T) {
	stored, digests := budgetStore(t, 40, 256<<10)
	budget := NewContentBudget(6)
	turn := ChatEngineTurn{Stored: stored, Reads: budget}
	errs := make(chan error, 2)
	for i := range 2 {
		lists := digests[i*20 : i*20+20]
		go func() {
			_, err := turn.plan(t.Context(), wire.ChatContentV4{MessageLists: lists})
			errs <- err
		}()
	}
	for {
		budget.mu.Lock()
		turns := budget.turns
		budget.mu.Unlock()
		if turns == 2 {
			break
		}
		runtime.Gosched()
	}
	start := time.Now()
	if _, err := turn.plan(t.Context(), wire.ChatContentV4{MessageLists: digests[:1]}); err != nil {
		t.Fatal(err)
	}
	// The client waits 5 s for one call (NewWithTransport).
	if waited := time.Since(start); waited > 5*time.Second/2 {
		t.Errorf("a third chat's first list took %v", waited)
	}
	for range 2 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	budget.mu.Lock()
	defer budget.mu.Unlock()
	if budget.most > budget.total || budget.most < 2 {
		t.Fatalf("at most %d calls in flight on a budget of %d", budget.most, budget.total)
	}
	if budget.used != 0 || budget.turns != 0 {
		t.Fatalf("%d calls and %d turns left after the turns", budget.used, budget.turns)
	}
}

// A loaded engine's second turn plans its lists from their counts: it opens
// each list for the start check and the texts alone. A part of a counted list
// that went missing ends the turn "content:unknown" with no answer text.
func TestChatEngineCountsListsOnce(t *testing.T) {
	ch := startChatEngine(t)
	texts := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	digests, _ := listsOf(texts, 4)
	part := texts.put([]byte("a stored part"))
	m := wire.ChatMessage{Role: wire.RoleTool, Parts: []wire.ChatInputPart{{Kind: wire.PartKindToolResult, CallID: "c1", Digest: part}}}
	withPart := texts.put(append(append([]byte("["), wire.EncodeChatMessageAt(&m, 1)...), ']'))
	var opened atomic.Int32
	stored := func(ctx context.Context, digest string) (io.ReadCloser, error) {
		opened.Add(1)
		return texts.Open(ctx, digest)
	}
	s := engineChat(t.Context(), 0, ch, "m", stored, nil)
	s.Turn.MaxTokens = 64
	run := func(key string, lists []string) []wire.ChatEvent {
		t.Helper()
		opened.Store(0)
		content := wire.ChatContentV4{MessageLists: lists, Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "?"}}}}}
		window, _ := s.GetHistoryWindow()
		admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: key, HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content})
		if admission.Outcome != wire.ChatStartOutcomeAccepted {
			t.Fatalf("start: %+v", admission)
		}
		var events []wire.ChatEvent
		for page := (wire.ChatPage{}); !page.AtEnd; {
			page, _ = s.Observe(admission.Request, int64(len(events)), 256, 1<<20, 30000)
			if page.Outcome != wire.PageOutcomePage {
				t.Fatalf("observe: %+v", page)
			}
			events = append(events, page.Events...)
		}
		texts.waitClosed(t)
		return events
	}
	lists := append(digests, withPart)
	first := run("first", lists)
	if n := opened.Load(); n != 3*5+2 {
		t.Fatalf("the first turn opened %d streams, want check, plan and texts of 5 lists and the part twice", n)
	}
	second := run("second", lists)
	if n := opened.Load(); n != 2*5+1 {
		t.Fatalf("the second turn opened %d streams, want check and texts of 5 lists and the part once", n)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("the turns answered %+v, then %+v", first, second)
	}
	texts.mu.Lock()
	delete(texts.objects, part)
	texts.mu.Unlock()
	missing := run("missing", lists)
	end := missing[len(missing)-1].End
	if end == nil || end.Outcome != wire.ChatResultOutcomeFailed || end.Cause != "content:unknown" {
		t.Fatalf("a missing part ended %+v", missing[len(missing)-1])
	}
	for _, e := range missing {
		if e.Part != nil {
			t.Fatalf("a turn with a missing part answered %+v", e.Part)
		}
	}
}

// A loaded engine keeps a thousandth of its resident memory in list counts,
// and one frame when it reports none.
func TestListCountsLimitFollowsTheEngine(t *testing.T) {
	loaded := &base.Loaded{Resident: []base.DeviceMemory{{Used: 30 << 30}, {Used: 6 << 30}}}
	if got := listCountsLimit(loaded); got != (36<<30)/1000 {
		t.Fatalf("a 36 GiB engine keeps %d bytes", got)
	}
	if got := listCountsLimit(&base.Loaded{}); got != storedListMax {
		t.Fatalf("an engine with no resident memory keeps %d bytes", got)
	}
}

// budgetSeq numbers the fixture endpoints of one test process.
var budgetSeq atomic.Int64

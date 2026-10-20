package host

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/metrics"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	chatengine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// TestRelayedChatReachesTheEngineFromTheSealedStore sends chats of 24 and
// 100 MiB, stored as message lists, through the model host's chat-engine@1
// turn to the C++ stand-in engine: the model host reads each list from the
// store as the relayed request does, and the engine reads every byte equal.
// It logs the peak heap of the model host, the engine's peak memory and the
// time to the engine's first texts byte.
func TestRelayedChatReachesTheEngineFromTheSealedStore(t *testing.T) {
	if !measuredWithStoppedWorldHere(t) {
		return
	}
	ctx := t.Context()
	store := fileTexts{dir: t.TempDir()}
	ch := startChatEngine(t)
	turn := ChatEngineTurn{Client: chatengine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Stored: store.Open}
	s := &ChatService{Context: ctx, Turn: turn, Server: "modelhost", Failed: func(err error) { t.Logf("the turn failed: %v", err) }}
	tool := wire.ChatTool{Name: "stream", Description: "s", Parameters: "{}"}

	for _, size := range []int{24 << 20, 100 << 20} {
		var lists []string
		var want fnvSum
		want.write([]byte(tool.Description + tool.Parameters))
		messages := 0
		for written := 0; written < size; {
			var list [][]byte
			for len(list) < 3 && written < size {
				text := fmt.Sprintf("%d:%s", messages, strings.Repeat("t", 300<<10))
				m := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: text}}}
				list = append(list, wire.EncodeChatMessageAt(&m, 1))
				want.write([]byte(text))
				written += len(text)
				messages++
			}
			body := append(append([]byte("["), bytes.Join(list, []byte(","))...), ']')
			lists = append(lists, store.put(t, body))
		}
		want.write([]byte("?"))
		messages++
		request := wire.ChatContentV4{MessageLists: lists, Tools: []wire.ChatTool{tool},
			Messages: []wire.ChatMessage{{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "?"}}}}}

		runtime.GC()
		var base runtime.MemStats
		runtime.ReadMemStats(&base)
		var peak atomic.Uint64
		stop, sampled := make(chan struct{}), make(chan struct{})
		go func() {
			defer close(sampled)
			// runtime/metrics reads the heap without stopping the world, so
			// the sampling does not slow the turn it measures.
			// A sample every two milliseconds leaves the cores to the turn.
			tick := time.NewTicker(2 * time.Millisecond)
			defer tick.Stop()
			sample := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}, {Name: "/memory/classes/heap/unused:bytes"}}
			for {
				metrics.Read(sample)
				if inuse := sample[0].Value.Uint64() + sample[1].Value.Uint64(); inuse > peak.Load() {
					peak.Store(inuse)
				}
				select {
				case <-stop:
					return
				case <-tick.C:
				}
			}
		}()
		began := time.Now()
		window, _ := s.GetHistoryWindow()
		admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: fmt.Sprint(size), HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: request})
		if admission.Outcome != wire.ChatStartOutcomeAccepted {
			t.Fatalf("start: %+v", admission)
		}
		var text, reasoning string
		var first time.Duration
		var end *wire.ChatResult
		for cursor := int64(0); ; {
			page, _ := s.Observe(admission.Request, cursor, 256, 1<<20, 30000)
			if page.Outcome != wire.PageOutcomePage {
				t.Fatalf("observe: %+v", page)
			}
			for _, e := range page.Events {
				if e.End != nil {
					end = e.End
				}
				if e.Part != nil && e.Part.Kind == wire.ChatPartKindText {
					text += e.Part.Text
				}
				if e.Part != nil && e.Part.Kind == wire.ChatPartKindReasoning {
					if reasoning == "" {
						first = time.Since(began)
					}
					reasoning += e.Part.Text
				}
			}
			cursor += int64(len(page.Events))
			if page.AtEnd {
				break
			}
		}
		took := time.Since(began)
		close(stop)
		<-sampled
		if expect := fmt.Sprintf("%d 0 %d %d", messages, want.length, want.hash); text != expect {
			t.Fatalf("%d MiB: the engine read %q, want %q; the turn ended %+v", size>>20, text, expect, end)
		}
		above := peak.Load() - min(peak.Load(), base.HeapInuse)
		t.Logf("%d MiB stored chat: model host live heap peak %.1f MiB above start; engine %s; first texts byte at the engine after %v; whole turn %v",
			size>>20, float64(above)/(1<<20), strings.TrimSpace(strings.TrimPrefix(reasoning, "first")), first, took)
		// Memory follows the read window, not the stored chat: 64 reads of
		// 64 KiB with their copies, measured at 14.5 to 26.4 MiB for the
		// 100 MiB chat. The 24 MiB chat only logs.
		if size == 100<<20 && above > 32<<20 {
			t.Fatalf("the 100 MiB stored chat peaked %d bytes above start; the read window holds at most 32 MiB", above)
		}
	}
}

// fnvSum is FNV-1a 64 over the bytes the engine should read on texts.
type fnvSum struct{ hash, length uint64 }

func (f *fnvSum) write(p []byte) {
	if f.hash == 0 {
		f.hash = 1469598103934665603
	}
	for _, b := range p {
		f.hash = (f.hash ^ uint64(b)) * 1099511628211
	}
	f.length += uint64(len(p))
}

// TestNewestMessageInTheLastListReachesTheEngine starts a chat whose
// messages travel only in stored lists: the newest message alone passes one
// frame, so it is the last list and messages is empty. The engine reads the
// earlier list and the newest message in order. A request with neither
// messages nor lists is invalid as messages:none.
func TestNewestMessageInTheLastListReachesTheEngine(t *testing.T) {
	if !measuredWithStoppedWorldHere(t) {
		return
	}
	ctx := t.Context()
	store := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	turn := ChatEngineTurn{Client: chatengine.ChatEngineClient{Channel: startChatEngine(t)}, Model: "m", MaxTokens: 64, Stored: store.Open}
	s := &ChatService{Context: ctx, Turn: turn, Server: "modelhost", Failed: func(err error) { t.Logf("the turn failed: %v", err) }}
	window, _ := s.GetHistoryWindow()
	start := func(key string, c wire.ChatContentV4) wire.ChatAdmission {
		admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: key, HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: c})
		return admission
	}

	if a := start("none", wire.ChatContentV4{}); a.Outcome != wire.ChatStartOutcomeInvalid || a.Reason != "messages:none" {
		t.Fatalf("neither messages nor lists: %+v", a)
	}

	tool := wire.ChatTool{Name: "stream", Description: "s", Parameters: "{}"}
	var want fnvSum
	want.write([]byte(tool.Description + tool.Parameters))
	var lists []string
	// The newest message is 4,096 parts of 4,000 bytes, 16 MiB: no part
	// passes a frame alone, and the message does.
	newest := wire.ChatMessage{Role: wire.RoleUser}
	for i := range 4096 {
		newest.Parts = append(newest.Parts, wire.ChatInputPart{Kind: wire.PartKindText, Text: fmt.Sprintf("%04d%s", i, strings.Repeat("n", 3996))})
	}
	earlier := wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "earlier"}}}
	for _, m := range []wire.ChatMessage{earlier, newest} {
		body := append(append([]byte("["), wire.EncodeChatMessageAt(&m, 1)...), ']')
		lists = append(lists, store.put(body))
		for _, part := range m.Parts {
			want.write([]byte(part.Text))
		}
	}
	// The claim is that the turn never holds the message whole, so each
	// sample is live memory: a forced collection first, then the bytes the
	// last cycle found reachable.
	live := []metrics.Sample{{Name: "/gc/heap/live:bytes"}}
	liveNow := func() uint64 {
		runtime.GC()
		metrics.Read(live)
		return live[0].Value.Uint64()
	}
	base := liveNow()
	var peak atomic.Uint64
	stop, sampled := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(sampled)
		tick := time.NewTicker(10 * time.Millisecond)
		defer tick.Stop()
		for {
			if now := liveNow(); now > peak.Load() {
				peak.Store(now)
			}
			select {
			case <-stop:
				return
			case <-tick.C:
			}
		}
	}()
	admission := start("lists", wire.ChatContentV4{MessageLists: lists, Tools: []wire.ChatTool{tool}})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var text string
	var events []string
	for cursor := int64(0); ; {
		page, _ := s.Observe(admission.Request, cursor, 256, 1<<20, 30000)
		if page.Outcome != wire.PageOutcomePage {
			t.Fatalf("observe: %+v", page)
		}
		for _, e := range page.Events {
			events = append(events, fmt.Sprintf("%+v", e.End))
			if e.Part != nil && e.Part.Kind == wire.ChatPartKindText {
				text += e.Part.Text
			}
		}
		cursor += int64(len(page.Events))
		if page.AtEnd {
			break
		}
	}
	close(stop)
	<-sampled
	above := peak.Load() - min(peak.Load(), base)
	t.Logf("a %d MiB newest message from the last list: model host live heap peak %.1f MiB above start", want.length>>20, float64(above)/(1<<20))
	// The turn's live memory does not grow with the message. The bound on
	// read-ahead itself is proved by TestReadAheadStaysInsideTheShare in the
	// storage service and TestListsAheadStayInsideTheShare in the model host.
	if above > 8<<20 {
		t.Fatalf("the turn's heap peaked %d bytes above start for a %d byte message read in steps", above, want.length)
	}
	if expect := fmt.Sprintf("%d 0 %d %d", 2, want.length, want.hash); text != expect {
		t.Fatalf("the engine read %q, want %q; events %v", text, expect, events)
	}
}

const stoppedWorldChild = "OA_TEST_STOPPED_WORLD_CHILD"

const stoppedWorldMark = "heap measured with the world stopped for each collection"

// measuredWithStoppedWorldHere runs the calling test again in a child
// process with GODEBUG=gcstoptheworld=1 and answers true in that child,
// where the test measures. A concurrent collection counts what the program
// allocates while it marks as live for that cycle; a collection that stops
// the program counts only what is reachable. The parent answers false after
// the child has passed and has reported that the setting was on.
func measuredWithStoppedWorldHere(t *testing.T) bool {
	t.Helper()
	if os.Getenv(stoppedWorldChild) == "1" {
		if !strings.Contains(","+os.Getenv("GODEBUG")+",", ",gcstoptheworld=1,") {
			t.Fatalf("the measuring child runs without gcstoptheworld=1: GODEBUG=%q", os.Getenv("GODEBUG"))
		}
		t.Log(stoppedWorldMark)
		return true
	}
	godebug := "gcstoptheworld=1"
	if prior := os.Getenv("GODEBUG"); prior != "" {
		godebug = prior + "," + godebug
	}
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$", "-test.count=1", "-test.v")
	cmd.Env = append(os.Environ(), stoppedWorldChild+"=1", "GODEBUG="+godebug)
	out, err := cmd.CombinedOutput()
	for _, line := range strings.Split(strings.TrimRight(string(out), "\n"), "\n") {
		t.Log(line)
	}
	if err != nil {
		t.Fatalf("the measuring child failed: %v", err)
	}
	if !strings.Contains(string(out), stoppedWorldMark) {
		t.Fatal("the measuring child did not report gcstoptheworld=1")
	}
	return false
}

// fileTexts keeps stored lists in files, outside the heap the tests
// measure, as the runtime's sealed store keeps them on disk.
type fileTexts struct{ dir string }

func (f fileTexts) put(t *testing.T, b []byte) string {
	t.Helper()
	sum := sha256.Sum256(b)
	if err := os.WriteFile(filepath.Join(f.dir, hex.EncodeToString(sum[:])), b, 0o600); err != nil {
		t.Fatal(err)
	}
	return "sha256:" + hex.EncodeToString(sum[:])
}

func (f fileTexts) Open(_ context.Context, digest string) (io.ReadCloser, error) {
	name, ok := strings.CutPrefix(digest, "sha256:")
	if !ok || len(name) != 64 || strings.ContainsAny(name, `/\.`) {
		return nil, errStoredUnknown
	}
	file, err := os.Open(filepath.Join(f.dir, name))
	if errors.Is(err, os.ErrNotExist) {
		return nil, errStoredUnknown
	}
	return file, err
}

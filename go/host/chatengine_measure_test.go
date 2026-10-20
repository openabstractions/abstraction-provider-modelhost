package host

import (
	"os"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	engine "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
)

// TestChatEngineMeasure sends a 24 MiB chat of 80 messages through
// ChatService to the C++ stand-in engine and logs the host's peak heap above
// its start and the turn's time. It runs when OA_MEASURE is set.
func TestChatEngineMeasure(t *testing.T) {
	if os.Getenv("OA_MEASURE") == "" {
		t.Skip("set OA_MEASURE to measure")
	}
	ch := startChatEngine(t)
	var messages []wire.ChatMessage
	piece := strings.Repeat("m", 24<<20/80)
	for i := range 80 {
		messages = append(messages, wire.ChatMessage{Role: wire.RoleUser, Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: piece[:len(piece)-i%2]}}})
	}
	content := wire.ChatContentV4{Messages: messages}
	store := &storedTexts{objects: map[string][]byte{}, closed: make(chan struct{}, 1)}
	shape := "inline"
	if os.Getenv("OA_MEASURE") == "stored" {
		shape = "stored"
		var list [][]byte
		for _, m := range messages[:79] {
			list = append(list, wire.EncodeChatMessageAt(&m, 1))
			if len(list) == 3 {
				content.MessageLists = append(content.MessageLists, store.put([]byte("["+string(bytesJoin(list))+"]")))
				list = nil
			}
		}
		for _, b := range list {
			content.MessageLists = append(content.MessageLists, store.put([]byte("["+string(b)+"]")))
		}
		content.Messages = messages[79:]
		messages = nil
	}
	s := &ChatService{Context: t.Context(), Turn: ChatEngineTurn{Client: engine.ChatEngineClient{Channel: ch}, Model: "m", MaxTokens: 64, Stored: store.Open}, Server: "modelhost"}
	runtime.GC()
	var base runtime.MemStats
	runtime.ReadMemStats(&base)
	var peak atomic.Uint64
	stop := make(chan struct{})
	sampled := make(chan struct{})
	go func() {
		defer close(sampled)
		var m runtime.MemStats
		for {
			runtime.ReadMemStats(&m)
			if m.HeapInuse > peak.Load() {
				peak.Store(m.HeapInuse)
			}
			select {
			case <-stop:
				return
			default:
				runtime.Gosched()
			}
		}
	}()
	began := time.Now()
	window, _ := s.GetHistoryWindow()
	admission, _ := s.V4().Start(wire.RequestV4{Identity: acceptance.RequestIdentity{Key: "m", HistoryEpoch: window.Window.HistoryEpoch, Attempt: 1}, Content: content})
	if admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("start: %+v", admission)
	}
	var n int64
	for page := (wire.ChatPage{}); !page.AtEnd; {
		page, _ = s.Observe(admission.Request, n, 256, 1<<20, 30000)
		n += int64(len(page.Events))
	}
	took := time.Since(began)
	close(stop)
	<-sampled
	t.Logf("24 MiB %s chat: host heap peak %.1f MiB above its start, %v", shape, float64(peak.Load()-min(peak.Load(), base.HeapInuse))/(1<<20), took)
}

func bytesJoin(list [][]byte) []byte {
	var out []byte
	for i, b := range list {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, b...)
	}
	return out
}

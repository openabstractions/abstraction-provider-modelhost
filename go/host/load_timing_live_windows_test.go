//go:build windows

package host

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/residency"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/snapshot"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/source"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// hubHome is an isolated home whose Hugging Face cache holds one model.
type hubHome struct {
	dir, store, manifest, linked string
	info                         os.FileInfo
}

// liveHubHome makes an isolated home holding modelFile in the Hugging Face
// cache's own layout: the blob named by its SHA-256, and the snapshot file a
// relative symbolic link to it, as the hub writes them. The blob is a copy,
// streamed, so the model file itself is neither linked nor changed. digest
// is the file's "sha256:" digest; empty hashes the copy as it streams.
// MODELHOST_LIVE_HOME names a home prepared once in that layout (the blob
// copied there unbuffered), which a large model needs: nothing is copied,
// and digest must be given.
func liveHubHome(t *testing.T, modelFile, digest string) hubHome {
	t.Helper()
	home := os.Getenv("MODELHOST_LIVE_HOME")
	if home == "" {
		home = t.TempDir()
	}
	const revision = "0000000000000000000000000000000000000000"
	repo := filepath.Join(home, ".cache", "huggingface", "hub", "models--oa-test--loan-GGUF")
	snapshotDir := filepath.Join(repo, "snapshots", revision)
	for _, d := range []string{snapshotDir, filepath.Join(repo, "blobs"), filepath.Join(repo, "refs")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if os.Getenv("MODELHOST_LIVE_HOME") == "" {
		src, err := os.Open(modelFile)
		if err != nil {
			t.Fatal(err)
		}
		tmp := filepath.Join(repo, "blobs", "copy.incomplete")
		dst, err := os.Create(tmp)
		if err != nil {
			src.Close()
			t.Fatal(err)
		}
		h := sha256.New()
		_, err = io.Copy(io.MultiWriter(dst, h), bufio.NewReaderSize(src, 8<<20))
		src.Close()
		if err = errors.Join(err, dst.Close()); err != nil {
			t.Fatal(err)
		}
		if digest == "" {
			digest = "sha256:" + hex.EncodeToString(h.Sum(nil))
		}
		if err := os.Rename(tmp, filepath.Join(repo, "blobs", strings.TrimPrefix(digest, "sha256:"))); err != nil {
			t.Fatal(err)
		}
	} else if digest == "" {
		t.Fatal("MODELHOST_LIVE_HOME needs MODELHOST_LIVE_MODEL_DIGEST")
	}
	name := filepath.Base(modelFile)
	if !strings.HasSuffix(strings.ToLower(name), ".gguf") {
		name += ".gguf"
	}
	linked := filepath.Join(snapshotDir, name)
	if _, err := os.Lstat(linked); err != nil {
		if err := os.Symlink("../../blobs/"+strings.TrimPrefix(digest, "sha256:"), linked); err != nil {
			t.Fatalf("link the snapshot to its blob (Developer Mode allows symbolic links): %v", err)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, "refs", "main"), []byte(revision), 0o644); err != nil {
		t.Fatal(err)
	}
	isolated := func(string) string { return "" }
	taken := snapshot.Take(source.Env{GOOS: runtime.GOOS, Home: home, Getenv: isolated}, snapshot.Adapters())
	out := hubHome{dir: home, linked: linked}
	for _, m := range taken.Page.Manifests {
		out.store, out.manifest = m.Manifest.Store, m.Manifest.ID
	}
	if out.manifest == "" || len(taken.Page.Manifests) != 1 {
		t.Fatalf("the isolated home publishes %d manifests: %+v", len(taken.Page.Manifests), taken.Page.Manifests)
	}
	info, err := os.Stat(linked)
	if err != nil {
		t.Fatal(err)
	}
	out.info = info
	return out
}

// liveLender is a residencyd this test started.
type liveLender struct {
	endpoint string
	client   *lend2.LendingClient
	log      *lockedBuffer
	stop     func()
}

// startLiveResidencyd starts residencyd as installed: its own process, a
// clean environment, this test's program as the one borrower it grants,
// state as its state folder. device holds the weights in card:0 under a
// resource service of this test's own.
func startLiveResidencyd(t *testing.T, residencyd string, home hubHome, sockets string, device bool, state string) liveLender {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	endpoint := fmt.Sprintf(`\\.\pipe\oa-loan-live-%d-%d`, os.Getpid(), pipeNames.Add(1))
	logged := &lockedBuffer{}
	args := []string{"serve", "--endpoint", endpoint, "--state", state, "--borrower-program", self, "--home", home.dir, "--config", ""}
	if device {
		args = append(args, "--hold", "card:0", "--resource-endpoint", serveTestResources(t))
	}
	// residencyd decides through the Rights client of the runtime that
	// started it (providerhost.RuntimeServer): this test starts it as the
	// runtime does, with a runtime leaf and the launcher handle that proves
	// its parent.
	leafDir, err := enginelaunch.NewSocketDir(filepath.Join(filepath.Dir(sockets), fmt.Sprintf("r%d", os.Getpid())))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		//unchecked: the test's own leaf folder
		leafDir.Remove()
	})
	leaf, err := enginelaunch.NewInheritedEndpoint(leafDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { leaf.Close() })
	for _, h := range leaf.Inherit() {
		if err := windows.SetHandleInformation(windows.Handle(h), windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
			t.Fatal(err)
		}
	}
	lender := exec.Command(residencyd, args...)
	lender.Env = append(append([]string{"SystemRoot=" + os.Getenv("SystemRoot"), "USERPROFILE=" + home.dir, "TEMP=" + t.TempDir(),
		identity.RuntimeLeafVariable + "=" + leaf.Argument()}, leaf.Environment()...),
		serveTestBorrowRights(t, self, residencyd, home.manifest)...)
	lender.SysProcAttr = &syscall.SysProcAttr{AdditionalInheritedHandles: syscallHandles(leaf.Inherit())}
	lender.Stdout, lender.Stderr = logged, logged
	err = lender.Start()
	if handed := leaf.Handed(); handed != nil {
		t.Fatal(handed)
	}
	if err != nil {
		t.Fatal(err)
	}
	var once sync.Once
	stop := func() {
		once.Do(func() {
			//unchecked: stopping the test's own lender
			lender.Process.Kill()
			//unchecked: the killed lender's exit status
			lender.Wait()
		})
	}
	t.Cleanup(stop)
	client := lend2.NewLendingClient(listen.FrameClient{Endpoint: endpoint}.WithDefaults(time.Minute, residency.MaxFrameBytes))
	poll := time.NewTicker(50 * time.Millisecond)
	defer poll.Stop()
	for deadline := testWaitEnd(t); ; <-poll.C {
		if _, err := client.Loans("", 1); err == nil {
			break
		} else if time.Now().After(deadline) {
			t.Fatalf("residencyd did not answer: %v\n%s", err, logged.String())
		}
	}
	return liveLender{endpoint: endpoint, client: client, log: logged, stop: stop}
}

// stampedLines writes each complete line it receives to out, prefixed with
// the milliseconds since start.
type stampedLines struct {
	mu      sync.Mutex
	start   time.Time
	out     *lockedBuffer
	partial []byte
}

func (s *stampedLines) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.partial = append(s.partial, p...)
	for {
		i := bytes.IndexByte(s.partial, '\n')
		if i < 0 {
			return len(p), nil
		}
		fmt.Fprintf(s.out, "%8d ms  %s\n", time.Since(s.start).Milliseconds(), bytes.TrimRight(s.partial[:i], "\r"))
		s.partial = s.partial[i+1:]
	}
}

// TestLiveLoadTiming measures one load of a real model from the request to
// its first streamed token, on the production path: residencyd (built from
// this source) lends the model from an isolated home, held in card:0's
// device memory, and this provider launches OA's llama-server build with
// oa-loan:<N>. It logs every provider record and engine line with its time
// since the request, then the times to ready and to the first token, and
// unloads the model.
//
// OA_LIVE_LOAD_TIMING=1 runs it with OA_LIVE_LLAMA_SERVER, OA_LIVE_RESIDENCYD,
// MODELHOST_LIVE_MODEL and MODELHOST_LIVE_SOCKETS as TestLiveLoanChat takes
// them. MODELHOST_LIVE_MODEL_DIGEST spares hashing the file for its digest.
// MODELHOST_LIVE_RESIDENCY_STATE names residencyd's state folder: a folder
// kept from an earlier run holds the model's span record, a new one none.
// MODELHOST_LIVE_ARGS adds engine arguments (space separated),
// MODELHOST_LIVE_CTX sets the context (4096) and MODELHOST_LIVE_FAMILY the
// catalogue family, whose defaults the launch adds.
func TestLiveLoadTiming(t *testing.T) {
	if os.Getenv("OA_LIVE_LOAD_TIMING") != "1" {
		t.Skip("set OA_LIVE_LOAD_TIMING=1 with OA_LIVE_LLAMA_SERVER, OA_LIVE_RESIDENCYD, MODELHOST_LIVE_MODEL and MODELHOST_LIVE_SOCKETS")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	program, residencyd, modelFile, sockets := need("OA_LIVE_LLAMA_SERVER"), need("OA_LIVE_RESIDENCYD"), need("MODELHOST_LIVE_MODEL"), need("MODELHOST_LIVE_SOCKETS")
	sockets = filepath.Join(sockets, fmt.Sprintf("l%d", os.Getpid()))
	t.Cleanup(func() {
		//unchecked: the test's own socket root
		os.RemoveAll(sockets)
	})
	home := liveHubHome(t, modelFile, os.Getenv("MODELHOST_LIVE_MODEL_DIGEST"))
	state := os.Getenv("MODELHOST_LIVE_RESIDENCY_STATE")
	if state == "" {
		state = t.TempDir()
	}
	recorded := false
	if entries, err := os.ReadDir(filepath.Join(state, "spans")); err == nil && len(entries) > 0 {
		recorded = true
	}
	lender := startLiveResidencyd(t, residencyd, home, sockets, true, state)
	defer lender.stop()
	lent, err := ResidencyBorrowing(lender.endpoint, residencyd, 2*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	// MODELHOST_LIVE_ENGINE_STATE keeps the engine in one folder across runs,
	// as a person's install does; empty installs it in a new folder each run.
	pinState := os.Getenv("MODELHOST_LIVE_ENGINE_STATE")
	if pinState == "" {
		pinState = t.TempDir()
	}
	pin, installed := installOABuild(t, program, pinState)
	window, family := os.Getenv("MODELHOST_LIVE_CTX"), os.Getenv("MODELHOST_LIVE_FAMILY")
	if window == "" {
		window = "4096"
	}
	if family == "" {
		family = "qwen"
	}
	extra := []string{"--ctx-size", window, "--parallel", "1", "--log-verbosity", "4"}
	if more := os.Getenv("MODELHOST_LIVE_ARGS"); more != "" {
		extra = append(extra, strings.Fields(more)...)
	}
	var timeline lockedBuffer
	stamps := &stampedLines{out: &timeline}
	const name = "live:timing"
	h, err := newTestHost(Options{
		Models: []Model{{Name: name, Store: home.store, Object: home.manifest}},
		Engine: Engine{Program: installed, Pin: pin, Record: EngineRecord(pinState, pin), Arguments: extra,
			Sockets: sockets, MemoryLimit: 96 << 30, Ready: 20 * time.Minute, tap: stamps, Borrowing: lent},
		Source: fakeSource{objects: map[string]Object{home.store + "/" + home.manifest: {Store: home.store, ID: home.manifest,
			Path: home.linked, File: filepath.Base(home.linked), Family: family, Size: home.info.Size()}}},
		Leases: newFakeLeases(), Idle: time.Hour,
		OnError: func(err error) { t.Logf("provider: %v", err) },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	// The provider's own records join the engine's lines on one timeline.
	h.loadLogger = slog.New(slog.NewTextHandler(stamps, &slog.HandlerOptions{Level: slog.LevelDebug}))
	h.options.Engine.logger = h.loadLogger
	ctx, cancel := context.WithDeadline(context.Background(), testWaitEnd(t))
	defer cancel()

	stamps.start = time.Now()
	if _, err := h.Ensure(ctx, name); err != nil {
		t.Fatalf("load: %v\n%s\n%s", err, timeline.String(), lender.log.String())
	}
	ready := time.Since(stamps.start)
	first, firstSeen := firstToken(ctx, t, h, name)
	firstAt := firstSeen.Sub(stamps.start)
	t.Logf("timeline (record %v):\n%s", recorded, timeline.String())
	t.Logf("residencyd:\n%s", lender.log.String())
	t.Logf("request to ready %.2f s; first token %.2f s after the request (%.2f s after ready): %q",
		ready.Seconds(), firstAt.Seconds(), (firstAt - ready).Seconds(), first)
	// A run of the promise path that was lent once its fill ended measured
	// the other path: it fails with residencyd's cause, so no table mixes them.
	if os.Getenv("MODELHOST_LIVE_PROMISE") == "1" && !strings.Contains(lender.log.String(), "lent while filling") {
		cause := "residencyd logged no cause"
		for _, line := range strings.Split(lender.log.String(), "\n") {
			if i := strings.Index(line, "is lent once its fill ends: "); i >= 0 {
				cause = line[i:]
			}
		}
		t.Fatalf("MODELHOST_LIVE_PROMISE=1, but the weights were not lent while filling: %s", cause)
	}

	// MODELHOST_LIVE_PROMPT_WORDS: prompt reading of a long prompt with the
	// model file's bytes as the fill left them (read unbuffered, so none in
	// the file cache), then of another prompt as long after
	// MODELHOST_LIVE_WARM_RANGE ("offset:length" of the file) was read
	// through the file cache.
	words, _ := strconv.Atoi(os.Getenv("MODELHOST_LIVE_PROMPT_WORDS"))
	if words <= 0 {
		return
	}
	n, ms := promptReading(ctx, t, h, name, longPrompt(1, words))
	t.Logf("prompt reading, file bytes as the fill left them: %d tokens in %.2f s, %.0f tokens/s", n, ms/1000, float64(n)/ms*1000)
	if r := os.Getenv("MODELHOST_LIVE_WARM_RANGE"); r != "" {
		var off, length int64
		if _, err := fmt.Sscanf(r, "%d:%d", &off, &length); err != nil {
			t.Fatal(err)
		}
		started := time.Now()
		warmRange(t, modelFile, off, length)
		t.Logf("read %d bytes at %d through the file cache in %.2f s", length, off, time.Since(started).Seconds())
	}
	n, ms = promptReading(ctx, t, h, name, longPrompt(2, words))
	t.Logf("prompt reading, second prompt after the warm read: %d tokens in %.2f s, %.0f tokens/s", n, ms/1000, float64(n)/ms*1000)
}

// longPrompt is words pseudo-random made-up words, different for each seed.
func longPrompt(seed uint64, words int) string {
	syllables := []string{"ka", "lo", "mi", "ra", "tu", "ven", "sor", "pel", "dra", "qui", "ne", "bo", "zan", "fi", "gor", "hu"}
	x := seed*0x9E3779B97F4A7C15 + 1
	var b strings.Builder
	b.WriteString("Summarise this list in one word.\n")
	for i := range words {
		for range 2 + int(x%3) {
			x ^= x << 13
			x ^= x >> 7
			x ^= x << 17
			b.WriteString(syllables[x%uint64(len(syllables))])
		}
		if i%16 == 15 {
			b.WriteString(".\n")
		} else {
			b.WriteByte(' ')
		}
	}
	return b.String()
}

// promptReading asks prompt of name for one token and answers the prompt
// tokens the engine read and the milliseconds it took, from its timings.
func promptReading(ctx context.Context, t *testing.T, h *Host, name, prompt string) (int, float64) {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"model": name, "max_tokens": 1, "temperature": 0, "cache_prompt": false,
		"messages": []map[string]string{{"role": "user", "content": prompt}}})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.Base(name)+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	response, err := EngineClient(h, nil).Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	data, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil || response.StatusCode != http.StatusOK {
		t.Fatalf("prompt: status %d, %v: %.2000s", response.StatusCode, err, data)
	}
	var reply struct {
		Timings struct {
			PromptN  int     `json:"prompt_n"`
			PromptMS float64 `json:"prompt_ms"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(data, &reply); err != nil || reply.Timings.PromptN == 0 {
		t.Fatalf("the reply carries no prompt timings: %.2000s", data)
	}
	return reply.Timings.PromptN, reply.Timings.PromptMS
}

// warmRange reads length bytes of path at off through the file cache.
func warmRange(t *testing.T, path string, off, length int64) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	const piece = 8 << 20
	var wg sync.WaitGroup
	errs := make([]error, 8)
	for w := range 8 {
		wg.Go(func() {
			buf := make([]byte, piece)
			for at := off + int64(w)*piece; at < off+length; at += 8 * piece {
				if _, err := f.ReadAt(buf[:min(piece, off+length-at)], at); err != nil {
					errs[w] = err
					return
				}
			}
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
}

// firstToken asks one short streamed chat turn of name and answers the
// first content it streams and when. It reads the turn to its end and logs how long
// Done came after the last token: the wait for a pending proof.
func firstToken(ctx context.Context, t *testing.T, h *Host, name string) (string, time.Time) {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"model": name, "max_tokens": 8, "temperature": 0, "stream": true,
		"messages": []map[string]string{{"role": "user", "content": "Say hello."}}})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.Base(name)+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	response, err := EngineClient(h, nil).Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(response.Body, 4<<10))
		t.Fatalf("chat: status %d: %s", response.StatusCode, data)
	}
	lines := bufio.NewScanner(response.Body)
	first := ""
	var firstAt, lastAt time.Time
	for lines.Scan() {
		data, ok := strings.CutPrefix(lines.Text(), "data: ")
		if ok && data == "[DONE]" && first != "" {
			t.Logf("Done came %d ms after the last token (%d ms after the first)",
				time.Since(lastAt).Milliseconds(), time.Since(firstAt).Milliseconds())
			return first, firstAt
		}
		if !ok || data == "[DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &chunk) == nil && len(chunk.Choices) > 0 {
			if c := chunk.Choices[0].Delta.Content + chunk.Choices[0].Delta.ReasoningContent; c != "" {
				lastAt = time.Now()
				if first == "" {
					first, firstAt = c, lastAt
				}
			}
		}
	}
	if first != "" {
		return first, firstAt
	}
	t.Fatalf("the stream ended with no token: %v", lines.Err())
	return "", time.Time{}
}

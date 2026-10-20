//go:build windows

package host

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	account "os/user"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/residency"
	"github.com/openabstractions/abstraction-resource/go/instrument"
	resourceservice "github.com/openabstractions/abstraction-resource/go/service"
	rights "github.com/openabstractions/abstraction-rights/go"
	rwire "github.com/openabstractions/abstraction-rights/go/abstraction/rights/api"
	"github.com/openabstractions/abstraction-rights/go/authorization"
	rightsclient "github.com/openabstractions/abstraction-rights/go/client"
	"github.com/openabstractions/abstraction-rights/go/service/enforce"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/snapshot"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/source"
	storage "github.com/openabstractions/abstraction-storage/go"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// pipeNames numbers this process's pipe names. A wall-clock reading repeats
// within one Windows timer tick, and Listen then answers that the name is taken.
var pipeNames atomic.Uint64

// TestLiveLoanChat is the model-loan acceptance of architect rulings
// 2026-11-23, A, 0.9.0 row, on the production path: residencyd serves
// lend@2 from an isolated home's Hugging Face cache; this provider borrows
// the model by its storage manifest id and launches OA's llama-server build
// (adopters/llamacpp) with oa-loan:<N> through supervision's handle list.
// The build's pin is read from its engine package's oa-engine.json.
// The engine answers a chat; its command line, environment, handle table
// and mapped views name no model file. A second engine borrows the same
// holding, which residencyd filled once.
//
// OA_LIVE_LOAN=1 runs it with OA_LIVE_LLAMA_SERVER (llama-server.exe of an
// OA build, alone in its folder with its libraries), OA_LIVE_RESIDENCYD (a
// built residencyd.exe), MODELHOST_LIVE_MODEL (a small GGUF, hard-linked
// into the isolated home) and MODELHOST_LIVE_SOCKETS (a short folder the
// private socket root is made in). The test serves the Rights decision
// residencyd asks before it lends.
// MODELHOST_LIVE_OUT, when set, receives the evidence.
func TestLiveLoanChat(t *testing.T) {
	if os.Getenv("OA_LIVE_LOAN") != "1" {
		t.Skip("set OA_LIVE_LOAN=1 with OA_LIVE_LLAMA_SERVER, OA_LIVE_RESIDENCYD, MODELHOST_LIVE_MODEL and MODELHOST_LIVE_SOCKETS")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	program, residencyd, modelFile, sockets := need("OA_LIVE_LLAMA_SERVER"), need("OA_LIVE_RESIDENCYD"), need("MODELHOST_LIVE_MODEL"), need("MODELHOST_LIVE_SOCKETS")
	out := os.Getenv("MODELHOST_LIVE_OUT")
	// The engine socket root is private to this account (INF-EL2): a fresh
	// folder under the short root the run names, which a folder made by hand
	// is not, since it inherits its parent's permissions.
	sockets = filepath.Join(sockets, fmt.Sprintf("l%d", os.Getpid()))
	t.Cleanup(func() {
		//unchecked: the test's own socket root; a leftover is swept by the next launch
		os.RemoveAll(sockets)
	})

	// An isolated home holding only the model, in the Hugging Face cache's
	// own layout.
	home := t.TempDir()
	const revision = "0000000000000000000000000000000000000000"
	snapshotDir := filepath.Join(home, ".cache", "huggingface", "hub", "models--oa-test--loan-GGUF", "snapshots", revision)
	if err := os.MkdirAll(snapshotDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// The hub's blob layout: the blob is named by its SHA-256 and the
	// snapshot file holds the same bytes (a copy on a Windows without
	// symbolic links), so the store publishes the weights' digest.
	weights, err := os.ReadFile(modelFile)
	if err != nil {
		t.Fatal(err)
	}
	weightsSum := sha256.Sum256(weights)
	weights = nil
	blobs := filepath.Join(home, ".cache", "huggingface", "hub", "models--oa-test--loan-GGUF", "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(modelFile, filepath.Join(blobs, hex.EncodeToString(weightsSum[:]))); err != nil {
		t.Fatalf("hard-link the model into the isolated home: %v", err)
	}
	linked := filepath.Join(snapshotDir, filepath.Base(modelFile))
	if err := os.Link(modelFile, linked); err != nil {
		t.Fatalf("hard-link the model into the isolated home: %v", err)
	}
	refs := filepath.Join(home, ".cache", "huggingface", "hub", "models--oa-test--loan-GGUF", "refs")
	if err := os.MkdirAll(refs, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(refs, "main"), []byte(revision), 0o644); err != nil {
		t.Fatal(err)
	}
	isolated := func(string) string { return "" }
	taken := snapshot.Take(source.Env{GOOS: runtime.GOOS, Home: home, Getenv: isolated}, snapshot.Adapters())
	var store, manifest string
	for _, m := range taken.Page.Manifests {
		store, manifest = m.Manifest.Store, m.Manifest.ID
	}
	if manifest == "" || len(taken.Page.Manifests) != 1 {
		t.Fatalf("the isolated home publishes %d manifests: %+v", len(taken.Page.Manifests), taken.Page.Manifests)
	}
	info, err := os.Stat(linked)
	if err != nil {
		t.Fatal(err)
	}

	// residencyd, as installed: its own process, a clean environment, this
	// test's program as the one borrower it grants.
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	endpoint := fmt.Sprintf(`\\.\pipe\oa-loan-live-%d-%d`, os.Getpid(), pipeNames.Add(1))
	var lenderLog lockedBuffer
	args := []string{"serve", "--endpoint", endpoint, "--state", t.TempDir(), "--borrower-program", self, "--home", home, "--config", ""}
	// OA_LIVE_LOAN_DEVICE=1: residencyd holds the weights in card:0's device
	// memory (KIT-MR9) under a resource service of this test's own, and the
	// engines import them (KIT-MB8).
	device := os.Getenv("OA_LIVE_LOAN_DEVICE") == "1"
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
	defer leafDir.Remove()
	leaf, err := enginelaunch.NewInheritedEndpoint(leafDir)
	if err != nil {
		t.Fatal(err)
	}
	defer leaf.Close()
	for _, h := range leaf.Inherit() {
		if err := windows.SetHandleInformation(windows.Handle(h), windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
			t.Fatal(err)
		}
	}
	lender := exec.Command(residencyd, args...)
	lender.Env = append(append([]string{"SystemRoot=" + os.Getenv("SystemRoot"), "USERPROFILE=" + home, "TEMP=" + t.TempDir(),
		identity.RuntimeLeafVariable + "=" + leaf.Argument()}, leaf.Environment()...),
		serveTestBorrowRights(t, self, residencyd, manifest)...)
	lender.SysProcAttr = &syscall.SysProcAttr{AdditionalInheritedHandles: syscallHandles(leaf.Inherit())}
	lender.Stdout, lender.Stderr = &lenderLog, &lenderLog
	err = lender.Start()
	if handed := leaf.Handed(); handed != nil {
		t.Fatal(handed)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		//unchecked: stopping the test's own lender; its log is checked above
		lender.Process.Kill()
		//unchecked: the killed lender's exit status
		lender.Wait()
		if out != "" {
			//unchecked: evidence copy
			os.WriteFile(filepath.Join(out, "residencyd.log"), lenderLog.Bytes(), 0o644)
		}
	}()
	client := lend2.NewLendingClient(listen.FrameClient{Endpoint: endpoint}.WithDefaults(time.Minute, residency.MaxFrameBytes))
	for deadline := time.Now().Add(20 * time.Second); ; time.Sleep(100 * time.Millisecond) {
		if _, err := client.Loans("", 1); err == nil {
			break
		} else if time.Now().After(deadline) {
			t.Fatalf("residencyd did not answer: %v\n%s", err, lenderLog.String())
		}
	}
	lent, err := ResidencyBorrowing(endpoint, residencyd, 2*time.Minute)
	if err != nil {
		t.Fatal(err)
	}

	state := t.TempDir()
	pin, program := installOABuild(t, program, state)
	// In device mode libllama's own lines (the placement record) are shown.
	var verbosity []string
	if device {
		verbosity = []string{"--log-verbosity", "4"}
	}
	const name = "live:loan"
	open := func(log io.Writer) *Host {
		h, err := newTestHost(Options{
			Models: []Model{{Name: name, Store: store, Object: manifest}},
			Engine: Engine{Program: program, Pin: pin, Record: EngineRecord(state, pin),
				Arguments: append([]string{"--ctx-size", "4096", "--parallel", "1", "--load-mode", "none"}, verbosity...),
				Sockets:   sockets, MemoryLimit: 8 << 30, Ready: 3 * time.Minute, tap: log, Borrowing: lent},
			Source: fakeSource{objects: map[string]Object{store + "/" + manifest: {Store: store, ID: manifest, Path: linked,
				File: filepath.Base(linked), Family: "qwen2", Size: info.Size()}}},
			Leases: newFakeLeases(), Idle: time.Hour,
			OnError: func(err error) { t.Logf("provider: %v", err) },
		})
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Minute)
	defer cancel()

	var first, second lockedBuffer
	committed0 := adapterCommitted(t)
	h1 := open(&first)
	defer h1.Close()
	answer := liveChat(ctx, t, h1, name, &first)
	pid := h1.engines[h1.hosts[name]].PID()
	seen, err := inspectProcess(pid)
	if err != nil {
		t.Fatalf("inspect the engine process %d: %v", pid, err)
	}
	evidence := checkNoModelFileViews(t, seen, device, modelFile, linked, home)
	committed1 := adapterCommitted(t)

	h2 := open(&second)
	defer h2.Close()
	answer2 := liveChat(ctx, t, h2, name, &second)
	pid2 := h2.engines[h2.hosts[name]].PID()
	if pid2 == pid {
		t.Fatalf("the second host reused engine %d", pid)
	}
	seen2, err := inspectProcess(pid2)
	if err != nil {
		t.Fatalf("inspect the second engine process %d: %v", pid2, err)
	}
	checkNoModelFileViews(t, seen2, device, modelFile, linked, home)
	committed2 := adapterCommitted(t)

	page, err := client.Loans("", 64)
	if err != nil || page.Outcome != lend2.LoansOutcomePage || len(page.Loans) != 2 {
		t.Fatalf("Loans = %+v, %v; want the two engines' loans", page, err)
	}
	residence, deviceParts := lend2.ResidenceMemory, 0
	if device {
		residence = lend2.ResidenceDevice
	}
	for _, l := range page.Loans {
		if l.Object != manifest || l.Residence != residence {
			t.Fatalf("a loan in force names %s in %s, want %s", l.Object, l.Residence, residence)
		}
		for _, p := range l.Parts {
			if p.Delivery == lend2.DeliveryDevice {
				deviceParts++
				if p.Writable || p.Device == nil || *p.Device != lend2.DeviceHandleVkNt {
					t.Fatalf("a device part %+v is writable or no vk_nt handle", p)
				}
			}
		}
	}
	// Each engine's growth of the adapter's committed GPU memory: with the
	// weights lent in device memory the second engine adds no second copy.
	firstMiB, secondMiB, weightsMiB := (committed1-committed0)>>20, (committed2-committed1)>>20, info.Size()>>20
	t.Logf("adapter committed GPU memory: +%d MiB with the first engine (and the holding), +%d MiB with the second; weights %d MiB; %d device parts in force",
		firstMiB, secondMiB, weightsMiB, deviceParts)
	if device {
		for i, log := range []string{first.String(), second.String()} {
			for _, line := range strings.Split(log, "\n") {
				if strings.Contains(line, "lent device memory") || strings.Contains(line, "did not import") || strings.Contains(line, "model buffer size") {
					t.Logf("engine %d: %s", i+1, strings.TrimSpace(line))
				}
			}
		}
		t.Logf("engine processes' committed GPU memory: %d MiB and %d MiB", processCommitted(t, pid)>>20, processCommitted(t, pid2)>>20)
		placed := "tensors in lent device memory"
		if deviceParts == 0 || !strings.Contains(first.String(), placed) || !strings.Contains(second.String(), placed) {
			t.Fatalf("the engines placed no tensor in lent device memory (%d device parts):\n%.6000s", deviceParts, first.String())
		}
		// The machine-wide adapter counter moves with every other program on
		// the desktop, so it is reported above and not asserted. Each engine's
		// own accounting is: its Vulkan weights buffers total exactly the lent
		// device parts, so it allocated no device copy of the weights.
		var lentBytes int64
		for _, p := range page.Loans[0].Parts {
			if p.Delivery == lend2.DeliveryDevice {
				lentBytes += p.Length
			}
		}
		for i, log := range []string{first.String(), second.String()} {
			if mib, ok := vulkanWeightsMiB(log); !ok || mib != fmt.Sprintf("%.2f", float64(lentBytes)/(1<<20)) {
				t.Fatalf("engine %d's Vulkan weights buffers are %s MiB; the lent device parts are %d bytes", i+1, mib, lentBytes)
			}
		}
	}
	logged := lenderLog.String()
	if fills := strings.Count(logged, "is resident in"); fills != 1 {
		t.Fatalf("residencyd filled the model %d times; want one holding for both engines:\n%s", fills, logged)
	}
	if !strings.Contains(first.String(), "loading model 'oa-loan:") || !strings.Contains(second.String(), "loading model 'oa-loan:") {
		t.Fatalf("an engine did not report receiving its loan:\n%.4000s", first.String())
	}
	t.Logf("first engine (pid %d) answered %q; second (pid %d) answered %q", pid, answer, pid2, answer2)
	t.Logf("first engine's command line: %s", seen.CommandLine)
	t.Logf("first engine's handles:\n%s", evidence)
	if out != "" {
		if err := os.MkdirAll(out, 0o700); err != nil {
			t.Fatal(err)
		}
		report := map[string]any{"manifest": manifest, "model_file": modelFile,
			"engines":        []map[string]any{inspectionReport(pid, answer, seen), inspectionReport(pid2, answer2, seen2)},
			"loans_in_force": len(page.Loans), "residency_fills": 1, "device_parts": deviceParts,
			"adapter_committed_mib": map[string]int64{"first_engine_and_holding": firstMiB, "second_engine": secondMiB, "weights": weightsMiB}}
		data, _ := json.MarshalIndent(report, "", "  ")
		if err := os.WriteFile(filepath.Join(out, "loan-acceptance.json"), data, 0o644); err != nil {
			t.Fatal(err)
		}
		//unchecked: evidence copies
		os.WriteFile(filepath.Join(out, "engine-1.log"), first.Bytes(), 0o644)
		//unchecked: evidence copies
		os.WriteFile(filepath.Join(out, "engine-2.log"), second.Bytes(), 0o644)
	}
}

// liveChat loads name on h and asks one short chat turn.
func liveChat(ctx context.Context, t *testing.T, h *Host, name string, log *lockedBuffer) string {
	t.Helper()
	if _, err := h.Ensure(ctx, name); err != nil {
		t.Fatalf("load %s: %v\n%s", name, err, log.String())
	}
	body, _ := json.Marshal(map[string]any{"model": name, "max_tokens": 24, "temperature": 0,
		"messages": []map[string]string{{"role": "user", "content": "Reply with one short sentence about the sea."}}})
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
		t.Fatalf("chat: status %d, %v: %s", response.StatusCode, err, data)
	}
	var reply struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(data, &reply); err != nil || len(reply.Choices) == 0 || strings.TrimSpace(reply.Choices[0].Message.Content) == "" {
		t.Fatalf("chat answered no text: %s", data)
	}
	return reply.Choices[0].Message.Content
}

// checkNoModelFileViews is checkNoModelFile; with fileViews a mapped view of
// the model file is allowed: a device-resident loan lends its weights mapping
// as a read-only section backed by the model file (KIT-MR9), which the engine
// maps through a section handle and never through a file handle or path.
func checkNoModelFileViews(t *testing.T, seen processInspection, fileViews bool, names ...string) string {
	t.Helper()
	names = append(names, ".gguf")
	named := func(s string) bool {
		lower := strings.ToLower(s)
		for _, n := range names {
			if strings.Contains(lower, strings.ToLower(n)) || strings.Contains(lower, strings.ToLower(filepath.Base(n))) {
				return true
			}
		}
		return false
	}
	if named(seen.CommandLine) || !strings.Contains(seen.CommandLine, "oa-loan:") {
		t.Errorf("the engine's command line names the model file or no loan: %s", seen.CommandLine)
	}
	for _, v := range seen.Environment {
		if named(v) {
			t.Errorf("the engine's environment names the model file: %s", v)
		}
	}
	var lines []string
	sections := 0
	for _, h := range seen.Handles {
		lines = append(lines, h.String())
		if h.Type == "Section" {
			sections++
		}
		if h.Type == "File" && named(h.Path) {
			t.Errorf("the engine holds a model file handle: %s", h)
		}
		if strings.HasPrefix(h.Type, "File ") {
			t.Errorf("the engine holds a file handle this test cannot read: %s", h)
		}
	}
	for _, f := range seen.Mapped {
		if named(f) && !fileViews {
			t.Errorf("the engine maps the model file: %s", f)
		}
	}
	if sections == 0 {
		t.Errorf("the engine holds no lent section")
	}
	sort.Strings(lines)
	return strings.Join(lines, "\n")
}

func inspectionReport(pid int, answer string, seen processInspection) map[string]any {
	handles := make([]string, 0, len(seen.Handles))
	for _, h := range seen.Handles {
		handles = append(handles, h.String())
	}
	sort.Strings(handles)
	return map[string]any{"pid": pid, "answer": answer, "command_line": seen.CommandLine,
		"environment_names": envNames(seen.Environment), "handles": handles, "mapped_files": seen.Mapped}
}

func envNames(vars []string) []string {
	names := make([]string, 0, len(vars))
	for _, v := range vars {
		if i := strings.IndexByte(v[1:], '='); i >= 0 {
			names = append(names, v[:i+1])
		}
	}
	sort.Strings(names)
	return names
}

// installOABuild pins every file in build's folder, as the release pins
// OA's llama-server build with loans on, packs them in a flat bundle ZIP and
// installs it the way Setup does (InstallBundledEngine: staging, the
// read-only engine ACL, the record). It answers the pin and the installed
// program.
func installOABuild(t *testing.T, build, state string) (EnginePin, string) {
	t.Helper()
	folder := filepath.Dir(build)
	entries, err := os.ReadDir(folder)
	if err != nil {
		t.Fatal(err)
	}
	var kept []programfiles.File
	bundle := filepath.Join(t.TempDir(), "llama-b10825-oa-loans-win-vulkan-x64.zip")
	file, err := os.Create(bundle)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(file)
	for _, e := range entries {
		if !e.Type().IsRegular() {
			t.Fatalf("the engine folder holds %s, which is no file", e.Name())
		}
		data, err := os.ReadFile(filepath.Join(folder, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		kept = append(kept, programfiles.File{Path: e.Name(), Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])})
		w, err := zw.CreateHeader(&zip.FileHeader{Name: e.Name(), Method: zip.Store})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(bundle)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	// The build's package: the bundled llama.cpp package's manifest with this
	// build's files and reduced bundle, whose weights part takes a device or
	// mapping loan. Modelhost reads the pin from the package's folder
	// (KIT-PK1..PK3).
	m, err := engine.Decode(engine.Encode(bundledPackage()[chatPackage]))
	if err != nil {
		t.Fatal(err)
	}
	m.Builds = []engine.EngineBuild{{OS: "windows", Arch: "x64", Backend: engine.EngineBackendVulkan, Program: filepath.Base(build),
		Files: packageFiles(kept), Bundle: &engine.PackageArchive{Name: filepath.Base(bundle), Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])},
		Review: m.Builds[0].Review}}
	m.Parts[0].Loans = []engine.LoanKind{engine.LoanKindDeviceVkNt, engine.LoanKindMapping}
	read, err := ReadEnginePackage(writeEnginePackage(t, m))
	if err != nil {
		t.Fatal(err)
	}
	pin, ok, err := KitPin(read, engine.KitLlamacpp, chatContract, "windows", "amd64")
	if err != nil || !ok || !pin.Loans {
		t.Fatalf("the OA build's package: %+v, %v, %v", pin, ok, err)
	}
	files := programfiles.NewVerifier(programfiles.Options{StateRoot: state})
	dir := filepath.Join(state, "engine")
	program, err := InstallBundledEngine(context.Background(), files, pin, bundle, dir, EngineRecord(state, pin))
	if err != nil {
		t.Fatalf("install the OA build: %v", err)
	}
	// The read-only engine ACL keeps the folder; the test's cleanup removes it.
	t.Cleanup(func() {
		if err := programfiles.Unlock(dir); err != nil {
			t.Errorf("unlock the installed engine: %v", err)
		}
	})
	return pin, program
}

// Bytes is the buffer's content so far.
func (l *lockedBuffer) Bytes() []byte {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]byte(nil), l.b.Bytes()...)
}

// serveTestResources serves abstraction.resource on a private endpoint of
// this test with the machine's own instrument and every hold permitted, as
// the runtime serves it, and answers the endpoint.
func serveTestResources(t *testing.T) string {
	t.Helper()
	endpoint := fmt.Sprintf(`\\.\pipe\oa-loan-live-resources-%d-%d`, os.Getpid(), pipeNames.Add(1))
	table := resourceservice.NewTable(instrument.Detect(), nil, 0)
	permit := func(context.Context, *identity.Peer, string, string) error { return nil }
	// Standing renews every holder's lease, as the runtime's rights do for a
	// program they permit (RES-L7); without it a lease ends in one lifetime.
	standing := func(context.Context, resourceservice.Subject, string, string) error { return nil }
	book, err := resourceservice.OpenBook(resourceservice.BookOptions{Table: table, Path: filepath.Join(t.TempDir(), "leases.json"), Hold: permit, Standing: standing})
	if err != nil {
		t.Fatalf("open the lease book: %v", err)
	}
	host, err := resourceservice.Listen(endpoint, table)
	if err != nil {
		t.Fatalf("listen on %s: %v", endpoint, err)
	}
	if err := host.EnableLeases(book); err != nil {
		t.Fatalf("enable leases: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		//unchecked: the test's own resource service; its callers report failures
		host.Serve(ctx)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return endpoint
}

// serveTestBorrowRights serves Rights authorization on a private endpoint of
// this test, permitting this test's program to borrow model:<manifest>
// alone, as the runtime's exact local model rule does for OA's shipped
// engines. It answers residencyd, the designated enforcer, alone, and
// answers the environment residencyd reads it from: this test stands as the
// runtime that started residencyd.
func serveTestBorrowRights(t *testing.T, self, residencyd, manifest string) []string {
	t.Helper()
	owner, err := account.Current()
	if err != nil {
		t.Fatal(err)
	}
	subject := rwire.Subject{Account: owner.Uid, Program: identity.CanonicalProgramPath(self)}
	policy, err := rights.LoadDecisionPolicy(filepath.Join(t.TempDir(), "policy.json"), []string{storage.BorrowAction})
	if err != nil {
		t.Fatal(err)
	}
	if err := policy.Set(subject, storage.BorrowAction, residency.ResourceModel(manifest), true); err != nil {
		t.Fatal(err)
	}
	endpoint := fmt.Sprintf(`\\.\pipe\oa-loan-live-rights-%d-%d`, os.Getpid(), pipeNames.Add(1))
	host, err := authorization.Listen(endpoint, policy, func(_ context.Context, peer *identity.Peer, action, _ string) bool {
		enforcer, err := enforce.SubjectFromPeer(peer)
		return err == nil && identity.SameSubjectProgram(enforcer.Program, residencyd) && action == storage.BorrowAction
	})
	if err != nil {
		t.Fatalf("listen on %s: %v", endpoint, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		//unchecked: the test's own Rights service; residencyd reports a failed decision
		host.Serve(ctx)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return []string{rightsclient.EndpointVariable + "=" + endpoint, rightsclient.ServerProgramVariable + "=" + self}
}

// adapterCommitted is the GPU adapters' committed memory in bytes, as
// Windows' GPU Adapter Memory counters read it.
func adapterCommitted(t *testing.T) int64 {
	t.Helper()
	// The counters trail allocations by up to a second (research/loans-2b).
	time.Sleep(1500 * time.Millisecond)
	out, err := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
		`[int64](((Get-Counter '\GPU Adapter Memory(*)\Total Committed').CounterSamples | Measure-Object CookedValue -Sum).Sum)`).Output()
	if err != nil {
		t.Fatalf("read the GPU adapter counters: %v", err)
	}
	var n int64
	if _, err := fmt.Sscan(strings.TrimSpace(string(out)), &n); err != nil {
		t.Fatalf("read the GPU adapter counters: %q", out)
	}
	return n
}

// processCommitted is one process's committed GPU memory in bytes, as
// Windows' GPU Process Memory counters read it.
func processCommitted(t *testing.T, pid int) int64 {
	t.Helper()
	out, err := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
		fmt.Sprintf(`[int64](((Get-Counter '\GPU Process Memory(pid_%d_*)\Total Committed').CounterSamples | Measure-Object CookedValue -Sum).Sum)`, pid)).Output()
	if err != nil {
		return -1
	}
	var n int64
	if _, err := fmt.Sscan(strings.TrimSpace(string(out)), &n); err != nil {
		return -1
	}
	return n
}

// vulkanWeightsMiB is the size llama.cpp reports for its Vulkan0 model
// buffers, as its load_tensors line prints it, in MiB with two decimals.
func vulkanWeightsMiB(log string) (string, bool) {
	for _, line := range strings.Split(log, "\n") {
		if i := strings.Index(line, "Vulkan0 model buffer size ="); i >= 0 {
			fields := strings.Fields(line[i+len("Vulkan0 model buffer size ="):])
			if len(fields) > 0 {
				return fields[0], true
			}
		}
	}
	return "", false
}

func syscallHandles(handles []uintptr) []syscall.Handle {
	out := make([]syscall.Handle, len(handles))
	for i, h := range handles {
		out[i] = syscall.Handle(h)
	}
	return out
}

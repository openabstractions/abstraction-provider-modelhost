//go:build windows

package host

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-provider-kit/go/modelbytes"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// TestLiveSDEngineTakesItsModelAsALoan: OA's sd-oa-engine build
// (adopters/sdcpp) takes its model parts as oa-loan:<N>. This provider lends
// a GGUF file through the production loan path (prepareLoan: a
// lend@2 Loan document on an inherited pipe, the part an inherited
// read-only file handle) and launches the engine on its inherited endpoint
// with every part argument oa-loan:<N>. The engine receives the loan through
// OA's generated lending code and sd.cpp reads the GGUF from the lent region:
// its log names the loan and loads oa-loan:<N> as GGUF, and no part argument
// names a file. A GGUF that is no image model then fails the model set, which
// this test accepts.
//
// OA_LIVE_SD_ENGINE names sd-oa-engine.exe of an OA build, beside its
// libraries; OA_LIVE_SD_MODEL a GGUF read through the download archive.
func TestLiveSDEngineTakesItsModelAsALoan(t *testing.T) {
	program, model := os.Getenv("OA_LIVE_SD_ENGINE"), os.Getenv("OA_LIVE_SD_MODEL")
	if program == "" || model == "" {
		t.Skip("OA_LIVE_SD_ENGINE and OA_LIVE_SD_MODEL name an OA sd-oa-engine build and a GGUF")
	}
	lent, args, output, exited := startSDOnLoan(t, program, model)
	loaded := regexp.MustCompile(`load ` + regexp.QuoteMeta(lent.argument) + ` using gguf format`)
	// The go test -timeout bounds the wait; the engine's log is read as it grows.
	tick := time.NewTicker(sdLogPoll)
	defer tick.Stop()
	for {
		log := output.String()
		if strings.Contains(log, "sd-oa-engine: received loan "+lent.id+" of "+lent.model) && loaded.MatchString(log) {
			break
		}
		select {
		case <-exited:
			if log = output.String(); strings.Contains(log, "received loan "+lent.id) && loaded.MatchString(log) {
				return
			}
			t.Fatalf("the engine exited without loading its lent part:\n%s", log)
		case <-t.Context().Done():
			t.Fatalf("the engine did not load its lent part:\n%s", log)
		case <-tick.C:
		}
	}
	for _, word := range args {
		if strings.EqualFold(word, model) || strings.Contains(strings.ToLower(word), ".gguf") {
			t.Fatalf("a part argument names the model file: %q", word)
		}
	}
}

// startSDOnLoan lends file through the production loan path and starts the
// engine with every part argument oa-loan:<N>. The test's cleanup stops it.
func startSDOnLoan(t *testing.T, program, model string) (*engineLoan, []string, *syncedBuffer, chan engineproc.Exit) {
	t.Helper()
	lent, err := fileLoan(model)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lent.close() })
	root, err := os.MkdirTemp("", "oa-sd-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(root) })
	dir, err := enginelaunch.NewSocketDir(filepath.Join(root, "s"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dir.Remove() })
	endpoint, err := enginelaunch.NewInheritedEndpoint(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { endpoint.Close() })
	args := []string{"--oa-endpoint", endpoint.Argument(), "--diffusion-model", lent.argument,
		"--text-encoder", lent.argument, "--vae", lent.argument, "-v"}
	env := append([]string{"SystemRoot=" + os.Getenv("SystemRoot"), "TEMP=" + root, "TMP=" + root}, endpoint.Environment()...)
	output := &syncedBuffer{}
	exited := make(chan engineproc.Exit, 1)
	p, err := engineproc.Start(engineproc.Spec{Program: program, Args: args, Env: env,
		Inherit: append(endpoint.Inherit(), lent.inherit...), Output: output,
		Engine: "sd-oa-engine", Model: lent.model, Provider: "modelhost", Exited: func(x engineproc.Exit) { exited <- x }})
	lent.handOver(err == nil)
	if handed := endpoint.Handed(); handed != nil {
		t.Fatal(handed)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Stop(engineproc.StopWithin) })
	return lent, args, output, exited
}

// TestLiveSDEngineRefusesABadLentGGUF: a lent GGUF whose tensor reaches past
// the lent region fails to load with a log line, and the engine never reads
// outside the region: it exits by code or keeps running, never by an access
// violation. The GGUF is written here: a valid header and KV block, then one
// tensor at offset 0 whose bytes the file does not hold. The parser accepts
// it, since it reads no tensor data. This test does not prove sd.cpp's
// in-place mapping bound: sd-oa-engine never enables mmap, so it reads every
// tensor through MmapWrapper::copy_data, which bounded each read by the
// region before this fix as well.
func TestLiveSDEngineRefusesABadLentGGUF(t *testing.T) {
	program := os.Getenv("OA_LIVE_SD_ENGINE")
	if program == "" {
		t.Skip("OA_LIVE_SD_ENGINE names an OA sd-oa-engine build")
	}
	cut := filepath.Join(t.TempDir(), "past-the-region.gguf")
	if err := os.WriteFile(cut, ggufPastItsEnd(sdBadTensor, sdBadShape), 0o600); err != nil {
		t.Fatal(err)
	}
	_, _, output, exited := startSDOnLoan(t, program, cut)
	tick := time.NewTicker(sdLogPoll)
	defer tick.Stop()
	for {
		log := output.String()
		if strings.Contains(log, "sd-oa-engine: the model set did not load") {
			t.Logf("%s", log)
			return
		}
		if strings.Contains(log, "sd-oa-engine: ready for") {
			t.Fatalf("the engine loaded a tensor its file does not hold:\n%s", log)
		}
		select {
		case x := <-exited:
			if x.Code >= 0xC0000000 {
				t.Fatalf("the engine crashed (0x%X) on a bad lent GGUF:\n%s", x.Code, output.String())
			}
			t.Logf("exit %d\n%s", x.Code, output.String())
			return
		case <-t.Context().Done():
			t.Fatalf("the engine did not refuse the bad GGUF:\n%s", log)
		case <-tick.C:
		}
	}
}

// sdBadTensor is the tensor the bad GGUF names, with its shape in GGUF order.
const sdBadTensor = "model.diffusion_model.input_blocks.0.0.weight"

var sdBadShape = []uint64{3, 3, 4, 320}

// ggufPastItsEnd is a GGUF v3 file holding one F32 tensor named name of
// shape ne at data offset 0, and none of its bytes.
func ggufPastItsEnd(name string, ne []uint64) []byte {
	var b bytes.Buffer
	u32 := func(v uint32) { binary.Write(&b, binary.LittleEndian, v) }
	u64 := func(v uint64) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { u64(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	u32(3)
	u64(1) // tensors
	u64(1) // key-value pairs
	str("general.architecture")
	u32(8) // string
	str("oa-test")
	str(name)
	u32(uint32(len(ne)))
	for _, n := range ne {
		u64(n)
	}
	u32(0) // F32
	u64(0)
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, 32))
	return b.Bytes()
}

// syncedBuffer is the engine's output, written by engineproc's pump and read
// by the test.
type syncedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// sdLogPoll is how often the test reads the engine's log; one read costs a
// buffer copy, measured well under a millisecond.
const sdLogPoll = 200 * time.Millisecond

// fileLoan lends the file at path the way residency lends a stored part:
// one read-only handle, its SHA-256 and a lease the engine's exit ends.
func fileLoan(path string) (*engineLoan, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, fmt.Errorf("modelhost: lend %s: %w", path, err)
	}
	file, err := windows.CreateFile(name, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, windows.FILE_FLAG_SEQUENTIAL_SCAN, 0)
	if err != nil {
		return nil, fmt.Errorf("modelhost: lend %s: %w", path, err)
	}
	sum := sha256.New()
	size, err := io.Copy(sum, handleReader(file))
	if err != nil {
		//unchecked: the file handle of a loan never made
		windows.CloseHandle(file)
		return nil, fmt.Errorf("modelhost: lend %s: %w", path, err)
	}
	lease, err := modelbytes.NewLease()
	if err != nil {
		//unchecked: the file handle of a loan never made
		windows.CloseHandle(file)
		return nil, fmt.Errorf("modelhost: lend %s: %w", path, err)
	}
	// The loan owns a copy of the lease's write end; this process's own
	// closes now, so only the loan's copies and then the engine hold it.
	self := windows.CurrentProcess()
	var writer windows.Handle
	err = windows.DuplicateHandle(self, windows.Handle(lease.Writer().Fd()), self, &writer, 0, false, windows.DUPLICATE_SAME_ACCESS)
	lease.Lent()
	if err != nil {
		//unchecked: the file handle of a loan never made
		windows.CloseHandle(file)
		return nil, fmt.Errorf("modelhost: lend %s: %w", path, err)
	}
	digest := "sha256:" + hex.EncodeToString(sum.Sum(nil))
	backing := lend2.BackingFile
	return prepareLoan(&lend2.Loan{ID: "file-" + digest[7:23], Program: "modelhost", Object: digest, Lease: int64(writer), Residence: lend2.ResidenceStored, Proven: true,
		Parts: []lend2.Part{{Role: "weights", Digest: digest, Length: size, Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(file)}}}, "weights")
}

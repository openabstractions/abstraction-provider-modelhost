package host

import (
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine/base"
	"github.com/openabstractions/abstraction-provider-kit/go/enginechannel"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

type refusingResidency struct{ lend2.Lending }

func (refusingResidency) Lend(string, string, string, []lend2.Delivery, []lend2.DeviceHandle, string) (lend2.LendResult, error) {
	return lend2.LendResult{Outcome: lend2.LendOutcomeNotPermitted, Detail: "not this caller's model"}, nil
}

// TestRefusedLoanHasNoFileFallback: residency refusing the model fails the
// launch even with the model's file at hand.
func TestRefusedLoanHasNoFileFallback(t *testing.T) {
	p := &IPCPackage{Manifest: &engine.EngineManifest{Name: "p", Parts: []engine.PartShape{{Role: "weights", Loans: []engine.LoanKind{engine.LoanKindMapping}}}}}
	e := &IPCEngine{opts: IPCEngineOptions{Package: p, Borrowing: refusingResidency{},
		Parts: map[string]PartSource{"weights": {Model: "m", Path: filepath.Join(t.TempDir(), "model.gguf")}}}}
	if _, _, err := e.lend(t.Context(), p); err == nil || WordOf(err) != NoEngine {
		t.Fatalf("a refused loan: %v", err)
	}
}

// setResidency lends a set's manifest as one loan: a part per role, each an
// open handle on its own file, and a lease whose other end the test reads.
type setResidency struct {
	lend2.Lending
	t     *testing.T
	files map[string]string
	lease windows.Handle
}

func (r setResidency) Lend(_ string, model, _ string, _ []lend2.Delivery, _ []lend2.DeviceHandle, _ string) (lend2.LendResult, error) {
	loan := &lend2.Loan{ID: "loan-1", Object: model, Program: "residencyd", Lease: int64(r.lease), Residence: lend2.ResidenceStored, Proven: true}
	backing := lend2.BackingFile
	for role, path := range r.files {
		name, err := windows.UTF16PtrFromString(path)
		if err != nil {
			r.t.Fatal(err)
		}
		h, err := windows.CreateFile(name, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, 0, 0)
		if err != nil {
			r.t.Fatal(err)
		}
		loan.Parts = append(loan.Parts, lend2.Part{Role: role, Digest: "sha256:" + strings.Repeat("ab", 32), Length: int64(len(role)), Delivery: lend2.DeliveryMapping, Backing: &backing, Handle: int64(h)})
	}
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent, Loan: loan}, nil
}

// TestSetLoanEndsAfterItsLastDocument: a set's manifest is lent once, each
// package part gets its own document of that one loan, its role's part
// alone, and the loan ends only when the last document's lease closes.
func TestSetLoanEndsAfterItsLastDocument(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{}
	for _, role := range []string{"weights", "text_encoder", "vae"} {
		files[role] = filepath.Join(dir, role+".safetensors")
		if err := os.WriteFile(files[role], []byte(role), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var reader, writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(reader)
	peek := windows.NewLazySystemDLL("kernel32.dll").NewProc("PeekNamedPipe")
	ended := func() bool {
		// A pipe whose every write handle is closed reports broken on peek.
		ok, _, _ := peek.Call(uintptr(reader), 0, 0, 0, 0, 0)
		return ok == 0
	}
	mapping := []engine.LoanKind{engine.LoanKindMapping, engine.LoanKindPath}
	p := &IPCPackage{Manifest: &engine.EngineManifest{Name: "p",
		Parts: []engine.PartShape{{Role: "diffusion_model", Required: true, Loans: mapping}, {Role: "text_encoder", Loans: mapping}, {Role: "vae", Loans: mapping}}}}
	e := &IPCEngine{opts: IPCEngineOptions{Package: p, Set: "manifest-1",
		Borrowing: setResidency{t: t, files: files, lease: writer},
		Parts:     map[string]PartSource{"diffusion_model": {}, "text_encoder": {}, "vae": {}}}}
	parts, loans, err := e.lend(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if len(loans) != 3 || len(parts) != 3 {
		t.Fatalf("parts %v, %d documents", parts, len(loans))
	}
	seen := map[string]bool{}
	for role, arg := range parts {
		if !strings.HasPrefix(arg, "oa-loan:") || seen[arg] {
			t.Fatalf("%s is %q", role, arg)
		}
		seen[arg] = true
	}
	for i, l := range loans {
		if l.id != "loan-1" {
			t.Fatalf("a document names loan %q", l.id)
		}
		if ended() {
			t.Fatalf("the loan ended with %d of %d documents open", len(loans)-i, len(loans))
		}
		l.close()
	}
	if !ended() {
		t.Fatal("the loan did not end after its last document closed")
	}
}

// wedgeAfterLoad is the probe bound of the wedged engine below; the engine
// never answers, so any bound shows it.
const wedgeAfterLoad = 200 * time.Millisecond

// TestProbeFindsAnEngineWedgedAfterLoad: an engine that is ready and loads
// its model, then answers nothing, reads as not ready.
func TestProbeFindsAnEngineWedgedAfterLoad(t *testing.T) {
	launcher, eng := net.Pipe()
	go func() {
		send := func(f *base.Frame) error { _, err := eng.Write(base.AppendFrame(nil, f)); return err }
		if send(&base.Frame{Kind: base.FrameKindReady, Services: []base.ServiceState{{Contract: "abstraction.provider/engine@1", Readiness: base.ServiceReadinessReady}}}) != nil {
			return
		}
		var buf []byte
		for {
			body, err := base.ReadFrame(eng, buf, 1<<20)
			if err != nil {
				return
			}
			var f base.Frame
			if f.UnmarshalCompact(body) != nil {
				return
			}
			if f.Kind == base.FrameKindCall && f.Method == "load" && send(&base.Frame{Kind: base.FrameKindReply, Request: f.Request, Bytes: (&base.Loaded{}).AppendCompact(nil)}) != nil {
				return
			}
		}
	}()
	ch := enginechannel.New(launcher, enginechannel.Options{})
	t.Cleanup(func() {
		//unchecked: the in-process engine ends with its pipe
		_ = ch.Close()
		_ = eng.Close()
	})
	p := &IPCPackage{Manifest: &engine.EngineManifest{Name: "p", Serves: []string{"abstraction.provider/engine@1"}}}
	e := &IPCEngine{opts: IPCEngineOptions{Package: p, Ready: time.Minute, CallTimeout: wedgeAfterLoad}}
	launch := &ipcLaunch{}
	ready, err := e.loadOnChannel(t.Context(), launch, ch, 4, &ChatService{})
	if ready || err == nil || !launch.loaded || launch.chat != nil {
		t.Fatalf("ready %v, err %v, loaded %v", ready, err, launch.loaded)
	}
}

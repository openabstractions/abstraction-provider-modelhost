package service

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/listen"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-inference/go/mediationcontent"
	job "github.com/openabstractions/abstraction-job/go/abstraction/job/acceptance"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// templatePackage is the engine template built and packed: OA_ENGINE_PACKAGE
// names a packed package folder, or OA_ENDPOINT_VCVARS names vcvars64.bat and
// the test builds adopters/engine-template with build.bat and packs it with
// pack.py. Without either the test skips.
func templatePackage(t *testing.T) string {
	t.Helper()
	if dir := os.Getenv("OA_ENGINE_PACKAGE"); dir != "" {
		return dir
	}
	vcvars := os.Getenv("OA_ENDPOINT_VCVARS")
	if vcvars == "" {
		t.Skip("set OA_ENGINE_PACKAGE to a packed engine-template, or OA_ENDPOINT_VCVARS to vcvars64.bat")
	}
	template, err := filepath.Abs(privateInput(t, "..", "..", "..", "..", "adopters", "engine-template"))
	if err != nil {
		t.Fatal(err)
	}
	work := t.TempDir()
	built := filepath.Join(work, "built")
	bat := filepath.Join(work, "build.bat")
	script := fmt.Sprintf("@echo off\r\ncall \"%s\" \"%s\" \"%s\" || exit /b 1\r\n", filepath.Join(template, "build.bat"), vcvars, built)
	if err := os.WriteFile(bat, []byte(script), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "cmd", "/c", bat).CombinedOutput(); err != nil {
		t.Fatalf("build.bat: %v\n%s", err, out)
	}
	pkg := filepath.Join(work, "package")
	if out, err := exec.CommandContext(ctx, "py", "-3.12", "-I", filepath.Join(template, "pack.py"), built, pkg).CombinedOutput(); err != nil {
		t.Fatalf("pack.py: %v\n%s", err, out)
	}
	return pkg
}

// relayed is one relay serving the packed template for this test binary as
// its designated runtime, with no resource service.
type relayed struct {
	relay    *IPCRelay
	engine   *host.IPCEngine
	endpoint string
	exits    chan engineproc.Exit
}

func serveTemplate(t *testing.T) *relayed {
	t.Helper()
	pkg, err := host.OpenIPCPackage(templatePackage(t), runtime.GOOS, runtime.GOARCH)
	if err != nil {
		t.Fatal(err)
	}
	state := t.TempDir()
	files := programfiles.NewVerifier(programfiles.Options{})
	tree, err := pkg.Install(context.Background(), files, filepath.Join(state, "engine"), filepath.Join(state, "engine.json"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = programfiles.Unlock(tree.Root) })
	sockets, err := os.MkdirTemp("", "oa-mh-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(sockets) })
	exits := make(chan engineproc.Exit, 4)
	var reported sync.Mutex
	var problems []error
	report := func(err error) { reported.Lock(); problems = append(problems, err); reported.Unlock() }
	engine, err := host.NewIPCEngine(host.IPCEngineOptions{Package: pkg, Tree: tree, Files: files, Sockets: filepath.Join(sockets, "s"),
		Temp: filepath.Join(state, "temp"), Exited: func(x engineproc.Exit) { exits <- x }, Report: report})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(state, "temp"), 0o700); err != nil {
		t.Fatal(err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	content, err := providerhost.NewDesignatedContent("relay-test", filepath.Join(state, "content"), filepath.Join(state, "uploads.json"), []string{self}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { content.Component.Close() })
	r := &IPCRelay{Package: pkg, Launcher: engine, Content: content, Runtimes: []string{self}, OnError: report}
	var suffix [6]byte
	_, _ = rand.Read(suffix[:])
	endpoint := listen.Endpoint("mh-pkg-" + hex.EncodeToString(suffix[:]))
	leafDone, err := listen.UseTestRuntimeLeaf(endpoint)
	if err != nil {
		t.Fatal(err)
	}
	defer leafDone()
	if err := ListenIPCRelay(r); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { defer close(done); _ = r.Serve(ctx) }()
	t.Cleanup(func() {
		cancel()
		<-done
		if p := engine.Process(); p != nil {
			p.Stop(10 * time.Second)
		}
		reported.Lock()
		defer reported.Unlock()
		for _, err := range problems {
			t.Logf("relay report: %v", err)
		}
	})
	return &relayed{relay: r, engine: engine, endpoint: endpoint, exits: exits}
}

func (r *relayed) client() listen.FrameClient {
	return listen.FrameClient{Endpoint: r.endpoint, Timeout: 60 * time.Second, Sessions: true}
}

// MODELHOST-P1..P3: modelhost installs an oa-ipc package, starts its engine
// on the first call with the inherited endpoint and relays chat@3 to it; the
// engine's tree holds no TCP or UDP socket; speech@1's audio is relayed and
// its delivery is read back through this provider's content-reader@1; a
// stopped engine leaves its exit record.
func TestModelhostRelaysAnOAIPCEnginePackage(t *testing.T) {
	r := serveTemplate(t)
	chat := wire.NewChatV3Client(r.client())
	admission, err := chat.Start(wire.RequestV3{
		Identity: job.RequestIdentity{Key: "k1", HistoryEpoch: "e1"},
		Target:   wire.ChatTarget{Model: "engine-template"},
		Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser,
			Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "Say hello."}}}}, Guarantees: []wire.ChatGuarantee{}},
	})
	if err != nil || admission.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("chat@3 Start through modelhost: %+v, %v", admission, err)
	}
	var text string
	for cursor, ended := int64(0), false; !ended; {
		page, err := chat.Observe(admission.Request, cursor, 16, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("chat@3 Observe at %d: %+v, %v", cursor, page, err)
		}
		for _, ev := range page.Events {
			if ev.Kind == wire.ChatEventKindPart && ev.Part != nil {
				text += ev.Part.Text
			}
			ended = ended || ev.Kind == wire.ChatEventKindEnd
		}
		cursor = page.Next
	}
	if text != "Hello from the engine template." {
		t.Fatalf("the relayed reply is %q", text)
	}
	process := r.engine.Process()
	if process == nil {
		t.Fatal("no engine runs after a relayed call")
	}
	if err := enginelaunch.CheckSocketOnly(nil, process.Contains()); err != nil {
		t.Fatalf("the engine's tree holds a network socket: %v", err)
	}

	speech := wire.NewSpeechClient(r.client())
	started, err := speech.Start(wire.SpeechRequest{Model: "engine-template", Voice: "af_sky", Text: "Hello from the engine template.", Format: wire.SpeechFormatWav})
	if err != nil || started.Outcome != wire.StartOutcomeAccepted {
		t.Fatalf("speech@1 Start through modelhost: %+v, %v", started, err)
	}
	var end *wire.SpeechReply
	var size int64
	for cursor := int64(0); end == nil; {
		page, err := speech.Observe(started.Operation, cursor, 256, 65536, 1000)
		if err != nil || page.Outcome != wire.PageOutcomePage {
			t.Fatalf("speech@1 Observe at %d: %+v, %v", cursor, page, err)
		}
		for _, d := range page.Deltas {
			if d.Audio != nil {
				size += int64(len(d.Audio.Data))
			}
			if d.SpeechEnd != nil {
				end = d.SpeechEnd
			}
		}
		cursor = page.Next
	}
	if end.Outcome != wire.ReplyOutcomeCompleted || end.Delivery.Size != size {
		t.Fatalf("speech end %+v after %d bytes", end, size)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	audio, err := mediationcontent.Download(ctx, r.client(), end.Delivery.Digest, end.Delivery.MediaType, end.Delivery.Size, 64<<20)
	if err != nil || int64(len(audio)) != size {
		t.Fatalf("the speech delivery through content-reader@1: %d bytes, %v", len(audio), err)
	}

	process.Stop(10 * time.Second)
	select {
	case x := <-r.exits:
		if x.Engine != "engine-template" || x.PID != process.PID() {
			t.Fatalf("exit record %+v", x)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("no exit record after the engine stopped")
	}
	// The next call starts the engine again.
	again, err := chat.Start(wire.RequestV3{Identity: job.RequestIdentity{Key: "k2", HistoryEpoch: "e1"},
		Target: wire.ChatTarget{Model: "engine-template"},
		Content: wire.ChatContent{Messages: []wire.ChatMessage{{Role: wire.RoleUser,
			Parts: []wire.ChatInputPart{{Kind: wire.PartKindText, Text: "Again."}}}}, Guarantees: []wire.ChatGuarantee{}}})
	if err != nil || again.Outcome != wire.ChatStartOutcomeAccepted {
		t.Fatalf("chat@3 Start after a stop: %+v, %v", again, err)
	}
}

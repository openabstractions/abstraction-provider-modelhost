package host

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	logwire "github.com/openabstractions/abstraction-logging/go/abstraction/logging"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
)

// withOABuild stages the stand-in a second time as OA's sd-server build,
// pinned by a stable-diffusion.cpp-oa-vulkan package manifest the provider
// reads as its bundled one (KIT-PK1, KIT-PK2), and names it the engine's OA
// build. The publisher's build stays configured as the fallback.
func (f *videoFixture) withOABuild(t *testing.T) *VideoBuild {
	t.Helper()
	raw, err := os.ReadFile(f.engine.Program)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(f.dir, "oa-engine")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(dir, filepath.Base(f.engine.Program))
	if err := os.WriteFile(program, raw, 0o700); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	pin := testSdcppPackagePin(t, oaVideoPackage, programfiles.File{Path: filepath.Base(program), Size: int64(len(raw)), SHA256: hex.EncodeToString(sum[:])})
	pin.Release = "test-oa"
	b := &VideoBuild{Program: program, Pin: pin, Record: VideoEngineRecord(filepath.Dir(f.engine.Record), pin)}
	f.engine.OA = b
	f.engine.Sockets = shortSocketRoot(t)
	return b
}

// shortSocketRoot is a socket folder whose paths fit an AF_UNIX name.
func shortSocketRoot(t *testing.T) string {
	t.Helper()
	root, err := os.MkdirTemp("", "oa-v-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(root) })
	return filepath.Join(root, "s")
}

// The stranger's local exchange is expected to finish as soon as the engine
// refuses it. Dial and I/O each retain the existing fixture startup margin.
const videoStrangerIOBudget = 10 * time.Second

// TestVideoEndpointStrangerHelper is the stranger the inherited-endpoint
// test starts: another process of the same account that dials the engine's
// endpoint and asks for its capabilities. It prints what it read.
func TestVideoEndpointStrangerHelper(t *testing.T) {
	path := os.Getenv("OA_VIDEO_STRANGER")
	if path == "" {
		t.Skip("the stranger runs only when the endpoint test starts it")
	}
	conn, err := net.DialTimeout("unix", path, videoStrangerIOBudget)
	if err != nil {
		os.Stdout.WriteString("dial: " + err.Error() + "\n")
		os.Exit(0)
	}
	if err := conn.SetDeadline(time.Now().Add(videoStrangerIOBudget)); err != nil {
		os.Stdout.WriteString("deadline: " + err.Error() + "\n")
		os.Exit(2)
	}
	conn.Write([]byte("GET /sdcpp/v1/capabilities HTTP/1.1\r\nHost: engine\r\nConnection: close\r\n\r\n"))
	answer, _ := io.ReadAll(conn)
	os.Stdout.WriteString("pid " + strconv.Itoa(os.Getpid()) + " read " + strconv.Quote(string(answer)) + "\n")
	os.Exit(0)
}

// ENGINE-E7, point D (architect ruling 2026-11-28; provider kit KIT-PK4):
// with OA's build installed and proved, a video runs on the stand-in through
// the production launch on its inherited endpoint, oa-endpoint:<N>, with no
// port. The provider reaches it through a client that binds each connection
// to the engine's job; a stranger of the same account that dials the
// endpoint is refused by the engine before any answer; the engine's tree
// holds no TCP or UDP socket (CheckSocketOnly).
func TestVideoServesOnTheInheritedEndpoint(t *testing.T) {
	requireEnginePeer(t)
	refusals := filepath.Join(t.TempDir(), "refusals.txt")
	f := newVideoFixture(t, "--fake-refusals-file="+refusals)
	b := f.withOABuild(t)
	h, records := f.recordingHost(t, newFakeLeases(), nil)
	op := startVideo(t, h, videoRequest("job-1"))
	observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
	// OA's build writes AVI for the WebM preset until it has a WebM writer,
	// and the launch records it once.
	if observed.Status != wire.VideoStateCompleted || observed.Delivery == nil || observed.Delivery.MediaType != "video/avi" {
		t.Fatalf("observed %+v", observed)
	}
	records.await(t, func(r logwire.Record) bool {
		return r.Msg == "video format" && r.Attrs["preset"] == "webm" && r.Attrs["served"] == "avi" && r.Attrs["reason"] == oaVideoFormatReason
	})
	words := strings.Split(readFile(f.dir, "args.txt"), "\n")
	i := slices.Index(words, "--listen-ip")
	if i < 0 || i+1 >= len(words) || !strings.HasPrefix(words[i+1], enginelaunch.EndpointPrefix) || slices.Contains(words, "--listen-port") {
		t.Fatalf("OA's build was not given its endpoint alone: %q", words)
	}
	h.video.mu.Lock()
	p := h.video.process
	h.video.mu.Unlock()
	if p == nil || p.port != 0 || p.base != "http://engine" || p.Socket() == "" || p.sampled == videoSampled {
		t.Fatalf("the launch %+v", p)
	}
	records.await(t, func(r logwire.Record) bool {
		return r.Msg == "engine output" && r.Attrs["output.program"] == b.Program
	})
	records.await(t, func(r logwire.Record) bool {
		return r.Msg == "engine transport" && r.Attrs["binding"] == "http-inherited" &&
			r.Attrs["reason"] == packageReason(oaVideoPackage) && r.Attrs["pin"] == b.Pin.Release
	})
	if err := enginelaunch.CheckSocketOnly(nil, p.contains); err != nil {
		t.Fatal(err)
	}
	if !h.VideoRunsOABuild() {
		t.Fatal("the host does not state OA's build as the one launched")
	}

	// A stranger of the same account dials the endpoint and reads nothing.
	stranger := exec.Command(os.Args[0], "-test.run=^TestVideoEndpointStrangerHelper$")
	stranger.Env = append(os.Environ(), "OA_VIDEO_STRANGER="+p.Socket())
	out, err := stranger.Output()
	if err != nil {
		t.Fatalf("the stranger: %v", err)
	}
	if !strings.Contains(string(out), `read ""`) && !strings.HasPrefix(string(out), "dial:") {
		t.Fatalf("the stranger read an answer: %s", out)
	}
	deadline := testWaitEnd(t)
	for !strings.Contains(readFile(filepath.Dir(refusals), "refusals.txt"), strconv.Itoa(stranger.ProcessState.Pid())) {
		if time.Now().After(deadline) {
			t.Fatalf("the engine did not refuse the stranger %d: %q; stranger said %s", stranger.ProcessState.Pid(),
				readFile(filepath.Dir(refusals), "refusals.txt"), out)
		}
		time.Sleep(20 * time.Millisecond)
	}
	// The provider's own calls still reach the engine.
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if ready, err := videoReady(p.base)(ctx, p.client); err != nil || !ready {
		t.Fatalf("the engine after the stranger: %v, %v", ready, err)
	}
}

// ENGINE-E7, point D, "Before the asset is published": with OA's build not
// installed, or installed but no longer the pinned files, the video runs on
// the publisher's build on loopback, sampled with videoSampled, and the
// launch records the binding loopback with the publisher package's reason
// and why OA's build was not taken. Its listener is on 127.0.0.1 alone.
func TestVideoFallsBackToThePublisherBuildWithItsReason(t *testing.T) {
	requireEnginePeer(t)
	for name, prepare := range map[string]func(t *testing.T, f *videoFixture){
		"not installed": func(*testing.T, *videoFixture) {},
		"changed": func(t *testing.T, f *videoFixture) {
			b := f.withOABuild(t)
			if err := os.WriteFile(b.Program, []byte("not the pinned build"), 0o700); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			f := newVideoFixture(t)
			prepare(t, f)
			h, records := f.recordingHost(t, newFakeLeases(), nil)
			observed := awaitVideo(t, h, startVideo(t, h, videoRequest("job-1")), wire.VideoStateCompleted, wire.VideoStateFailed)
			if observed.Status != wire.VideoStateCompleted {
				t.Fatalf("observed %+v", observed)
			}
			h.video.mu.Lock()
			p := h.video.process
			h.video.mu.Unlock()
			if p == nil || p.port == 0 || p.base != "http://127.0.0.1:"+strconv.Itoa(p.port) || p.sampled != videoSampled || p.Socket() != "" {
				t.Fatalf("the launch %+v", p)
			}
			reason := packageReason(videoPackage)
			if reason == "" {
				t.Fatal("the publisher's package records no reason")
			}
			records.await(t, func(r logwire.Record) bool {
				return r.Msg == "engine transport" && r.Attrs["binding"] == "loopback" && r.Attrs["reason"] == reason &&
					r.Attrs["oa_build"] != ""
			})
			records.await(t, func(r logwire.Record) bool {
				return r.Msg == "engine network" && r.Attrs["deny"] == "sampled" && r.Attrs["reason"] == videoSampled
			})
			if err := engineSockets(p); err != nil {
				t.Fatalf("the loopback launch's sockets: %v", err)
			}
			if h.VideoRunsOABuild() {
				t.Fatal("the host states OA's build while the publisher's runs")
			}
		})
	}
}

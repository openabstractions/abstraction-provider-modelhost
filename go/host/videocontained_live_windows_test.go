//go:build windows

package host

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	storage "github.com/openabstractions/abstraction-storage/go"
)

// TestLiveContainedVideoRunsOnTheGPU is OA's sd-server's GPU path inside its
// AppContainer (ENGINE-E7, point D; KIT-P7): modelhost installs OA's build
// from its archive by the bundled package's pins, places the set's files
// where they lie, and runs one short video through the host's own launch.
// The engine serves its inherited endpoint, runs in the launch set's sandbox
// with no network capability and read on the set's files, its sockets are
// read at readiness and never sampled, and ggml-vulkan names the GPU. The
// sandbox is removed afterwards and every access list it changed is
// restored. Everything is in the test's own state folder
// (MODELHOST_LIVE_STATE); the model files are read where they lie
// (MODELHOST_LIVE_VIDEO_FROM).
//
// OA's build serves the set's WebM preset in AVI until it has a WebM writer;
// MODELHOST_LIVE_VIDEO_FORMAT, when set, changes the preset's format.
func TestLiveContainedVideoRunsOnTheGPU(t *testing.T) {
	if os.Getenv("OA_LIVE_CONTAINED_VIDEO") != "1" {
		t.Skip("set OA_LIVE_CONTAINED_VIDEO=1 with MODELHOST_LIVE_VIDEO_ARCHIVE, MODELHOST_LIVE_VIDEO_FROM, MODELHOST_LIVE_STATE and MODELHOST_LIVE_SOCKETS")
	}
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is not set", name)
		}
		return value
	}
	archive, from, state, sockets := need("MODELHOST_LIVE_VIDEO_ARCHIVE"), need("MODELHOST_LIVE_VIDEO_FROM"),
		need("MODELHOST_LIVE_STATE"), need("MODELHOST_LIVE_SOCKETS")
	setName := os.Getenv("MODELHOST_LIVE_VIDEO_SET")
	if setName == "" {
		setName = LTX25.Name
	}
	set, ok := VideoModelSetNamed(setName)
	if !ok {
		t.Fatalf("no video model set is named %q", setName)
	}
	if format := os.Getenv("MODELHOST_LIVE_VIDEO_FORMAT"); format != "" {
		set.Preset.OutputFormat = format
	}
	pin, ok := PinnedOAVideoEngine(runtime.GOOS, runtime.GOARCH)
	if !ok {
		t.Fatal("no OA sd-server build for this platform")
	}
	defer removeLiveSandboxes(t, state)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	files := programfiles.NewVerifier(programfiles.Options{})
	// modelhostd engine install --kind sdcpp --archive <OA's archive>.
	record := VideoEngineRecord(state, pin)
	if _, err := InstallEngine(ctx, files, pin, archive, filepath.Join(state, "engines", "sd.cpp-"+pin.Release), record); err != nil {
		t.Fatalf("install OA's build: %v", err)
	}
	oa := OAVideoBuild(state, runtime.GOOS, runtime.GOARCH)
	if oa == nil {
		_, err := RecordedRoot(record)
		t.Fatalf("the installed build is not recorded: %v; the state folder: %v", err, files.StateProblem(record))
	}
	started := time.Now()
	if _, err := PlaceVideoModels(ctx, set, []ModelSearch{FolderSearch(from)}, VideoModelPlaces(state, set)); err != nil {
		t.Fatalf("place the %s files: %v", set.Name, err)
	}
	t.Logf("placed the %s files in %s", set.Name, time.Since(started).Round(time.Second))
	store, err := storage.NewContentStore("video", filepath.Join(state, "content"))
	if err != nil {
		t.Fatal(err)
	}
	engine := VideoEngine{OA: oa, Sandboxed: true, Sockets: sockets, Record: record, Temp: filepath.Join(state, "engine-temp"),
		Set: set, Places: VideoModelPlaces(state, set), ModelRecord: VideoModelRecord(state, set), Files: files,
		Ready: 10 * time.Minute, MemoryLimit: set.MemoryLimit}
	h, records, err := newRecordingHost(Options{Leases: newFakeLeases(), Source: fakeSource{}, Idle: time.Hour,
		OnError: func(err error) { t.Logf("provider: %v", err) },
		Video:   &VideoOptions{Model: set.Name, Engine: engine, Store: store, TimeLimit: 20 * time.Minute}})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	started = time.Now()
	// The fewest frames the set takes: 300 ms at 24 fps is 8, aligned to 9.
	admission := h.VideoServer().Start(ctx, testCaller, wire.VideoRequest{RequestID: "live-1", Model: set.Name,
		Prompt: "a lighthouse at dusk, waves", Size: "auto", DurationMs: 300, Seed: 7})
	if admission.Outcome != wire.StartOutcomeAccepted {
		t.Fatalf("admission %+v", admission)
	}
	// The live encode already has a caller deadline. Sample once per second
	// and let that deadline interrupt the gap between samples.
	const progressPoll = time.Second
	poll := time.NewTicker(progressPoll)
	defer poll.Stop()
	var observed wire.VideoObservation
	for {
		observed = h.VideoServer().Observe(ctx, testCaller, admission.Operation)
		if observed.Status == wire.VideoStateCompleted || observed.Status == wire.VideoStateFailed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("the video is %s after %s: %v", observed.Status, time.Since(started), ctx.Err())
		case <-poll.C:
		}
	}
	elapsed := time.Since(started)
	output := ""
	for _, r := range records.snapshot() {
		if r.Msg == "engine output" {
			output += r.Attrs["output.private"] + "\n"
		}
	}
	if observed.Status != wire.VideoStateCompleted || observed.Delivery == nil {
		t.Fatalf("observed %+v after %s\n%s", observed, elapsed, output)
	}
	h.video.mu.Lock()
	p := h.video.process
	h.video.mu.Unlock()
	if p == nil || p.port != 0 || p.Socket() == "" || p.sampled != "" || !p.owned.NetworkDenied() {
		t.Fatalf("OA's build did not run contained on its endpoint: %+v", p)
	}
	if err := enginelaunch.CheckSocketOnly(nil, p.contains); err != nil {
		t.Fatal(err)
	}
	// ggml-vulkan names device 0 and the Vulkan backend loads; sd.cpp then
	// places every parameter in that device's memory.
	// The sandbox reads the held model files and no folder (ruling
	// 2026-11-28, amendment "the upscaler folder"): its only folder entries
	// are the ancestors' attributes.
	manifests, err := filepath.Glob(filepath.Join(SandboxFolder(state), "*.json"))
	if err != nil || len(manifests) == 0 {
		t.Fatalf("no sandbox manifest: %v", err)
	}
	for _, manifest := range manifests {
		raw, err := os.ReadFile(manifest)
		if err != nil {
			t.Fatal(err)
		}
		var m sandbox.Manifest
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		for _, g := range m.Grants {
			if g.Access == sandbox.Attributes {
				continue
			}
			if info, err := os.Stat(g.Path); err != nil || g.Tree || !info.Mode().IsRegular() {
				t.Fatalf("the sandbox grants %s %s, which is no model file", g.Access, g.Path)
			}
		}
	}
	if !strings.Contains(output, "ggml_vulkan: 0 = ") || !strings.Contains(output, "loaded Vulkan backend") {
		t.Fatalf("the engine did not reach the GPU inside its container:\n%s", output)
	}
	frames := sdcpp.AlignFramesTo(8, set.FrameStep)
	summary := []string{fmt.Sprintf("%s, %d frames at %dx%d as %s (%d bytes) in %s, network denied %t, endpoint %s",
		set.Name, frames, set.Preset.Width, set.Preset.Height, observed.Delivery.MediaType, observed.Delivery.Size,
		elapsed.Round(time.Second), p.owned.NetworkDenied(), p.Socket())}
	for _, line := range strings.Split(output, "\n") {
		if strings.Contains(line, "ggml_vulkan") || strings.Contains(line, "VRAM") || strings.Contains(line, "listening on") ||
			strings.Contains(line, "completed in") {
			summary = append(summary, strings.TrimSpace(line))
		}
	}
	t.Log(strings.Join(summary, "\n"))
	// The summary stays beside the test's state for the run's record.
	if err := os.WriteFile(filepath.Join(state, "live-video.txt"), []byte(strings.Join(summary, "\n")+"\n"), 0o600); err != nil {
		t.Error(err)
	}
}

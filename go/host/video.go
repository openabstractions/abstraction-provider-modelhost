package host

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	digestfmt "github.com/openabstractions/abstraction-storage/go/digest"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	"github.com/openabstractions/abstraction-provider-kit/go/videoops"
	"github.com/openabstractions/abstraction-resource/go/gpufault"
	"github.com/openabstractions/abstraction-resource/go/holder"
	storage "github.com/openabstractions/abstraction-storage/go"
)

// VideoOptions is the video engine kind: one model name callers ask for,
// served by one sd-server this provider owns (CONTRACT.md MODELHOST-V1..V9).
type VideoOptions struct {
	// Model is the name the router lists and callers ask for; empty reads
	// the name of Engine.Set, and any other name is refused.
	Model string
	// Engine is the engine and its model set; the set carries the preset
	// (INF-G8) and the bounds a request is held to (MODELHOST-V6).
	Engine VideoEngine
	// Store is the provider's content store: the runtime stages first
	// frames in it and reads results from it.
	Store *storage.ContentStore
	// TimeLimit bounds one generation once the engine accepted it; zero
	// reads DefaultVideoTimeLimit.
	TimeLimit time.Duration
	// Poll is how often a job is read; zero reads defaultVideoPoll.
	Poll time.Duration
	// Retention is how long an ended operation and its request_id stay
	// held; zero reads defaultVideoRetention, and less is raised to it.
	Retention time.Duration
}

const (
	defaultVideoPoll = time.Second
	// maxEngineErrors is how many failed job reads in a row end a job.
	maxEngineErrors = 30
	// DefaultVideoMemoryLimit is the engine job's per-process memory limit
	// on Windows: the measured peak commit of 1280x704x121, 32.8 GB, with
	// about 30 percent above it (research/live-runs/2026-10-01.md, video
	// addendum condition 11).
	DefaultVideoMemoryLimit = 40 << 30
)

// videoHost is the model host's video@1: the provider kit's operation table
// (videoops, KIT-V1..KIT-V6) running the set on sd-server, with the running
// sd-server's address and process.
type videoHost struct {
	*videoops.Table
	host *Host
	opts VideoOptions
	// kind is the set's engine: sd-server.
	kind videoops.Kind
	// beforeSubmit, set by tests only, runs with the engine's base after
	// the engine is ready and before the job is submitted.
	beforeSubmit func(base string)

	mu      sync.Mutex
	base    string
	process *Process
}

func newVideoHost(h *Host, opts VideoOptions) (*videoHost, error) {
	setName := opts.Engine.Set.Name
	if opts.Model == "" {
		opts.Model = setName
	}
	if opts.Model == "" || opts.Store == nil {
		return nil, errors.New("modelhost: the video kind needs a model set and a content store")
	}
	if opts.Model != setName {
		return nil, fmt.Errorf("modelhost: the video model %q is not the model set %q", opts.Model, setName)
	}
	if err := opts.Engine.Set.valid(); err != nil {
		return nil, fmt.Errorf("modelhost: %w", err)
	}
	if opts.Poll <= 0 {
		opts.Poll = defaultVideoPoll
	}
	table, err := videoops.New(videoops.Options{Model: opts.Model, Store: opts.Store, TimeLimit: opts.TimeLimit,
		Retention: opts.Retention, Holder: h.resources, GPU: h.options.GPU, Now: h.options.Now})
	if err != nil {
		return nil, fmt.Errorf("modelhost: %w", err)
	}
	v := &videoHost{Table: table, host: h, opts: opts}
	var kind videoops.Kind = sdKind{v: v}
	v.kind = kind
	table.Serve(kind)
	return v, nil
}

func (v *videoHost) close() { v.Table.Close() }

// active reports queued or running video work; the holder keeps the engine
// while it is (video addendum condition 6).
func (v *videoHost) active() bool { return v.Table.Active() }

// setStep records the generation's percent from the engine's output, at
// most 99 until the result is kept.
func (v *videoHost) setStep(op *videoOp) {
	v.mu.Lock()
	p := v.process
	v.mu.Unlock()
	if p == nil || p.progress == nil {
		return
	}
	percent, ok := p.progress.percent()
	if !ok {
		return
	}
	v.SetPercent(op, percent)
}

// resetProgress starts the engine's step counts afresh for the next job.
func (v *videoHost) resetProgress() {
	v.mu.Lock()
	p := v.process
	v.mu.Unlock()
	if p != nil && p.progress != nil {
		p.progress.reset()
	}
}

// sdKind runs a video on the pinned sd-server.
type sdKind struct{ v *videoHost }

func (k sdKind) Bounds() videoBounds {
	s := k.v.opts.Engine.Set
	return videoBounds{Width: s.Preset.Width, Height: s.Preset.Height, FPS: s.Preset.FPS, Sizes: s.Sizes,
		MaxFrames: s.MaxFrames, MaxFPS: s.MaxFPS, FirstFrame: s.FirstFrame, FrameStep: s.FrameStep}
}

// admit builds the body once, so a request the engine would refuse is
// refused before it is queued.
func (k sdKind) Admit(params sdcpp.VideoParams) (wire.StartOutcome, string) {
	if _, err := sdcpp.BuildVideoRequest(k.v.opts.Engine.Set.Preset, params); err != nil {
		return wire.StartOutcomeUnsupportedFeature, reasonOf(err)
	}
	return wire.StartOutcomeAccepted, ""
}

func (k sdKind) Fingerprint(params sdcpp.VideoParams) gpufault.Fingerprint {
	return k.v.fingerprint(params)
}

func (k sdKind) Run(ctx context.Context, op *videoOp) {
	v := k.v
	base, err := v.host.ensureVideo(ctx)
	if cancelled(op) {
		return
	}
	if err != nil {
		v.Finish(op, wire.VideoStateFailed, loadFailure(err), nil)
		return
	}
	params := v.Params(op)
	preset := v.preset(base)
	body, err := sdcpp.BuildVideoRequest(preset, params)
	if err != nil {
		v.Finish(op, wire.VideoStateFailed, reasonOf(err), nil)
		return
	}
	if v.beforeSubmit != nil {
		v.beforeSubmit(base)
	}
	v.resetProgress()
	job, err := v.submit(ctx, base, body)
	if err != nil {
		if cancelled(op) {
			// The engine may have taken the job before the cancel cut the
			// call short; only stopping it is sure to end that job.
			v.host.resources.Unload(v.opts.Model, "video cancel")
			return
		}
		v.Finish(op, wire.VideoStateFailed, videoEngineRefused, nil)
		return
	}
	v.follow(ctx, op, params, preset.OutputFormat, base, job)
}

// fingerprint is what a video dispatches on the GPU: the model, the pinned
// engine, the size, the length, whether a first frame conditions it, and
// the engine's configured arguments. The prompt and seed are not part of it.
func (v *videoHost) fingerprint(p sdcpp.VideoParams) gpufault.Fingerprint {
	set := v.opts.Engine.Set
	return gpufault.Fingerprint{Model: v.opts.Model + " set=" + set.Name + " options=" + strings.Join(set.Options, " "),
		Engine: "sd-server " + v.opts.Engine.Pin.Release,
		Shape: fmt.Sprintf("%dx%dx%d fps%d image=%t args=%s", p.Width, p.Height, p.Frames, p.FPS,
			len(p.InitImage) > 0, strings.Join(v.opts.Engine.Arguments, " "))}
}

// errVideoEngineGone is a call for an engine that no longer runs at the base
// it was started on.
var errVideoEngineGone = errors.New("the video engine at this address is not running")

// engine is the bound client of the running sd-server at base: each of its
// connections is bound to the engine's contained tree, on OA's build's
// inherited endpoint by BindInheritedUnixServer and on the publisher's
// loopback port by the TCP owner table, so no other process receives a byte
// (inference CONTRACT.md INF-EL2, MODELHOST-L7, KIT-PK4).
func (v *videoHost) engine(base string) (*http.Client, error) {
	p, err := v.runningEngine(base)
	if err != nil {
		return nil, err
	}
	return p.client, nil
}

func (v *videoHost) runningEngine(base string) (*Process, error) {
	v.mu.Lock()
	p := v.process
	v.mu.Unlock()
	if p == nil || p.base != base || p.client == nil {
		return nil, errVideoEngineGone
	}
	select {
	case <-p.exited:
		return nil, errVideoEngineGone
	default:
	}
	return p, nil
}

// submit posts one checked body and returns the engine's job id.
func (v *videoHost) submit(ctx context.Context, base string, body []byte) (string, error) {
	if err := sdcpp.CheckVideoRequest(body); err != nil {
		return "", err
	}
	client, err := v.engine(base)
	if err != nil {
		return "", err
	}
	call, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	request, err := http.NewRequestWithContext(call, http.MethodPost, base+"/sdcpp/v1/vid_gen", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := client.Do(request)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()
	job, err := sdcpp.ReadVideoJob(io.LimitReader(response.Body, sdcpp.MaxJobErrorBytes))
	if response.StatusCode != http.StatusAccepted || err != nil || !validJobID(job.ID) {
		return "", fmt.Errorf("the engine answered %d", response.StatusCode)
	}
	return job.ID, nil
}

// validJobID matches the job id the engine's routes accept.
func validJobID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for _, c := range id {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

// follow polls the engine's job at a bounded interval until it ends, a
// cancel arrives or the preset's time passes (video addendum conditions 9
// and 10).
func (v *videoHost) follow(ctx context.Context, op *videoOp, params sdcpp.VideoParams, format, base, job string) {
	deadline := time.NewTimer(v.TimeLimit())
	defer deadline.Stop()
	poll := time.NewTicker(v.opts.Poll)
	defer poll.Stop()
	engineState, failures := sdcpp.JobQueued, 0
	for {
		select {
		case <-op.Cancel():
			v.stopJob(base, job, engineState)
			return
		case <-v.Done():
			v.Finish(op, wire.VideoStateFailed, videoEngineLost, nil)
			return
		case <-deadline.C:
			v.host.resources.Unload(v.opts.Model, "video time limit")
			v.Finish(op, wire.VideoStateFailed, videoEngineTimeout, nil)
			return
		case <-poll.C:
		}
		state, err := v.read(ctx, base, job)
		if err != nil {
			if cancelled(op) {
				continue
			}
			failures++
			if failures >= maxEngineErrors || !v.host.videoAlive() {
				reason := v.Lost(ctx, op)
				v.host.resources.Unload(v.opts.Model, "video engine lost")
				v.Finish(op, wire.VideoStateFailed, reason, nil)
				return
			}
			continue
		}
		failures = 0
		engineState = state.Status
		switch state.Status {
		case sdcpp.JobQueued:
			v.SetState(op, wire.VideoStateQueued, max(state.QueuePosition, 1))
		case sdcpp.JobGenerating:
			v.SetState(op, wire.VideoStateGenerating, 0)
			v.setStep(op)
		case sdcpp.JobCompleted:
			v.complete(op, params, format, state.Result)
			return
		case sdcpp.JobFailed:
			v.Finish(op, wire.VideoStateFailed, videoEngineFailed, nil)
			return
		case sdcpp.JobCancelled:
			// Only this provider cancels its jobs; another caller of the
			// port did.
			v.Finish(op, wire.VideoStateFailed, videoEngineFailed, nil)
			return
		}
	}
}

// read is one GET of the job, its answer read with the reviewed cap.
func (v *videoHost) read(ctx context.Context, base, job string) (sdcpp.VideoJob, error) {
	call, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	p, err := v.runningEngine(base)
	if err != nil {
		return sdcpp.VideoJob{}, err
	}
	// Exited follows the engine's drained output. End a pending HTTP read
	// there, while its reset record is still in the classification window.
	// The caller's cancellation or read deadline also ends this waiter.
	go func() {
		select {
		case <-p.exited:
			cancel()
		case <-call.Done():
		}
	}()
	request, err := http.NewRequestWithContext(call, http.MethodGet, base+"/sdcpp/v1/jobs/"+job, nil)
	if err != nil {
		return sdcpp.VideoJob{}, err
	}
	response, err := p.client.Do(request)
	if err != nil {
		return sdcpp.VideoJob{}, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return sdcpp.VideoJob{}, fmt.Errorf("the engine answered %d", response.StatusCode)
	}
	state, err := sdcpp.ReadVideoJob(response.Body)
	if err != nil {
		return sdcpp.VideoJob{}, err
	}
	if state.ID != job {
		return sdcpp.VideoJob{}, errors.New("the engine answered for another job")
	}
	return state, nil
}

// preset is the set's preset as the engine at base writes it: OA's build
// has no WebM writer until libwebp and libwebm have the owner's word, and
// serves a WebM preset in AVI (ruling 2026-11-28, amendment "the contained
// engine's launcher", D's WebM). The launch records it once.
func (v *videoHost) preset(base string) sdcpp.VideoPreset {
	preset := v.opts.Engine.Set.Preset
	if p, err := v.runningEngine(base); err == nil && p.videoFormat != "" {
		preset.OutputFormat = p.videoFormat
	}
	return preset
}

// complete checks the result against what was asked and keeps it in the
// provider's store as one local delivery (INF-G3).
func (v *videoHost) complete(op *videoOp, params sdcpp.VideoParams, format string, result *sdcpp.VideoResult) {
	data, err := result.Container(format, params.Frames, params.FPS)
	if err != nil {
		v.Finish(op, wire.VideoStateFailed, videoEngineResult, nil)
		return
	}
	if format == sdcpp.FormatWebM {
		data = v.playableSound(data)
	}
	media := http.DetectContentType(data)
	if media != sdcpp.FormatMIME(format) && !(media == "video/avi" && format == sdcpp.FormatAVI) {
		v.Finish(op, wire.VideoStateFailed, videoEngineResult, nil)
		return
	}
	sum := sha256.Sum256(data)
	digest := digestfmt.Hex(sum[:])
	if err := v.Keep(digest, data); err != nil {
		v.Finish(op, wire.VideoStateFailed, "content:unavailable", nil)
		return
	}
	v.Finish(op, wire.VideoStateCompleted, "", &wire.Delivery{Digest: digest, MediaType: media, Size: int64(len(data)), Location: "local"})
}

// playableSound answers the clip with its PCM sound encoded as Vorbis, which
// WebM players play; sd-server writes PCM, which the WebM format does not
// list and Media Foundation refuses. A clip that cannot be re-encoded is
// delivered as the engine wrote it, and the log says why.
func (v *videoHost) playableSound(data []byte) []byte {
	out, sound, err := sdcpp.VorbisSound(data)
	logger := v.host.loadLogger
	switch {
	case err == nil:
		if logger != nil {
			logger.Info("video sound", "model", v.opts.Model, "codec", "vorbis", "channels", sound.Channels,
				"rate", sound.Rate, "seconds", fmt.Sprintf("%.2f", sound.Seconds()))
		}
		return out
	case errors.Is(err, sdcpp.ErrNoSound):
		if logger != nil {
			logger.Info("video sound", "model", v.opts.Model, "result", "the engine wrote no audio track")
		}
	case logger != nil:
		logger.Warn("video sound", "model", v.opts.Model, "result", "kept as the engine wrote it", "error", err.Error())
	}
	return data
}

// stopJob carries out a cancel: the engine's cancel route while it holds the
// job queued, and stopping its process tree once it generates or the route
// answers otherwise. The next job relaunches the engine.
func (v *videoHost) stopJob(base, job, state string) {
	if state == sdcpp.JobQueued {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		client, err := v.engine(base)
		var request *http.Request
		if err == nil {
			request, err = http.NewRequestWithContext(ctx, http.MethodPost, base+"/sdcpp/v1/jobs/"+job+"/cancel", nil)
		}
		if err == nil {
			response, err := client.Do(request)
			if err == nil {
				//unchecked: draining a bounded body for connection reuse; the status decides
				io.Copy(io.Discard, io.LimitReader(response.Body, sdcpp.MaxJobErrorBytes))
				//unchecked: the status decides; a failed close loses nothing read
				response.Body.Close()
				if response.StatusCode == http.StatusOK {
					return
				}
			}
		}
	}
	v.host.resources.Unload(v.opts.Model, "video cancel")
}

// ensureVideo loads the video engine under its lease, OA's build on its
// inherited endpoint or the publisher's on a free loopback port chosen for
// this launch, and returns where it answers.
func (h *Host) ensureVideo(ctx context.Context) (string, error) {
	v := h.video
	engine := v.opts.Engine
	amount := engine.Set.LeaseBytes()
	err := h.resources.Ensure(ctx, v.opts.Model, func() (holder.Component, error) {
		if err := engine.present(ctx); err != nil {
			var refused *Refusal
			if errors.As(err, &refused) {
				return holder.Component{}, refused
			}
			return holder.Component{}, refuse(NoEngine, "%v", err)
		}
		return holder.Component{Amount: amount, Start: func(ctx context.Context) (holder.Owned, error) {
			// OA's build serves an inherited endpoint and takes no port; the
			// publisher's fallback listens on a free loopback port.
			build, why := engine.build(ctx)
			port := 0
			if !build.inherited {
				var err error
				if port, err = FreePort(); err != nil {
					return nil, err
				}
			}
			process, err := engine.start(build, port, why)
			return v.ownStartedVideo(process, err)
		}}, nil
	})
	if err != nil {
		return "", h.mapFailure(v.opts.Model, amount, err)
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.base, nil
}

// ownStartedVideo transfers the occurrence to the holder. A failed
// handoff with an occurrence is kept for teardown and has no serving client.
func (v *videoHost) ownStartedVideo(process *Process, err error) (holder.Owned, error) {
	if process == nil {
		return nil, err
	}
	ready := v.opts.Engine.Ready
	if ready <= 0 {
		ready = DefaultVideoReady
	}
	owned := &ownedProcess{name: v.opts.Model, process: process, ready: ready, host: v.host}
	if err != nil {
		return owned, err
	}
	v.mu.Lock()
	v.base, v.process = process.base, process
	v.mu.Unlock()
	return owned, nil
}

// videoAlive reports whether the video engine last started still runs.
func (h *Host) videoAlive() bool {
	if h.video == nil {
		return false
	}
	h.video.mu.Lock()
	p := h.video.process
	h.video.mu.Unlock()
	if p == nil {
		return false
	}
	select {
	case <-p.exited:
		return false
	default:
		return true
	}
}

// VideoRunsOABuild reports whether the video kind launches OA's sd-server:
// the build of its last launch, or before the first launch, the build a
// launch would choose now (ENGINE-E7, point D). False when the video kind is
// not configured.
func (h *Host) VideoRunsOABuild() bool {
	if h.video == nil {
		return false
	}
	h.video.mu.Lock()
	p := h.video.process
	h.video.mu.Unlock()
	if p != nil {
		return p.endpoint != nil
	}
	//unchecked: why OA's build is not taken is recorded at a launch; here only the choice matters
	b, _ := h.video.opts.Engine.build(context.Background())
	return b.inherited
}

// VideoServer is this provider's video@1, for the service host's Video
// field; nil when the video kind is not configured.
func (h *Host) VideoServer() *videoHost { return h.video }

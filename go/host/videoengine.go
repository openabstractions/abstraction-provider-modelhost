package host

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/devicelost"
	"github.com/openabstractions/abstraction-provider-kit/go/enginehttp"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	"github.com/openabstractions/abstraction-resource/go/gpufault"

	identity "github.com/openabstractions/abstraction-identity"
)

// A VideoEngine is the sd-server of the pinned stable-diffusion.cpp release
// with the pinned video model set (video addendum; CONTRACT.md
// MODELHOST-V1..MODELHOST-V4). modelhostd stages the engine folder and
// records where each model file lies; both are proved before every start,
// and this package downloads nothing.
type VideoEngine struct {
	// Program is the absolute path of sd-server on this machine.
	Program string
	// Pin is the release Program belongs to; New reads PinnedVideoEngine
	// for this platform when it is zero.
	Pin EnginePin
	// gpuFamilies reads this computer's graphics families for the pin's
	// Targets; nil reads gpufamily.Machine. Only tests set it.
	gpuFamilies func() ([]string, error)
	// Record is the engine folder's metadata record (INF-F2).
	Record string
	// Set is the model set; New reads FastWan22TI2V5B when it is zero.
	Set VideoModelSet
	// Places is the record of where each pinned model file lies
	// (PlaceVideoModels), and ModelRecord the metadata record of their
	// placed proof (VideoModelPlaces, VideoModelRecord). The files stay
	// where a person or another application keeps them; OA copies none.
	Places, ModelRecord string
	// Files proves the engine folder and the placed model files; New makes
	// one when it is nil.
	Files *programfiles.Verifier
	// Arguments are the sd-server options a person configured; each must
	// be on the reviewed list (sdcpp.ParseArgs, MODELHOST-V3).
	Arguments []string
	// Ready bounds a load; zero reads DefaultVideoReady.
	Ready time.Duration
	// logger is this provider's own logger, which takes each engine line as
	// a record (KIT-P2, MODELHOST-V8); New sets it.
	logger *slog.Logger
	// Temp is the engine's private temporary folder; empty reads
	// engine-temp beside Record.
	Temp string
	// MemoryLimit, when not zero, is the job object's per-process memory
	// limit in bytes (video addendum condition 11).
	MemoryLimit uint64

	// OA is OA's own sd-server build when modelhostd installed it: a launch
	// runs it whenever its folder proves against its pin, on an inherited
	// endpoint (http-inherited) in its launch set's AppContainer; otherwise
	// the publisher's Program runs on loopback (ENGINE-E7, point D). Nil
	// launches the publisher's build alone.
	OA *VideoBuild
	// Sandboxed runs OA's build where the kernel denies it the network
	// (KIT-P7), as Engine.Sandboxed does for the chat engine; a launch the
	// sandbox cannot hold runs without the deny, with its reason recorded.
	// The publisher's loopback build is always sampled (videoSampled).
	Sandboxed bool
	// Sockets is the folder each launch directory of OA's build is made in;
	// empty reads enginelaunch.SocketRoot.
	Sockets string

	// fixture are the stand-in engine's own flags; only tests set them.
	fixture []string
	// beforeLaunch, set by tests only, runs with the chosen port before the
	// engine starts.
	beforeLaunch func(port int)
	report       func(error)
	// deviceLost hears the engine's own device-lost line with the process
	// that printed it (MODELHOST-G1).
	deviceLost func(p *Process, marker string)
	// exited receives the engine's exit record (MODELHOST-E1).
	exited func(EngineExit)
}

// A VideoBuild is OA's own sd-server build as modelhostd installed it: the
// stable-diffusion.cpp-oa-vulkan package (adopters/sdcpp), binding
// http-inherited, kit sdcpp (provider kit KIT-PK2).
type VideoBuild struct {
	// Program is the absolute path of the installed sd-server.
	Program string
	// Pin is the package's build for this platform (PinnedOAVideoEngine).
	Pin EnginePin
	// Record is the installed folder's metadata record (INF-F2).
	Record string
}

// videoBuild is the sd-server build one launch runs.
type videoBuild struct {
	program, record string
	pin             EnginePin
	// inherited is OA's build on its inherited endpoint; false is the
	// publisher's on loopback.
	inherited bool
	// reason is the binding's recorded reason (KIT-PK1).
	reason string
}

func (b videoBuild) tree() programfiles.Tree {
	return programfiles.Tree{Name: "stable-diffusion.cpp " + b.pin.Release, Root: filepath.Dir(b.program),
		Manifest: b.pin.manifest(), Record: b.record}
}

// binding is the build's binding kind by its wire word.
func (b videoBuild) binding() string {
	if b.inherited {
		return "http-inherited"
	}
	return "loopback"
}

// configured reports a build that names no pinned program.
func (b videoBuild) configured() error {
	if b.program == "" {
		return errors.New("no stable-diffusion.cpp engine is configured; declare one with --video-engine")
	}
	if !filepath.IsAbs(b.program) {
		return fmt.Errorf("the engine path %s is not absolute", b.program)
	}
	if info, err := os.Stat(b.program); err != nil || info.IsDir() {
		return fmt.Errorf("no engine at %s", b.program)
	}
	if b.pin.Release == "" {
		return fmt.Errorf("no reviewed stable-diffusion.cpp release is pinned for %s/%s; this provider launches no other", runtime.GOOS, runtime.GOARCH)
	}
	if err := b.pin.valid(); err != nil {
		return err
	}
	if !identity.SamePathName(filepath.Base(b.program), b.pin.Program) {
		return fmt.Errorf("the engine %s is not %s of the pinned stable-diffusion.cpp %s", b.program, b.pin.Program, b.pin.Release)
	}
	if !filepath.IsAbs(b.record) {
		return errors.New("the engine has no absolute metadata record")
	}
	return nil
}

// publisher is the publisher's build on loopback.
func (e VideoEngine) publisher() videoBuild {
	return videoBuild{program: e.Program, pin: e.Pin, record: e.Record, reason: packageReason(videoPackage)}
}

// build is the sd-server a launch runs: OA's build when it is installed and
// its folder proves against its pin on this computer, and otherwise the
// publisher's, with why OA's was not taken (ENGINE-E7, point D: before OA's
// asset is published, refusing the video kind would remove video
// everywhere).
func (e VideoEngine) build(ctx context.Context) (videoBuild, error) {
	if e.OA == nil {
		return e.publisher(), errors.New("OA's sd-server build is not installed")
	}
	b := videoBuild{program: e.OA.Program, pin: e.OA.Pin, record: e.OA.Record, inherited: true, reason: packageReason(oaVideoPackage)}
	if err := b.configured(); err != nil {
		return e.publisher(), err
	}
	if err := b.pin.fits("stable-diffusion.cpp "+b.pin.Release, e.gpuFamilies); err != nil {
		return e.publisher(), err
	}
	if e.Files == nil {
		return e.publisher(), errors.New("the engine has no verifier")
	}
	if err := e.Files.Check(ctx, b.tree()); err != nil {
		return e.publisher(), fmt.Errorf("OA's sd-server folder %s is not the pinned %s: %w", filepath.Dir(b.program), b.pin.Release, err)
	}
	return b, nil
}

// memoryLimit is the configured limit, raised to the set's need (a set's
// measured peak above the default would end every run).
func (e VideoEngine) memoryLimit() uint64 {
	if e.MemoryLimit != 0 && e.Set.MemoryLimit > e.MemoryLimit {
		return e.Set.MemoryLimit
	}
	return e.MemoryLimit
}

// configured reports a video engine configuration without its model set,
// places record or verifier; each build checks its own program.
func (e VideoEngine) configured() error {
	if err := e.Set.valid(); err != nil {
		return err
	}
	if !filepath.IsAbs(e.Places) || !filepath.IsAbs(e.ModelRecord) {
		return errors.New("the video model places and their record must be absolute paths")
	}
	if e.Files == nil {
		return errors.New("the engine has no verifier")
	}
	return nil
}

// placed is each pinned model file where the places record says it lies,
// as enginefiles proves it in place (INF-F7).
func (e VideoEngine) placed() ([]programfiles.Placed, map[string]string, error) {
	where, owners, err := readPlacesOwned(e.Places, e.Set)
	if err != nil {
		return nil, nil, err
	}
	out := make([]programfiles.Placed, 0, len(e.Set.Files))
	for _, f := range e.Set.Files {
		out = append(out, programfiles.Placed{Path: where[f.Name], Size: f.Size, SHA256: f.SHA256, Owners: owners[f.Name]})
	}
	return out, where, nil
}

// present proves the engine folder and the placed model files and releases
// them at once; it is the only check before a lease is asked for. OA's
// build was proved by build; the publisher's is proved here.
func (e VideoEngine) present(ctx context.Context) error {
	if err := e.configured(); err != nil {
		return err
	}
	//unchecked: why OA's build was not taken is recorded at the start; the publisher's is proved here
	b, _ := e.build(ctx)
	if !b.inherited {
		if err := b.configured(); err != nil {
			return err
		}
		if err := b.pin.fits("stable-diffusion.cpp "+b.pin.Release, e.gpuFamilies); err != nil {
			return err
		}
		if err := e.Files.Check(ctx, b.tree()); err != nil {
			return fmt.Errorf("the engine folder %s is not the pinned stable-diffusion.cpp %s (%w); stage %s with modelhostd engine install --kind sdcpp",
				filepath.Dir(b.program), b.pin.Release, err, b.pin.Archive)
		}
	}
	files, _, err := e.placed()
	if err != nil {
		return err
	}
	if err := e.Files.CheckPlaced(ctx, e.Set.Name, files, e.ModelRecord); err != nil {
		if plain := placedProblem(err, downloadVideoAgain); plain != "" {
			return fmt.Errorf("%s (%w)", plain, err)
		}
		return fmt.Errorf("the %s files are not the pinned ones where they were placed (%w); place them again with modelhostd models install --kind sdcpp", e.Set.Name, err)
	}
	return nil
}

// CheckVideoEngine proves program's folder against this platform's pinned
// stable-diffusion.cpp release the way a video does before its lease,
// writes record and releases the folder.
func CheckVideoEngine(ctx context.Context, program, record string) error {
	//unchecked: a platform with no pin leaves pin zero, which configured refuses by name
	pin, _ := PinnedVideoEngine(runtime.GOOS, runtime.GOARCH)
	if program == "" || !filepath.IsAbs(program) {
		return errors.New("the engine path must be absolute")
	}
	if pin.Release == "" {
		return fmt.Errorf("no reviewed stable-diffusion.cpp release is pinned for %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	if !identity.SamePathName(filepath.Base(program), pin.Program) {
		return fmt.Errorf("the engine %s is not %s of the pinned stable-diffusion.cpp %s", program, pin.Program, pin.Release)
	}
	b := videoBuild{program: program, pin: pin, record: record}
	return programfiles.NewVerifier(programfiles.Options{}).Check(ctx, b.tree())
}

// CheckVideoModels proves set's files where places says they lie, as a
// video does before its lease.
func CheckVideoModels(ctx context.Context, files *programfiles.Verifier, set VideoModelSet, places, record string) error {
	e := VideoEngine{Set: set, Places: places, ModelRecord: record}
	placed, _, err := e.placed()
	if err != nil {
		return err
	}
	return files.CheckPlaced(ctx, set.Name, placed, record)
}

// arguments is the checked sd-server command line for the publisher's build
// on port, or OA's on endpoint, passing each model file at the path where
// maps its name to: the one start holds. Every
// argument the sd.cpp GPU dispatch row requires is added to the configured
// ones (resource RES-G5, MODELHOST-G1); the set's switches are OR-ed in.
func (e VideoEngine) arguments(port int, endpoint string, where map[string]string) ([]string, error) {
	configured := e.Arguments
	if row, ok := gpufault.DispatchFor(gpufault.EngineSDCpp); ok {
		configured = row.WithArgs(configured)
	}
	a, err := sdcpp.ParseArgs(configured)
	if err != nil {
		return nil, err
	}
	set, err := sdcpp.ParseArgs(e.Set.Options)
	if err != nil {
		return nil, fmt.Errorf("the model set's options: %w", err)
	}
	if a, err = withSwitches(a, set); err != nil {
		return nil, err
	}
	a.ListenPort, a.Endpoint = port, endpoint
	fields := map[string]*string{RoleDiffusionModel: &a.DiffusionModel, RoleT5XXL: &a.T5XXL, RoleTAE: &a.TAE,
		RoleLLM: &a.LLM, RoleVAE: &a.VAE, RoleAudioVAE: &a.AudioVAE, RoleUpscaler: &a.HiresUpscalersDir}
	for _, f := range e.Set.Files {
		path, ok := fields[f.Role]
		if !ok {
			return nil, fmt.Errorf("the model set passes %s, which sd-server is not given", f.Role)
		}
		if !filepath.IsAbs(where[f.Name]) {
			return nil, fmt.Errorf("no place is recorded for %s", f.Name)
		}
		*path = where[f.Name]
		switch {
		case f.Role == RoleUpscaler && endpoint != "":
			// OA's build takes the held file by the name requests use and
			// lists no folder (ruling 2026-11-28, amendment "the upscaler
			// folder").
			*path = ""
			a.HiresUpscalerFile = where[f.Name]
			a.HiresUpscalerName = strings.TrimSuffix(f.Name, filepath.Ext(f.Name))
		case f.Role == RoleUpscaler:
			// The publisher's sd-server resolves the request's upscaler name
			// inside this folder, where the held file lies.
			*path = filepath.Dir(where[f.Name])
		}
	}
	return a.Build()
}

// withSwitches turns on every switch set carries in a; a person's own
// switches and values stay. A model set passes switches alone: one that
// carries a valued option is refused rather than dropped.
func withSwitches(a, set sdcpp.Args) (sdcpp.Args, error) {
	if set.MaxVRAM != "" || set.Backend != "" || set.Threads != 0 || set.VAETileSize != "" {
		return sdcpp.Args{}, fmt.Errorf("the model set's options carry a valued option; a set passes switches only")
	}
	a.FlashAttention = a.FlashAttention || set.FlashAttention
	a.DiffusionFlashAttention = a.DiffusionFlashAttention || set.DiffusionFlashAttention
	a.DiffusionConvDirect = a.DiffusionConvDirect || set.DiffusionConvDirect
	a.VAEConvDirect = a.VAEConvDirect || set.VAEConvDirect
	a.OffloadToCPU = a.OffloadToCPU || set.OffloadToCPU
	a.AutoFit = a.AutoFit || set.AutoFit
	a.VAETiling = a.VAETiling || set.VAETiling
	a.TemporalTiling = a.TemporalTiling || set.TemporalTiling
	a.Verbose = a.Verbose || set.Verbose
	a.Color = a.Color || set.Color
	return a, nil
}

// videoEnvironmentNames are the engine environment's names: the clean
// environment's, with no key; sd-server has none.
func checkVideoEnvironment(env []string) error {
	seen := map[string]bool{}
	for _, item := range env {
		name, value, ok := strings.Cut(item, "=")
		upper := strings.ToUpper(name)
		if !ok || upper == "LLAMA_API_KEY" || !engineEnvironmentNames[upper] || sdcpp.ForbiddenEnvironment(upper) || seen[upper] || value == "" {
			return fmt.Errorf("%w: %q", ErrEngineEnvironment, name)
		}
		seen[upper] = true
	}
	if len(env) == 0 {
		return fmt.Errorf("%w: empty", ErrEngineEnvironment)
	}
	return nil
}

// start runs build b with the pinned files, the engine folder and the
// placed model files proved and held until the engine's exit is confirmed
// (MODELHOST-V1, V2), from the clean environment (V4), each line of its
// output a record of this provider (V8). The publisher's build listens on
// loopback port; OA's serves the inherited endpoint of a fresh launch
// directory (port zero), in its launch set's AppContainer when the provider
// is sandboxed (ENGINE-E7, point D).
func (e VideoEngine) start(b videoBuild, port int, why error) (*Process, error) {
	if err := e.configured(); err != nil {
		return nil, refuse(NoEngine, "%v", err)
	}
	if err := b.configured(); err != nil {
		return nil, refuse(NoEngine, "%v", err)
	}
	if err := b.pin.fits("stable-diffusion.cpp "+b.pin.Release, e.gpuFamilies); err != nil {
		return nil, err
	}
	placed, _, err := e.placed()
	if err != nil {
		return nil, refuse(NoEngine, "%v", err)
	}
	// A person's arguments are refused before anything is held.
	if _, err := sdcpp.ParseArgs(e.Arguments); err != nil {
		return nil, refuse(Unavailable, "%v", err)
	}
	temp := e.Temp
	if temp == "" {
		temp = filepath.Join(filepath.Dir(e.Record), "engine-temp")
	}
	env, omitted, err := Engine{Temp: temp, Record: e.Record}.cleanEnvironment()
	if err != nil {
		return nil, refuse(Unavailable, "the engine environment: %v", err)
	}
	if err := checkVideoEnvironment(env); err != nil {
		return nil, refuse(Unavailable, "the engine environment: %v", err)
	}
	if e.report != nil {
		for _, diagnostic := range omitted {
			e.report(diagnostic)
		}
	}
	engineHold, err := e.Files.Launch(context.Background(), b.tree())
	if err != nil {
		return nil, refuse(NoEngine, "the engine folder: %v", err)
	}
	// The model files are held where they lie, read-shared only, until the
	// engine's exit is confirmed (INF-F2, INF-F7).
	modelHold, err := e.Files.LaunchPlaced(context.Background(), e.Set.Name, placed, e.ModelRecord)
	if err != nil {
		//unchecked: the refusal below is the error returned; a failed close leaves only read-shared handles
		engineHold.Release()
		if plain := placedProblem(err, downloadVideoAgain); plain != "" {
			return nil, refuse(NoEngine, "%s", plain)
		}
		return nil, refuse(NoEngine, "the %s files: %v", e.Set.Name, err)
	}
	// cleanup is everything this launch holds; each step adds to it.
	cleanup := func() error { return errors.Join(engineHold.Release(), modelHold.Release()) }
	// sd-server opens each model file by the final path of the handle held
	// for it, every folder on which is held and no reparse point: no
	// junction retargeted after the proof can send it to other bytes.
	where := map[string]string{}
	for i, final := range modelHold.Paths() {
		where[e.Set.Files[i].Name] = final
	}
	launch := videoLaunch{port: port, base: "http://127.0.0.1:" + strconv.Itoa(port), sampled: videoSampled}
	if b.inherited {
		launch, err = e.inheritedLaunch(b, where)
		if err != nil {
			//unchecked: the refusal is the error returned; a failed close leaves only read-shared handles
			cleanup()
			return nil, err
		}
		held := cleanup
		cleanup = func() error { return errors.Join(launch.release(), held()) }
	}
	args, err := e.arguments(launch.port, launch.argument, where)
	if err != nil {
		//unchecked: the refusal is the error returned
		cleanup()
		return nil, refuse(Unavailable, "%v", err)
	}
	// Each line the engine writes is one record of this provider, the line
	// under output.private (KIT-P2, MODELHOST-V8).
	log := newEngineLog(e.logger, b.program)
	if e.beforeLaunch != nil && !b.inherited {
		e.beforeLaunch(port)
	}
	// The progress tap and the device-lost writer each read every engine
	// line (MODELHOST-G1).
	lostOutput, lost := engineOutput(nil, devicelost.SDServer, e.deviceLost)
	tap := &progressTap{next: lostOutput}
	var started *Process
	var client *http.Client
	if !b.inherited {
		// The client binds each loopback connection to this engine's process
		// tree. Its constructor validates the base before anything is spawned.
		client, err = enginehttp.NewClientWithVerifier(launch.base, func(server identity.Process) (bool, error) {
			if started == nil {
				return false, enginehttp.ErrEnginePeer
			}
			return started.verify(server)
		})
		if err != nil {
			cleanupErr := cleanup()
			return nil, refuse(Unavailable, "the engine client: %v", errors.Join(err, cleanupErr))
		}
	}
	e.logTransport(b, launch.sampled, why)
	if launch.env != "" {
		env = withTemp(env, launch.env)
	}
	// OA's build names its launcher by the handle the endpoint hands it
	// (KIT-PK4).
	env = append(env, launch.environment...)
	p, err := startOwnedProcess(ownedSpec{Program: b.program, Args: append(args, e.fixture...), Env: env, Output: tap, Log: log,
		MemoryLimit: e.memoryLimit(), Inherit: launch.inherit, Container: launch.container, DenyNetwork: b.inherited && launch.sampled == "",
		Engine: "sd-server", Model: e.Set.Name, Exited: e.exited})
	// Only the engine's job holds the listener from here (ruling 47's
	// addendum, point 1).
	handedErr := launch.handed()
	if err != nil {
		//unchecked: the start failure is the error returned
		cleanup()
		if launch.container != "" {
			return nil, refuse(EngineSandbox, "the engine's start in its sandbox: %v", err)
		}
		return nil, err
	}
	started = p
	if err := e.finishHandoff(p, handedErr, cleanup); err != nil {
		return p, err
	}
	if b.inherited {
		if client, err = enginehttp.NewInheritedClient(launch.dir.Socket, p.contains); err != nil {
			return p, refuse(Unavailable, "the engine client: %v", err)
		}
		p.endpoint = launch.dir
		if e.Set.Preset.OutputFormat == sdcpp.FormatWebM {
			p.videoFormat = oaVideoFormat
			recordEngine(e.logger, "video format", slog.String("engine", "sd-server"), slog.String("pin", b.pin.Release),
				slog.String("preset", sdcpp.FormatWebM), slog.String("served", oaVideoFormat), slog.String("reason", oaVideoFormatReason))
		}
	}
	if modelHold.Hashed() < len(placed) {
		startWarming(warmOrder(e.Set, where), p.exited, e.logger)
	}
	p.base = launch.base
	p.port = launch.port
	p.sampled = launch.sampled
	p.probe = videoReady(p.base)
	p.progress = tap
	p.client = client
	lost.Bind(p)
	return p, nil
}

// finishHandoff leaves ownership with the started occurrence through exit,
// including when closing the launcher's copy of the endpoint failed.
func (e VideoEngine) finishHandoff(p *Process, handedErr error, cleanup func() error) error {
	cleaned := make(chan struct{})
	p.cleaned = cleaned
	go func() {
		<-p.exited
		defer close(cleaned)
		p.cleanupErr = cleanup()
		p.reportCleanup(p.cleanupErr, e.report)
	}()
	if handedErr != nil {
		return refuse(Unavailable, "closing the launcher's copy of the endpoint: %v", handedErr)
	}
	return nil
}

// videoLaunch is how one launch is reached: the publisher's loopback port,
// or OA's inherited endpoint in its launch directory, with the sandbox it
// runs in.
type videoLaunch struct {
	port int
	base string
	// argument is OA's build's --listen-ip, oa-endpoint:<N>.
	argument string
	// environment names the launcher handle the endpoint hands over.
	environment []string
	dir         *enginelaunch.SocketDir
	endpoint    *enginelaunch.InheritedEndpoint
	inherit     []uintptr
	contained   *sandbox.Launch
	container   string
	// env is the engine's temporary folder when it runs contained: its
	// launch folder.
	env     string
	sampled string
}

// handed closes the launcher's copy of the endpoint, as soon as the engine's
// start returns (ruling 47's addendum, point 1).
func (l videoLaunch) handed() error {
	if l.endpoint == nil {
		return nil
	}
	return l.endpoint.Handed()
}

// release closes the endpoint, removes the launch directory and ends the
// sandbox's hold, once the engine's exit is confirmed (KIT-S3).
func (l videoLaunch) release() error {
	var err error
	if l.endpoint != nil {
		err = l.endpoint.Close()
	}
	if l.dir != nil {
		err = errors.Join(err, l.dir.Remove())
	}
	if l.contained != nil {
		l.contained.Close()
	}
	return err
}

// containedReads is what OA's build's sandbox grants read on: each model
// file the command line names, by the final path in where, the upscaler
// included, and no folder (ruling 2026-11-28, amendment "the upscaler
// folder"): OA's build takes the upscaler by file and lists no folder.
func containedReads(set VideoModelSet, where map[string]string) []string {
	reads := make([]string, 0, len(set.Files))
	for _, f := range set.Files {
		reads = append(reads, where[f.Name])
	}
	return reads
}

// inheritedLaunch prepares OA's build's launch: its sandbox, with read on
// each model file the command line names (containedReads), its launch directory, admitting that sandbox alone, and the
// inherited endpoint there (KIT-PK4). A launch the sandbox cannot hold runs
// without the deny, with the reason recorded and its sockets sampled
// (KIT-P7).
func (e VideoEngine) inheritedLaunch(b videoBuild, where map[string]string) (videoLaunch, error) {
	l := videoLaunch{base: "http://" + enginehttp.UnixHost}
	parent := e.Sockets
	if parent == "" {
		var err error
		if parent, err = enginelaunch.SocketRoot(); err != nil {
			return videoLaunch{}, refuse(Unavailable, "%v", err)
		}
	} else if !filepath.IsAbs(parent) {
		return videoLaunch{}, refuse(Unavailable, "the engine socket folder %s is not absolute", parent)
	}
	var containErr error
	if e.Sandboxed {
		l.contained, containErr = e.containVideo(b, containedReads(e.Set, where))
	}
	switch {
	case l.contained != nil:
		l.container = l.contained.SID
	case !e.Sandboxed:
		l.sampled = "this provider was started without the engine sandbox"
	case containErr != nil:
		l.sampled = "the engine sandbox could not hold this launch: " + containErr.Error()
	case !denyByStart():
		l.sampled = "this platform has no engine sandbox"
	}
	var err error
	if l.container != "" {
		l.dir, err = newSocketDirAdmitting(parent, l.container)
	} else {
		l.dir, err = newSocketDir(parent)
	}
	if err != nil {
		l.release()
		if errors.Is(err, enginelaunch.ErrSocketTransport) {
			return videoLaunch{}, refuse(EngineUnreachable, "the engine endpoint: %v", err)
		}
		return videoLaunch{}, refuse(Unavailable, "the engine endpoint: %v", err)
	}
	if l.container != "" {
		// A contained engine's temporary folder is its launch folder, which
		// admits this container alone and goes with the launch.
		l.env = l.dir.Dir
	}
	if l.endpoint, err = enginelaunch.NewInheritedEndpoint(l.dir); err != nil {
		return videoLaunch{}, refuse(EngineUnreachable, "%v", errors.Join(err, l.release()))
	}
	l.argument, l.inherit, l.environment = l.endpoint.Argument(), l.endpoint.Inherit(), l.endpoint.Environment()
	return l, nil
}

// oaVideoFormat is what OA's build writes for a WebM preset, and
// oaVideoFormatReason why: libwebp and libwebm are foreign modules compiled
// into a program OA signs and wait for the owner's word (ruling 2026-11-28,
// amendment "the contained engine's launcher", D's WebM). video@1 admits
// video/avi; an LTX set's sound rides in the AVI as the engine writes it.
const (
	oaVideoFormat       = sdcpp.FormatAVI
	oaVideoFormatReason = "OA's sd-server has no WebM writer until libwebp and libwebm have the owner's word"
)

// videoSampled is why the publisher's sd-server runs without the kernel's
// network deny: it serves loopback TCP, which an AppContainer's loopback
// isolation drops for the provider's own connect. OA's build serves an
// inherited endpoint and runs contained (ENGINE-E7, point D). Its sockets
// are sampled while it runs (KIT-P7).
const videoSampled = "the publisher's sd-server serves loopback TCP, which an AppContainer drops for the provider's connect; OA's build serves an inherited endpoint"

// logTransport records the build a launch runs, its binding and that
// binding's reason, why OA's build was not taken, and the network deny.
func (e *VideoEngine) logTransport(b videoBuild, sampled string, why error) {
	transport := []slog.Attr{slog.String("engine", "sd-server"), slog.String("pin", b.pin.Release),
		slog.String("binding", b.binding()), slog.String("reason", b.reason)}
	if !b.inherited && why != nil {
		transport = append(transport, slog.String("oa_build", why.Error()))
	}
	recordEngine(e.logger, "engine transport", transport...)
	if sampled != "" {
		recordEngine(e.logger, "engine network", slog.String("engine", "sd-server"), slog.String("deny", "sampled"), slog.String("reason", sampled))
	} else {
		recordEngine(e.logger, "engine network", slog.String("engine", "sd-server"), slog.String("deny", "kernel"))
	}
}

// videoReady is sd-server's readiness: GET /sdcpp/v1/capabilities answers
// 200 with vid_gen in supported_modes (video addendum condition 6). A model
// that loaded as an image model never becomes ready. A connect that can
// never succeed is enginehttp.ErrEngineUnreachable, as for the chat kind.
func videoReady(base string) func(context.Context, *http.Client) (bool, error) {
	return func(ctx context.Context, client *http.Client) (bool, error) {
		call, cancel := context.WithTimeout(ctx, 2*time.Second)
		defer cancel()
		request, err := http.NewRequestWithContext(call, http.MethodGet, base+"/sdcpp/v1/capabilities", nil)
		if err != nil {
			return false, nil
		}
		response, err := client.Do(request)
		if errors.Is(err, enginehttp.ErrEnginePeer) {
			return false, fmt.Errorf("%w: %v", errEnginePeer, err)
		}
		if err != nil {
			return false, unreachable(err)
		}
		defer response.Body.Close()
		if response.StatusCode != http.StatusOK {
			return false, nil
		}
		var capabilities struct {
			Modes []string `json:"supported_modes"`
		}
		if json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&capabilities) != nil {
			return false, nil
		}
		return slices.Contains(capabilities.Modes, "vid_gen"), nil
	}
}

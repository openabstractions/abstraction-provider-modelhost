package host

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	facade "github.com/openabstractions/abstraction-facade/go/abstraction/facade"
	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-resource/go/holder"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// DefaultIOIdle is identity's ipc_io_idle_ms: a write to an engine that
// moves no byte for this long marks the engine stuck.
const DefaultIOIdle = listen.DefaultIOIdle

// An IPCPackage is an engine package whose binding is oa-ipc (architect
// ruling 47, choices 14 and 16): its engine serves the contracts in serves
// over OA's frame protocol on the endpoint it inherits, oa-endpoint:<N>, and
// opens no port. Modelhost launches it from its manifest. A
// package whose binding is oa-engine serves the engine base and its types on
// the channel its launcher hands it, and modelhost serves each type's app
// contract.
type IPCPackage struct {
	Manifest *engine.EngineManifest
	// Pin is the build for this platform as an engine pin; its files are the
	// build's, by size and SHA-256.
	Pin EnginePin
	// BuildFolder is the build's folder name in the package, os-arch-backend.
	BuildFolder string
	// Source is the package folder, holding oa-engine.json and BuildFolder.
	Source string
}

// ipcKits are the kit bindings whose OA IPC receivers OA builds and this
// launcher starts as oa-ipc packages: OA's llama.cpp and stable-diffusion.cpp
// engines (design 3.2, stage E2). Their requests travel as the contracts'
// own frames, which the engine's generated dispatchers check.
var ipcKits = []engine.Kit{engine.KitLlamacpp, engine.KitSdcpp}

// OpenIPCPackage reads the package in dir for goos and goarch. A package
// whose binding is not oa-ipc, that names a kit this launcher does not start
// over OA IPC, without a build for the platform in its folder, or whose
// arguments use a placeholder this launcher cannot fill is refused. Of the
// platform's builds, the first the package folder carries is used, since a
// package carries the backends it was built for; with none present, the
// first is, and its install reports the missing files.
func OpenIPCPackage(dir, goos, goarch string) (*IPCPackage, error) {
	if !filepath.IsAbs(dir) {
		return nil, fmt.Errorf("the engine package folder %s is not absolute", dir)
	}
	m, err := ReadEnginePackage(dir)
	if err != nil {
		return nil, err
	}
	if m.Binding.Kind != engine.EngineBindingKindOAIPC && m.Binding.Kind != engine.EngineBindingKindOAEngine {
		return nil, fmt.Errorf("the engine package %s binds %s; this launcher starts oa-ipc and oa-engine packages", m.Name, m.Binding.Kind)
	}
	if m.Binding.Kit != nil && !slices.Contains(ipcKits, *m.Binding.Kit) {
		return nil, fmt.Errorf("the engine package %s names the %s kit binding, which this launcher does not start over OA IPC", m.Name, *m.Binding.Kit)
	}
	system, arch := packagePlatform(goos, goarch)
	chosen := -1
	for i, b := range m.Builds {
		if b.OS != system || b.Arch != arch {
			continue
		}
		if chosen < 0 {
			chosen = i
		}
		if info, err := os.Stat(filepath.Join(dir, buildFolder(b))); err == nil && info.IsDir() {
			chosen = i
			break
		}
	}
	if chosen < 0 {
		return nil, fmt.Errorf("the engine package %s has no build for %s/%s", m.Name, goos, goarch)
	}
	pin, err := buildPin(m, m.Builds[chosen])
	if err != nil {
		return nil, err
	}
	p := &IPCPackage{Manifest: m, Pin: pin, BuildFolder: buildFolder(m.Builds[chosen]), Source: dir}
	if err := p.checkArguments(); err != nil {
		return nil, err
	}
	if p.Pin.Archive != "" {
		return nil, fmt.Errorf("the engine package %s names a publisher's archive; an oa-ipc package installs from its own folder", m.Name)
	}
	return p, nil
}

// buildFolder is a build's folder in its package, os-arch-backend.
func buildFolder(b engine.EngineBuild) string { return b.OS + "-" + b.Arch + "-" + b.Backend.String() }

// Name is the package's name.
func (p *IPCPackage) Name() string { return p.Manifest.Name }

// OnChannel reports whether the package's engine serves the engine base on
// the channel its launcher hands it (binding oa-engine).
func (p *IPCPackage) OnChannel() bool {
	return p.Manifest.Binding.Kind == engine.EngineBindingKindOAEngine
}

// appContracts are the app contracts modelhost serves for each engine type.
var appContracts = map[string][]string{"abstraction.inference/chat-engine@1": {"abstraction.inference/chat@3", "abstraction.inference/chat@4"}}

// Contracts are the contracts callers reach through the package: serves of
// an oa-ipc package, and each engine type's app contract of an oa-engine
// package.
func (p *IPCPackage) Contracts() []string {
	if !p.OnChannel() {
		return p.Manifest.Serves
	}
	var out []string
	for _, contract := range p.Manifest.Serves {
		out = append(out, appContracts[contract]...)
	}
	return out
}

// part is the manifest's shape of role, or false.
func (p *IPCPackage) part(role string) (engine.PartShape, bool) {
	i := slices.IndexFunc(p.Manifest.Parts, func(s engine.PartShape) bool { return s.Role == role })
	if i < 0 {
		return engine.PartShape{}, false
	}
	return p.Manifest.Parts[i], true
}

// placeholders calls each for every placeholder of every argument group, in
// order, with the group's index.
func (p *IPCPackage) placeholders(each func(group int, word, name string) error) error {
	for g, group := range p.Manifest.Arguments {
		for _, word := range group.Words {
			rest := word
			for {
				open := strings.IndexByte(rest, '{')
				if open < 0 {
					break
				}
				end := strings.IndexByte(rest[open:], '}')
				if end < 0 {
					return fmt.Errorf("the engine package %s argument %q has an unclosed placeholder", p.Name(), word)
				}
				if err := each(g, word, rest[open+1:open+end]); err != nil {
					return err
				}
				rest = rest[open+end+1:]
			}
		}
	}
	return nil
}

// checkArguments refuses a placeholder this launcher cannot fill: it fills
// {endpoint}, {part:<role>} of a part the manifest declares, and
// {option:<name>} (design 3.3). An oa-engine package takes its channel and
// model from its launcher, and only {option:<name>}.
func (p *IPCPackage) checkArguments() error {
	return p.placeholders(func(_ int, word, name string) error {
		switch {
		case p.OnChannel() && !strings.HasPrefix(name, "option:"):
			return fmt.Errorf("the engine package %s argument %q uses {%s}; an oa-engine package takes its channel and model from its launcher", p.Name(), word, name)
		case name == "endpoint":
		case strings.HasPrefix(name, "part:"):
			if _, ok := p.part(strings.TrimPrefix(name, "part:")); !ok {
				return fmt.Errorf("the engine package %s argument %q names a part its manifest does not declare", p.Name(), word)
			}
		case strings.HasPrefix(name, "option:") && len(name) > len("option:"):
		default:
			return fmt.Errorf("the engine package %s argument %q uses {%s}, which this launcher does not fill", p.Name(), word, name)
		}
		return nil
	})
}

// RequiredParts are the roles of the parts the manifest requires.
func (p *IPCPackage) RequiredParts() []string {
	var roles []string
	for _, s := range p.Manifest.Parts {
		if s.Required {
			roles = append(roles, s.Role)
		}
	}
	return roles
}

// arguments expands the manifest's argument groups for one launch: {endpoint}
// is the inherited endpoint's argument, {part:<role>} the part's argument in
// parts, and {option:<name>} the value in options. A group naming an absent
// optional part or an absent option is dropped; an absent required part is
// refused.
func (p *IPCPackage) arguments(endpoint string, parts, options map[string]string) ([]string, error) {
	drop := map[int]bool{}
	err := p.placeholders(func(group int, _, name string) error {
		switch {
		case strings.HasPrefix(name, "part:"):
			role := strings.TrimPrefix(name, "part:")
			if _, ok := parts[role]; ok {
				return nil
			}
			if s, _ := p.part(role); s.Required {
				return refuse(NoEngine, "the engine package %s needs its %s part", p.Name(), role)
			}
			drop[group] = true
		case strings.HasPrefix(name, "option:"):
			if _, ok := options[strings.TrimPrefix(name, "option:")]; !ok {
				drop[group] = true
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	pairs := []string{"{endpoint}", endpoint}
	for role, value := range parts {
		pairs = append(pairs, "{part:"+role+"}", value)
	}
	for name, value := range options {
		pairs = append(pairs, "{option:"+name+"}", value)
	}
	fill := strings.NewReplacer(pairs...)
	var out []string
	for g, group := range p.Manifest.Arguments {
		if drop[g] {
			continue
		}
		for _, word := range group.Words {
			out = append(out, fill.Replace(word))
		}
	}
	return out, nil
}

// InstallRoot is the folder of a provider state folder that this platform's
// build is installed in, packages/<name>/<release>/<build>.
// The installed program is Pin.Program under it.
func (p *IPCPackage) InstallRoot(state string) string {
	return filepath.Join(state, "packages", p.Name(), p.Pin.Release, p.BuildFolder)
}

// InstallRecord is the installed build's metadata record in a provider
// state folder.
func (p *IPCPackage) InstallRecord(state string) string {
	return filepath.Join(state, "package-records", p.Name()+"-"+p.Pin.Release+"-"+p.BuildFolder+".json")
}

// InstallTree is the package's build installed in OA's engine folder root,
// with its metadata record: the tree every launch proves and holds
// (INF-F1..F4).
func (p *IPCPackage) InstallTree(root, record string) programfiles.Tree {
	return programfiles.Tree{Name: p.Name() + " " + p.Pin.Release, Root: root, Manifest: p.Pin.Manifest(), Record: record}
}

// Install copies the build's files from the package into root, OA's engine
// folder for this package, and proves them there: each file against its pin,
// the folder made read-only to the account (programfiles Install). An
// installed tree that still proves is kept.
func (p *IPCPackage) Install(ctx context.Context, files *programfiles.Verifier, root, record string) (programfiles.Tree, error) {
	tree := p.InstallTree(root, record)
	if err := files.Check(ctx, tree); err == nil {
		return tree, nil
	}
	source := filepath.Join(p.Source, p.BuildFolder)
	if err := programfiles.Verify(ctx, p.Name(), source, p.Pin.Manifest()); err != nil {
		return programfiles.Tree{}, fmt.Errorf("the engine package %s does not match its pins: %w", p.Name(), err)
	}
	if err := os.MkdirAll(root, 0o700); err != nil {
		return programfiles.Tree{}, err
	}
	for _, f := range p.Pin.FolderFiles() {
		if err := copyPackageFile(filepath.Join(source, f.Path), filepath.Join(root, f.Path)); err != nil {
			return programfiles.Tree{}, fmt.Errorf("installing %s of the engine package %s: %w", f.Path, p.Name(), err)
		}
	}
	if err := files.Install(ctx, tree); err != nil {
		return programfiles.Tree{}, fmt.Errorf("the installed engine package %s: %w", p.Name(), err)
	}
	return tree, nil
}

func copyPackageFile(from, to string) error {
	in, err := os.Open(from)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := to + ".partial"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, to)
}

// IPCEngineOptions configure the launches of one installed oa-ipc package.
type IPCEngineOptions struct {
	Package *IPCPackage
	// Tree is the installed build; Files proves and holds it before each
	// start (INF-F1..F4).
	Tree  programfiles.Tree
	Files *programfiles.Verifier
	// Sockets is the folder each launch directory is made in; empty reads
	// enginelaunch.SocketRoot.
	Sockets string
	// Temp is the engine's private temporary folder, its TEMP and TMP.
	Temp   string
	Logger *slog.Logger
	// Ready bounds the engine's readiness; zero reads DefaultReady.
	Ready time.Duration
	// MemoryLimit is the engine job's per-process memory limit; zero sets
	// none.
	MemoryLimit uint64
	// Exited receives each launch's exit record.
	Exited func(engineproc.Exit)
	Report func(error)
	// Watch is how often a running engine's sockets are checked again; zero
	// checks at readiness only.
	Watch time.Duration
	// CallTimeout bounds one relayed call; zero reads 60 seconds.
	CallTimeout time.Duration
	// Parts are the model's parts by role, each launch's {part:<role>}
	// (design 3.4).
	Parts map[string]PartSource
	// Options fill the manifest's {option:<name>} placeholders: the model
	// set's preset, from the Catalog's recipe.
	Options map[string]string
	// Borrowing is model residency (loan@1). A part whose shape takes a
	// loan and whose source names a model is lent through it.
	Borrowing lend2.Lending
	// Set is a model set's manifest id. Its parts are borrowed with one loan
	// of that manifest; Parts give their files where the loan fails.
	Set string
	// Context is the provider's serving context; the chat turns of an
	// oa-engine package's launch end with it or with the launch.
	Context context.Context
	// IOIdle is how long a frame written to an oa-engine package may move
	// no byte before the engine counts as stuck and is stopped;
	// zero reads DefaultIOIdle.
	IOIdle time.Duration
	// Stored opens a stored message list or part text a relayed chat
	// request names (StoredContent); nil reads none.
	Stored func(context.Context, string) (io.ReadCloser, error)
	// gpuFamilies reads this computer's graphics families for the build's
	// targets; nil reads gpufamily.Machine. Only tests set it.
	gpuFamilies func() ([]string, error)
}

// A PartSource is how one part of the model reaches the engine (design
// 3.4). Model is the residency manifest a part whose shape takes a mapping
// or device loan is borrowed by; Path is the part's file, the argument of a
// part whose shape takes path, and the argument a failed loan falls back
// to: the loan carries no authority (fail open, as Engine.borrow).
type PartSource struct {
	Model string
	Path  string
}

// An IPCEngine launches an installed oa-ipc package on an inherited endpoint
// and reaches the running launch through a client that binds the engine's
// server before every call (identity ID-T8, inherited clause). Start is the
// holder's component start.
type IPCEngine struct {
	opts     IPCEngineOptions
	mu       sync.Mutex
	starting bool
	running  *ipcLaunch
}

type ipcLaunch struct {
	holder.Owned
	process *engineproc.Process
	client  listen.FrameClient
	// chat serves chat@3 on an oa-engine launch's channel once its model
	// is loaded.
	chat *ChatService
	// loaded is an oa-engine launch whose engine has loaded its model.
	loaded   bool
	startErr error
	cleaned  chan struct{}
	// ended is set when a lender ends one of the launch's loans.
	ended    *loanEnded
	stopMu   sync.Mutex
	stopping *ipcStopAttempt
	stopBy   time.Time
}

type ipcStopAttempt struct {
	done      chan struct{}
	confirmed bool
}

// Stop confirms this process's exit and joins its cleanup within one stop
// budget. The holder keeps the lease if either remains unconfirmed.
func (l *ipcLaunch) Stop() bool {
	attempt, deadline := l.stopProcess(time.Now())
	if attempt != nil {
		if !waitEngineCleanup(attempt.done, deadline) || (!attempt.confirmed && l.Owned.Alive()) {
			return false
		}
	}
	return waitEngineCleanup(l.cleaned, deadline)
}

// stopProcess shares the deadline through native stop and launch cleanup.
// Only a settled native attempt allows a new observation after that bound.
func (l *ipcLaunch) stopProcess(now time.Time) (*ipcStopAttempt, time.Time) {
	l.stopMu.Lock()
	defer l.stopMu.Unlock()
	attempt := l.stopping
	if attempt != nil {
		select {
		case <-attempt.done:
		default:
			return attempt, l.stopBy
		}
	}
	if (attempt == nil || !attempt.confirmed) && l.Owned.Alive() {
		attempt = &ipcStopAttempt{done: make(chan struct{})}
		l.stopping = attempt
		l.stopBy = now.Add(stopWithin)
		go func() {
			attempt.confirmed = l.Owned.Stop()
			close(attempt.done)
		}()
	} else if !now.Before(l.stopBy) {
		// Confirmed stops and natural exits can only retry the cleanup wait.
		l.stopBy = now.Add(stopWithin)
	}
	return attempt, l.stopBy
}

// NewIPCEngine checks opts and returns the launcher.
func NewIPCEngine(opts IPCEngineOptions) (*IPCEngine, error) {
	if opts.Package == nil || opts.Files == nil || !filepath.IsAbs(opts.Tree.Root) || !filepath.IsAbs(opts.Temp) {
		return nil, errors.New("modelhost: an oa-ipc engine needs its package, verifier, installed tree and temporary folder")
	}
	if opts.Package.OnChannel() && opts.Context == nil {
		return nil, errors.New("modelhost: an oa-engine package needs the provider's serving context")
	}
	if opts.Ready <= 0 {
		opts.Ready = DefaultReady
	}
	if opts.IOIdle <= 0 {
		opts.IOIdle = DefaultIOIdle
	}
	if opts.CallTimeout <= 0 {
		opts.CallTimeout = 60 * time.Second
	}
	return &IPCEngine{opts: opts}, nil
}

// Client is the running launch's framed client, or false when no launch
// runs.
func (e *IPCEngine) Client() (listen.FrameClient, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.running == nil || e.running.startErr != nil || e.running.process.Gone() {
		return listen.FrameClient{}, false
	}
	return e.running.client, true
}

// Chat is the running oa-engine launch's chat@3 service, or false when no
// launch has loaded its model.
func (e *IPCEngine) Chat() (*ChatService, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.running == nil || e.running.startErr != nil || e.running.process.Gone() || e.running.chat == nil {
		return nil, false
	}
	return e.running.chat, true
}

// Process is the running launch's process, or nil.
func (e *IPCEngine) Process() *engineproc.Process {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.running == nil || e.running.startErr != nil || e.running.process.Gone() {
		return nil
	}
	return e.running.process
}

// LoanEnded loads the ended flag of the running launch's loans:
// memory only, never a wait on the lender.
func (e *IPCEngine) LoanEnded() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.running != nil && e.running.ended.Ended()
}

// ProofFailed reports whether the proof of a part the running launch read
// failed: its calls end failed, and the launch stops at once.
func (e *IPCEngine) ProofFailed() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.running != nil && e.running.ended.failedNow()
}

// LaunchEnded is the running launch's loan end: fired closes when a lender
// ends one of its loans, cleaned when the launch is gone, and current
// reports whether it is still the running launch. A launch with no loan
// answers ok false.
func (e *IPCEngine) LaunchEnded() (fired, cleaned <-chan struct{}, current func() bool, ok bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	launch := e.running
	if launch == nil || launch.ended == nil {
		return nil, nil, nil, false
	}
	return launch.ended.Fired(), launch.cleaned, func() bool {
		e.mu.Lock()
		defer e.mu.Unlock()
		return e.running == launch
	}, true
}

func (e *IPCEngine) report(err error) {
	if err != nil && e.opts.Report != nil {
		e.opts.Report(err)
	}
}

// Start proves and holds the installed tree, creates the launch directory
// and its inherited endpoint, starts the program in its job with that one
// handle, closes the launcher's copy, and returns the engine as the holder
// owns it: ready once endpoint@1 Describe states every served contract
// ready, with no TCP or UDP socket in its tree. ctx, the loading
// call's context, bounds proving the tree.
func (e *IPCEngine) Start(ctx context.Context) (holder.Owned, error) {
	e.mu.Lock()
	if e.running != nil && e.running.startErr != nil {
		err := e.running.startErr
		e.mu.Unlock()
		return nil, err
	}
	if e.starting || e.running != nil {
		e.mu.Unlock()
		return nil, refuse(Unavailable, "the previous engine package launch is still active")
	}
	e.starting = true
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		e.starting = false
		e.mu.Unlock()
	}()
	p := e.opts.Package
	if err := p.Pin.Fits(p.Name(), e.opts.gpuFamilies); err != nil {
		return nil, err
	}
	hold, err := e.opts.Files.Launch(ctx, e.opts.Tree)
	if err != nil {
		return nil, refuse(NoEngine, "the engine package %s's installed files: %v", p.Name(), err)
	}
	if p.OnChannel() {
		return e.startOnChannel(ctx, hold)
	}
	parent := e.opts.Sockets
	if parent == "" {
		if parent, err = enginelaunch.SocketRoot(); err != nil {
			hold.Release()
			return nil, refuse(Unavailable, "%v", err)
		}
	}
	dir, err := enginelaunch.NewSocketDir(parent)
	if err != nil {
		hold.Release()
		return nil, refuse(EngineUnreachable, "the engine endpoint: %v", err)
	}
	cleanup := func() error { return errors.Join(hold.Release(), dir.Remove()) }
	endpoint, err := enginelaunch.NewInheritedEndpoint(dir)
	if err != nil {
		e.report(cleanup())
		return nil, refuse(EngineUnreachable, "%v", err)
	}
	cleanup = func() error { return errors.Join(endpoint.Close(), hold.Release(), dir.Remove()) }
	parts, loans, err := e.lend(ctx, p)
	if err != nil {
		e.report(errors.Join(endpoint.Handed(), cleanup()))
		return nil, err
	}
	closeLoans := func(deliver bool) {
		for _, l := range loans {
			l.handOver(deliver)
			l.closeCopies()
		}
	}
	args, err := p.arguments(endpoint.Argument(), parts, e.opts.Options)
	if err != nil {
		closeLoans(false)
		e.report(errors.Join(endpoint.Handed(), cleanup()))
		return nil, err
	}
	inherit := endpoint.Inherit()
	for _, l := range loans {
		inherit = append(inherit, l.inherit...)
	}
	env, omitted, err := engineEnvironment(e.opts.Temp)
	if err != nil {
		e.report(errors.Join(endpoint.Handed(), cleanup()))
		return nil, refuse(Unavailable, "the engine environment: %v", err)
	}
	for _, diagnostic := range omitted {
		e.report(diagnostic)
	}
	program := filepath.Join(e.opts.Tree.Root, p.Pin.Program)
	recordEngine(e.opts.Logger, "engine launch", slog.String("engine", p.Name()), slog.String("release", p.Pin.Release),
		slog.String("binding", "oa-ipc"), slog.String("args.private", fmt.Sprintf("%q", args)))
	recordEngine(e.opts.Logger, "engine network", slog.String("engine", p.Name()), slog.String("deny", "sampled"), slog.String("reason", ipcSampled))
	// The engine names its launcher by the handle the endpoint hands it.
	process, err := engineproc.Start(engineproc.Spec{Program: program, Args: args, Env: sortedEnvironment(append(env, endpoint.Environment()...)),
		Log: newEngineLog(e.opts.Logger, program), MemoryLimit: e.opts.MemoryLimit, Inherit: inherit,
		Engine: p.Name(), Model: p.Name(), Provider: "modelhost", Exited: e.opts.Exited})
	// Only the engine's job holds the listener and the lent handles from
	// here (ruling 47's addendum, point 1; KIT-MB4): the engine reads each
	// loan's document, and its exit ends the loans.
	closeLoans(err == nil)
	handedErr := endpoint.Handed()
	if err != nil {
		e.report(errors.Join(handedErr, cleanup()))
		return nil, refuse(NoEngine, "the engine package %s did not start: %v", p.Name(), err)
	}
	owned := &engineproc.Owned{Name: p.Name(), Process: process}
	launch := &ipcLaunch{Owned: owned, process: process, cleaned: make(chan struct{}), ended: engineLoans(loans).ended}
	if handedErr != nil {
		launch.startErr = refuse(Unavailable, "closing the launcher's copy of the endpoint: %v", handedErr)
	} else {
		launch.client = enginelaunch.EndpointClient(dir.Socket, process.Contains(), e.opts.CallTimeout, 0)
		describe := listen.FrameClient{Endpoint: dir.Socket, Timeout: 2 * time.Second, Dialer: launch.client.Dialer}
		owned.ReadyWithin = e.opts.Ready
		owned.Probe = func(ctx context.Context) (bool, error) { return e.ready(ctx, describe) }
		owned.Sockets = func() error { return enginelaunch.CheckSocketOnly(nil, process.Contains()) }
		owned.SocketWord = EngineNetworkSocket
		owned.Watch = e.opts.Watch
		owned.Report = e.opts.Report
		owned.Sampled = ipcSampled
	}
	e.mu.Lock()
	e.running = launch
	e.mu.Unlock()
	go e.cleanLaunch(launch, process.Exited(), cleanup)
	e.report(handedErr)
	return launch, launch.startErr
}

func (e *IPCEngine) cleanLaunch(launch *ipcLaunch, exited <-chan struct{}, cleanup func() error) {
	<-exited
	err := cleanup()
	e.mu.Lock()
	if e.running == launch {
		e.running = nil
	}
	close(launch.cleaned)
	e.mu.Unlock()
	// A completed failure is reported once. A diagnostic may call back into
	// the holder, so publish completion before invoking it.
	e.report(err)
}

// lend is each part's argument for one launch, and the loans made for it.
// With a set, residency lends the set's manifest once and each part whose
// shape takes a mapping gets its own document of that loan, the entry of its
// role (SetEntryRole). Otherwise a part whose shape takes a mapping or device
// loan and whose source names a model is borrowed from residency. A part
// whose shape takes path, or whose loan fails with a path to fall back to,
// is its path. A failed loan is reported. On error nothing stays open.
func (e *IPCEngine) lend(ctx context.Context, p *IPCPackage) (map[string]string, []*engineLoan, error) {
	parts := map[string]string{}
	var loans []*engineLoan
	ended := newLoanEnded()
	fail := func(err error) (map[string]string, []*engineLoan, error) {
		for _, l := range loans {
			l.close()
		}
		return nil, nil, err
	}
	if e.opts.Set != "" {
		lent, err := e.lendSet(ctx, p, ended)
		if err != nil {
			e.report(fmt.Errorf("the engine package %s's set is read from its files: %w", p.Name(), err))
		}
		for role, l := range lent {
			loans = append(loans, l)
			parts[role] = l.argument
		}
	}
	for role, source := range e.opts.Parts {
		if _, ok := parts[role]; ok {
			continue
		}
		shape, ok := p.part(role)
		if !ok {
			return fail(refuse(NoEngine, "the engine package %s declares no %s part", p.Name(), role))
		}
		if accepts, devices := loanDeliveries(shape); source.Model != "" && e.opts.Borrowing != nil && len(accepts) > 0 {
			lender, _, stop := watchedLending(e.opts.Borrowing, ctx, 0, nil)
			l, err := borrowPart(lender, source.Model, p.Name()+" "+role, accepts, devices, ended, e.report)
			if err == nil {
				stop()
				loans = append(loans, l)
				parts[role] = l.argument
				continue
			}
			stop()
			if source.Path == "" || errors.Is(err, errBorrowRefused) {
				return fail(refuse(NoEngine, "the engine package %s's %s part: %v", p.Name(), role, err))
			}
			e.report(fmt.Errorf("the engine package %s's %s part is read from its file: %w", p.Name(), role, err))
		}
		if source.Path == "" || !filepath.IsAbs(source.Path) {
			return fail(refuse(NoEngine, "the engine package %s's %s part has no absolute file", p.Name(), role))
		}
		parts[role] = source.Path
	}
	return parts, loans, nil
}

// lendSet borrows the set's manifest once and gives each of the package's
// mapping parts that the set lists its own document of the loan.
func (e *IPCEngine) lendSet(ctx context.Context, p *IPCPackage, ended *loanEnded) (map[string]*engineLoan, error) {
	if e.opts.Borrowing == nil {
		return nil, errors.New("model residency is not installed beside the model host")
	}
	var roles []string
	entries := map[string]string{}
	for role := range e.opts.Parts {
		shape, ok := p.part(role)
		if accepts, _ := loanDeliveries(shape); ok && len(accepts) > 0 {
			roles = append(roles, role)
		}
	}
	slices.Sort(roles)
	for _, role := range roles {
		entries[SetEntryRole(role)] = role
	}
	launch := p.Name()
	for len(launch) > 128 {
		_, size := utf8.DecodeLastRuneInString(launch)
		launch = launch[:len(launch)-size]
	}
	lender, _, stop := watchedLending(e.opts.Borrowing, ctx, 0, nil)
	defer stop()
	result, err := lender.Lend("", e.opts.Set, launch, []lend2.Delivery{lend2.DeliveryMapping}, nil, "")
	if err != nil {
		return nil, fmt.Errorf("borrow %s: %w", e.opts.Set, err)
	}
	if result.Outcome != lend2.LendOutcomeLent || result.Loan == nil {
		return nil, fmt.Errorf("borrow %s: %s: %s", e.opts.Set, result.Outcome, result.Detail)
	}
	var entryRoles []string
	for _, role := range roles {
		entryRoles = append(entryRoles, SetEntryRole(role))
	}
	byEntry, err := prepareLoanByRole(result.Loan, entryRoles)
	if err != nil {
		discardEnded(result)
		return nil, err
	}
	ended.watch(result, e.report)
	out := map[string]*engineLoan{}
	for entry, l := range byEntry {
		l.ended = ended
		out[entries[entry]] = l
	}
	return out, nil
}

// loanDeliveries are the loan@1 deliveries and device handles a part's shape
// takes, in the shape's order of preference; path takes none.
func loanDeliveries(shape engine.PartShape) ([]lend2.Delivery, []lend2.DeviceHandle) {
	var accepts []lend2.Delivery
	var devices []lend2.DeviceHandle
	for _, kind := range shape.Loans {
		switch kind {
		case engine.LoanKindMapping:
			accepts = append(accepts, lend2.DeliveryMapping)
		case engine.LoanKindDeviceVkNt:
			devices = append(devices, lend2.DeviceHandleVkNt)
		}
	}
	if len(devices) > 0 {
		// A promise is a device part still being filled: it comes before
		// device for a shape that waits on ready pipes.
		if slices.Contains(shape.Loans, engine.LoanKindPromise) {
			accepts = append(accepts, lend2.DeliveryPromise)
		}
		accepts = append(accepts, lend2.DeliveryDevice)
	}
	if !slices.Contains(accepts, lend2.DeliveryMapping) {
		// A device part travels beside the mapping the engine reads first.
		return nil, nil
	}
	return accepts, devices
}

// borrowPart borrows model from residency for launch and prepares its
// handles.
func borrowPart(b lend2.Lending, model, launch string, accepts []lend2.Delivery, devices []lend2.DeviceHandle, ended *loanEnded, log func(error)) (*engineLoan, error) {
	for len(launch) > 128 {
		_, size := utf8.DecodeLastRuneInString(launch)
		launch = launch[:len(launch)-size]
	}
	result, err := b.Lend("", model, launch, accepts, devices, "")
	if err != nil {
		return nil, fmt.Errorf("borrow %s: %w", model, err)
	}
	if result.Outcome == lend2.LendOutcomeNotPermitted || result.Outcome == lend2.LendOutcomeForbidden {
		return nil, fmt.Errorf("borrow %s: %s: %s: %w", model, result.Outcome, result.Detail, errBorrowRefused)
	}
	if result.Outcome != lend2.LendOutcomeLent || result.Loan == nil {
		return nil, fmt.Errorf("borrow %s: %s: %s", model, result.Outcome, result.Detail)
	}
	l, err := prepareLoan(result.Loan, "")
	if err != nil {
		discardEnded(result)
		return nil, err
	}
	ended.watch(result, log)
	l.ended = ended
	return l, nil
}

// errBorrowRefused is residency refusing this provider the model. The
// launch fails: the model's file is no way around that refusal.
var errBorrowRefused = errors.New("model residency refused the loan")

// LaunchAmount is the bytes one launch of p with parts leases: the
// manifest's base, plus its weight_byte cost times the size of each part's
// file. A part lent without a file to read adds nothing, and a cost that is
// not a decimal number counts as one.
func (p *IPCPackage) LaunchAmount(parts map[string]PartSource) int64 {
	var amount int64
	r := p.Manifest.Resources
	if r == nil {
		return 0
	}
	if r.Base != nil {
		amount = *r.Base
	}
	perByte := int64(1)
	if raw, ok := r.Costs["weight_byte"]; ok {
		if n, err := strconv.ParseInt(raw, 10, 64); err == nil && n >= 0 {
			perByte = n
		}
	}
	for _, source := range parts {
		if source.Path == "" {
			continue
		}
		if info, err := os.Stat(source.Path); err == nil && info.Mode().IsRegular() {
			amount += perByte * info.Size()
		}
	}
	return amount
}

// ipcSampled is why an oa-ipc package runs without the kernel's network
// deny: it has no engine sandbox yet, and the engine stage that adopts the
// package verifies its GPU path inside one first (ruling 49.3). Its
// sockets are sampled while it runs.
const ipcSampled = "an oa-ipc engine package has no engine sandbox until its engine stage verifies its GPU path inside one"

// ready asks the engine's endpoint@1 Describe whether every contract the
// package serves is ready. An engine not accepting yet reads not ready; a
// server that is not the engine's is engineproc.ErrPeer.
func (e *IPCEngine) ready(ctx context.Context, client listen.FrameClient) (bool, error) {
	d, err := facade.NewEndpointClient(client.WithContext(ctx)).Describe()
	if errors.Is(err, enginelaunch.ErrEndpoint) {
		return false, fmt.Errorf("%w: %v", engineproc.ErrPeer, err)
	}
	if err != nil || d.Outcome != facade.DescriptionOutcomeDescribed {
		return false, nil
	}
	for _, contract := range e.opts.Package.Manifest.Serves {
		i := slices.IndexFunc(d.Services, func(s facade.ServiceState) bool { return s.Contract == contract })
		if i < 0 || d.Services[i].Readiness != facade.ServiceReadinessReady {
			return false, nil
		}
	}
	return true, nil
}

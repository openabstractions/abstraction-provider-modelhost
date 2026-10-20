package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"
	resource "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	storageclient "github.com/openabstractions/abstraction-storage/go/client"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
)

// startingRuntime is the runtime that started this provider, as its
// launch names it.
var startingRuntime = providerhost.RuntimeServer

const packageUsage = `Usage: modelhostd serve-package --endpoint NAME --package DIR [options]

Serves one engine package whose binding is oa-ipc (provider kit KIT-PK4)
or oa-engine. An oa-engine package's engine takes its channel and its lent
weights from modelhostd, which serves chat@3 on its chat-engine@1.
The package folder holds oa-engine.json and one folder per build,
os-arch-backend. modelhostd installs this platform's build into its state
folder, proved against the manifest's pins and read-only to the account,
then serves the contracts the manifest lists on --endpoint for the
designated runtimes. A call starts the engine under a lease of the
manifest's device (memory for cpu, npu:0 for npu, card:0 for gpu) with its
endpoint as oa-endpoint:<N>, the only handle it inherits; the engine opens
no port.

A package served from a folder is a developer's build. Only the isolated
runtime "openabstractions engine check" starts serves one; every other
runtime refuses its declaration with engine-package:by-path (MODELHOST-P1).

  --endpoint NAME          this provider's endpoint
  --package DIR            the engine package folder (absolute)
  --runtime-program PATH   a designated runtime, repeatable
  --state DIR              this provider's state folder
  --resource NAME          the resource the engine leases
  --resource-endpoint E    the runtime's resource service
  --idle DURATION          stop the engine after this long unused; default
                           none: it stays until something needs its memory
  --wait DURATION          how long holders have to yield; default 1m
  --ready DURATION         the engine's readiness bound; default 3m
  --memory-limit BYTES     the engine job's per-process memory limit
  --part ROLE=PATH         the model's part file for {part:ROLE}, repeatable
  --lend ROLE=MODEL        lend ROLE from model residency's MODEL manifest,
                           repeatable; a failed loan falls back to --part
  --residency-endpoint E   model residency's loan@1 endpoint
  --residency-program P    model residency's program, the lender trusted
  --option NAME=VALUE      fills {option:NAME}, repeatable
`

const mediaPackageUsage = `Usage: modelhostd serve --media-package --endpoint NAME --model NAME [options]

Serves abstraction.inference/image@1 from the bundled picture package, OA's
sd-oa-engine build, installed in the state folder by 'modelhostd engine
install --media-package'. The installed build must prove against its record
and its pins; otherwise serve refuses. The options are serve-package's,
without --package, and --model names the picture model it serves. --set
names the set's manifest id: residency lends its parts with one loan, and
--part gives each part's file where that loan fails.
`

// packageContentLimit bounds one upload into this provider's content store.
const packageContentLimit = 16 << 20

// runServePackage serves one oa-ipc package: a developer's package folder,
// or with media the bundled picture package installed in the state folder.
func runServePackage(args []string, stdout, stderr io.Writer, getenv func(string) string, media bool) int {
	command, text := "serve-package", packageUsage
	if media {
		command, text = "serve --media-package", mediaPackageUsage
	}
	if wantsHelp(args) {
		if _, err := io.WriteString(stdout, text); err != nil {
			return 1
		}
		return 0
	}
	fs := flag.NewFlagSet(command, flag.ContinueOnError)
	fs.SetOutput(stderr)
	//unchecked: usage text on a help/error path
	fs.Usage = func() { fmt.Fprint(stderr, text) }
	endpoint := fs.String("endpoint", "", "")
	var dir, model *string
	setManifest := new(string)
	if media {
		model = fs.String("model", "", "")
		setManifest = fs.String("set", "", "")
	} else {
		dir = fs.String("package", "", "")
	}
	var runtimePrograms repeated
	fs.Var(&runtimePrograms, "runtime-program", "")
	stateDir := fs.String("state", "", "")
	resourceName := fs.String("resource", "", "")
	resourceEndpoint := fs.String("resource-endpoint", getenv("ABSTRACTION_RESOURCE_ENDPOINT"), "")
	idle := fs.Duration("idle", host.DefaultIdle, "")
	wait := fs.Duration("wait", host.DefaultWait, "")
	ready := fs.Duration("ready", host.DefaultReady, "")
	memoryLimit := fs.Uint64("memory-limit", 0, "")
	var partFiles, lent, optionValues repeated
	fs.Var(&partFiles, "part", "")
	fs.Var(&lent, "lend", "")
	fs.Var(&optionValues, "option", "")
	residencyEndpoint := fs.String("residency-endpoint", "", "")
	residencyProgram := fs.String("residency-program", "", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	fail := func(status int, format string, a ...any) int {
		//unchecked: CLI output; the exit status carries the outcome
		fmt.Fprintf(stderr, "modelhostd "+command+": "+format+"\n", a...)
		return status
	}
	switch {
	case fs.NArg() != 0:
		return fail(2, "unexpected arguments %q", fs.Args())
	case media && (*endpoint == "" || *model == ""):
		return fail(2, "--endpoint and --model are required")
	case !media && (*endpoint == "" || *dir == ""):
		return fail(2, "--endpoint and --package are required")
	}
	address, err := serveEndpoint(*endpoint)
	if err != nil {
		return fail(2, "%v", err)
	}
	programs, err := trustedRuntimePrograms(runtimePrograms)
	if err != nil {
		return fail(2, "%v", err)
	}
	leaseEndpoint := *resourceEndpoint
	if leaseEndpoint == "" {
		leaseEndpoint, err = runtimeEndpoint(getenv, "ABSTRACTION_RESOURCE_ENDPOINT", "resource-table-v1")
		if err != nil {
			return fail(1, "resource endpoint: %v", err)
		}
	}
	var pkg *host.IPCPackage
	if media {
		pkg, err = host.MediaPackage(runtime.GOOS, runtime.GOARCH)
	} else {
		pkg, err = host.OpenIPCPackage(*dir, runtime.GOOS, runtime.GOARCH)
	}
	if err != nil {
		return fail(2, "%v", err)
	}
	parts := map[string]host.PartSource{}
	for _, v := range partFiles {
		role, file, ok := strings.Cut(v, "=")
		if !ok || role == "" || !filepath.IsAbs(file) {
			return fail(2, "--part %q is not ROLE=ABSOLUTE-PATH", v)
		}
		source := parts[role]
		source.Path = filepath.Clean(file)
		parts[role] = source
	}
	for _, v := range lent {
		role, model, ok := strings.Cut(v, "=")
		if !ok || role == "" || model == "" {
			return fail(2, "--lend %q is not ROLE=MODEL", v)
		}
		source := parts[role]
		source.Model = model
		parts[role] = source
	}
	options := map[string]string{}
	for _, v := range optionValues {
		name, value, ok := strings.Cut(v, "=")
		if !ok || name == "" {
			return fail(2, "--option %q is not NAME=VALUE", v)
		}
		options[name] = value
	}
	for _, role := range pkg.RequiredParts() {
		if _, ok := parts[role]; !ok {
			return fail(2, "the engine package %s needs its %s part: give --part or --lend", pkg.Name(), role)
		}
	}
	var borrowing lend2.Lending
	switch {
	case *setManifest != "" && *residencyEndpoint == "" && *residencyProgram == "":
		// The installed model residency beside this program lends the set.
		if borrowing, err = residencyBorrowing(residencyName); err != nil {
			return fail(1, "model residency: %v", err)
		}
	case len(lent) > 0 || *setManifest != "":
		if *residencyEndpoint == "" || *residencyProgram == "" {
			return fail(2, "--lend and --set need --residency-endpoint and --residency-program")
		}
		if borrowing, err = host.ResidencyBorrowing(*residencyEndpoint, *residencyProgram, 30*time.Second); err != nil {
			return fail(1, "model residency: %v", err)
		}
	}
	amount := pkg.LaunchAmount(parts)
	if amount <= 0 {
		return fail(2, "the engine package %s states no positive amount to lease: give resources.base or its parts' files", pkg.Name())
	}
	state, err := stateFolder(*stateDir)
	if err != nil {
		return fail(1, "state folder: %v", err)
	}
	// Stored chat text is read from the runtime's content store, verified as
	// the serving runtime.
	contentEndpoint, err := runtimeEndpoint(getenv, "ABSTRACTION_CONTENT_ENDPOINT", "storage-content-v1")
	if err != nil {
		return fail(1, "content endpoint: %v", err)
	}
	stored := host.StoredContent(storageclient.NewWithTransport(listen.FrameClient{Endpoint: contentEndpoint, Server: providerhost.RuntimeServer(getenv)}))
	handler, closeDiagnostics := resolvedDiagnostics("modelhostd")
	defer closeDiagnostics()
	logger := slog.New(handler)
	report := func(err error) {
		//unchecked: diagnostics have no return path
		fmt.Fprintf(stderr, "modelhostd: %v\n", err)
	}

	// Leases come only from the runtime that started this provider, proved
	// as that process.
	var leaseServer *listen.ServerExpectation
	if starter := startingRuntime(getenv); starter == nil {
		return fail(1, "resource endpoint: the runtime that started this provider could not be verified")
	} else if leaseServer, err = (leaseRuntime{endpoint: leaseEndpoint, program: starter.Program, process: *starter.Process}).verify(false); err != nil {
		return fail(1, "resource endpoint: %v", err)
	}
	if *resourceName != "" && !scratchResource.MatchString(*resourceName) {
		return fail(2, "--resource %q is not a device resource: memory, card:N or npu:N", *resourceName)
	}

	// The build is installed in this provider's engine folder and proved
	// there; every start proves and holds it again (INF-F1..F4).
	files := programfiles.NewVerifier(programfiles.Options{})
	root, record := pkg.InstallRoot(state), pkg.InstallRecord(state)
	if err := os.MkdirAll(filepath.Dir(record), 0o700); err != nil {
		return fail(1, "%v", err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	var tree programfiles.Tree
	if media {
		tree, err = pkg.InstalledTree(ctx, files, state)
	} else {
		tree, err = pkg.Install(ctx, files, root, record)
	}
	if err != nil {
		return fail(1, "install: %v", err)
	}
	logger.Info("engine package installed", "engine", pkg.Name(), "release", pkg.Pin.Release, "build", pkg.BuildFolder, "folder", root, "program", pkg.Pin.Program)

	temp := filepath.Join(state, "package-temp", pkg.Name())
	if err := os.MkdirAll(temp, 0o700); err != nil {
		return fail(1, "%v", err)
	}
	launches, err := host.NewIPCEngine(host.IPCEngineOptions{Package: pkg, Tree: tree, Files: files, Temp: temp,
		Logger: logger, Ready: *ready, MemoryLimit: *memoryLimit, Exited: engineExitReport(stderr, logger),
		Report: report, Watch: 30 * time.Second, Parts: parts, Options: options, Borrowing: borrowing, Set: *setManifest, Context: ctx, Stored: stored})
	if err != nil {
		return fail(2, "%v", err)
	}
	content, err := providerhost.NewDesignatedContent("modelhost-package-content", filepath.Join(state, "package-content", pkg.Name()),
		filepath.Join(state, "package-content-"+pkg.Name()+".json"), programs, packageContentLimit)
	if err != nil {
		return fail(1, "%v", err)
	}
	defer content.Component.Close()
	relay := &service.IPCRelay{Package: pkg, Launcher: launches, Content: content, Runtimes: programs, OnError: report,
		Amount: amount}
	name := *resourceName
	if name == "" {
		name = packageResource(pkg.Manifest)
	}
	leases := resource.NewWithTransport(listen.FrameClient{Endpoint: leaseEndpoint, Server: leaseServer})
	needs := openSystemNeeds(name, report)
	defer needs.stop()
	h, err := holder.New(holder.Options{Leases: leases, Resource: name, Idle: needs.idle(*idle, report), Wait: *wait, KeepLoaded: true,
		InFlight: relay.InFlight, OnError: report, Label: func(string) string { return pkg.Name() },
		// Each new load reads the system's memory level.
		Admit: func(_ context.Context, name string) error { needs.beforeLoad(name); return nil },
		// A launch leases at least what it measured at its last load
		// (resource RES-L9): the stated amount covers its weights alone.
		Needs: host.NewPackageNeeds(state, pkg, parts, options, report)})
	if err != nil {
		return fail(2, "%v", err)
	}
	relay.Holder = h
	// A developer's package by path runs only on engine check's isolated
	// runtime, which alone declares one.
	if media {
		logger.Info("bundled picture package served", "engine", pkg.Name(), "model", *model)
	} else {
		logger.Info("engine package served by path for engine check", "engine", pkg.Name(), "publisher", pkg.Manifest.Publisher, "package", *dir)
	}
	if err := service.ListenIPCRelay(relay); err != nil {
		return fail(1, "%v", err)
	}
	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		h.Run(ctx)
	}()
	needsCtx, stopNeeds := context.WithCancel(ctx)
	needsDone := make(chan struct{})
	go func() { defer close(needsDone); needs.watch(needsCtx, h.YieldIdleWhile, h.YieldQuiet) }()
	defer func() { stopNeeds(); <-needsDone }()
	//unchecked: CLI output
	fmt.Fprintf(stdout, "modelhostd serving %v of the engine package %s on %s\n", pkg.Contracts(), pkg.Name(), address)
	serveErr := relay.Serve(ctx)
	if err := errors.Join(serveErr, stopPackageHolder(stop, holderDone, h, pkg.Name())); err != nil {
		return fail(1, "%v", err)
	}
	return 0
}

// stopPackageHolder gives Close and the background Run one shared bound. A
// delayed observer cannot postpone the attempt to stop the exact resident.
func stopPackageHolder(stop context.CancelFunc, runDone <-chan struct{}, h *holder.Holder, name string) error {
	timer := time.NewTimer(engineproc.StopWithin)
	defer timer.Stop()
	stop()
	closeDone := make(chan error, 1)
	go func() {
		h.Close()
		if lease, _ := h.Snapshot(name); lease != "" {
			closeDone <- fmt.Errorf("the engine package %s's lease is still held after shutdown", name)
			return
		}
		closeDone <- nil
	}()

	var closeErr error
	for runDone != nil || closeDone != nil {
		select {
		case <-runDone:
			runDone = nil
		case closeErr = <-closeDone:
			closeDone = nil
		case <-timer.C:
			return errors.Join(closeErr, fmt.Errorf("the engine package %s's holder shutdown was not confirmed within the stop budget", name))
		}
	}
	return closeErr
}

// packageResource is the resource a package's launch leases by its device:
// memory for a cpu engine, the first NPU for an npu engine and the first card
// for a gpu engine (RES-L9; facade FAC-R3).
func packageResource(m *engine.EngineManifest) string {
	if m.Resources != nil {
		switch m.Resources.Device {
		case engine.ProcessorCPU:
			return "memory"
		case engine.ProcessorNpu:
			return "npu:0"
		}
	}
	return host.DefaultResource
}

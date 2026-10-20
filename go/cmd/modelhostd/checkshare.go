package main

import (
	"bufio"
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
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/openabstractions/abstraction-facade/go/client"
	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	iwire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	inferenceclient "github.com/openabstractions/abstraction-inference/go/client"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-resource/go/holder"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
)

const checkShareUsage = `Usage: modelhostd check-share --runtime ENDPOINT --runtime-program PATH --runtime-pid PID --runtime-started TIME --package DIR --state DIR --resource NAME --amount BYTES --picture FILE [options]

The share case of "openabstractions engine check". modelhostd installs the
image engine package DIR in the state folder, leases AMOUNT bytes of
RESOURCE from the check's isolated runtime at ENDPOINT, verified as
the process PID created at TIME (RFC 3339) from PATH, run by this account,
and never the account's installed runtime. RESOURCE is a device: memory,
card:N or npu:N. modelhostd then starts the engine under that lease, draws one
picture and writes it to FILE. It then prints "drawn" and holds the lease
until its standard input closes.

  --runtime-generation N   the runtime process's pidversion, where the
                           system gives one in place of a creation time
  --part ROLE=PATH         the model's part file for {part:ROLE}, repeatable
  --option NAME=VALUE      fills {option:NAME}, repeatable

Exit status: 0 drawn, 1 the engine or the lease failed, 2 usage, 3 the case
could not run.
`

// checkShareIncomplete is the exit status of a share case that could not run.
const checkShareIncomplete = 3

// runCheckShare runs the engine check's share case as the second engine's
// host, against the isolated runtime that started the check.
func runCheckShare(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if wantsHelp(args) {
		if _, err := io.WriteString(stdout, checkShareUsage); err != nil {
			return 1
		}
		return 0
	}
	fs := flag.NewFlagSet("check-share", flag.ContinueOnError)
	fs.SetOutput(stderr)
	//unchecked: usage text on a help/error path
	fs.Usage = func() { fmt.Fprint(stderr, checkShareUsage) }
	endpoint := fs.String("runtime", "", "")
	runtimeProgram := fs.String("runtime-program", "", "")
	runtimePID := fs.Int("runtime-pid", 0, "")
	runtimeStarted := fs.String("runtime-started", "", "")
	runtimeGeneration := fs.Uint("runtime-generation", 0, "")
	dir := fs.String("package", "", "")
	stateDir := fs.String("state", "", "")
	resourceName := fs.String("resource", "", "")
	amountText := fs.String("amount", "", "")
	picturePath := fs.String("picture", "", "")
	var partFiles, optionValues repeated
	fs.Var(&partFiles, "part", "")
	fs.Var(&optionValues, "option", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	fail := func(status int, format string, a ...any) int {
		//unchecked: CLI output; the exit status carries the outcome
		fmt.Fprintf(stderr, "modelhostd check-share: "+format+"\n", a...)
		return status
	}
	amount, err := strconv.ParseInt(*amountText, 10, 64)
	var started time.Time
	var startedErr error
	if *runtimeStarted != "" {
		started, startedErr = time.Parse(time.RFC3339Nano, *runtimeStarted)
	}
	switch {
	case fs.NArg() != 0:
		return fail(2, "unexpected arguments %q", fs.Args())
	case *endpoint == "" || *dir == "" || *resourceName == "" || *picturePath == "":
		return fail(2, "--runtime, --package, --resource and --picture are required")
	case !filepath.IsAbs(*runtimeProgram) || !filepath.IsAbs(*stateDir) || !filepath.IsAbs(*picturePath):
		return fail(2, "--runtime-program, --state and --picture take absolute paths")
	case err != nil || amount <= 0:
		return fail(2, "--amount %q is not a positive number of bytes", *amountText)
	case *runtimePID <= 0 || startedErr != nil || started.IsZero() && *runtimeGeneration == 0:
		return fail(2, "--runtime-pid and --runtime-started (or --runtime-generation) name the runtime's process")
	case !scratchResource.MatchString(*resourceName):
		return fail(2, "--resource %q is not a device resource: memory, card:N or npu:N", *resourceName)
	}
	scratch := leaseRuntime{endpoint: *endpoint, program: *runtimeProgram,
		process: identity.Process{PID: *runtimePID, StartTime: started, Generation: uint32(*runtimeGeneration)}}
	expect, err := scratch.verify(true)
	if err != nil {
		return fail(checkShareIncomplete, "%v", err)
	}
	parts := map[string]host.PartSource{}
	for _, v := range partFiles {
		role, file, ok := strings.Cut(v, "=")
		if !ok || role == "" || !filepath.IsAbs(file) {
			return fail(2, "--part %q is not ROLE=ABSOLUTE-PATH", v)
		}
		parts[role] = host.PartSource{Path: filepath.Clean(file)}
	}
	options := map[string]string{}
	for _, v := range optionValues {
		name, value, ok := strings.Cut(v, "=")
		if !ok || name == "" {
			return fail(2, "--option %q is not NAME=VALUE", v)
		}
		options[name] = value
	}
	pkg, err := host.OpenIPCPackage(*dir, runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return fail(1, "the second package: %v", err)
	}
	if !slices.Contains(pkg.Manifest.Serves, imageWire) {
		return fail(checkShareIncomplete, "the second package %s serves no %s", pkg.Name(), imageWire)
	}
	for _, role := range pkg.RequiredParts() {
		if _, ok := parts[role]; !ok {
			return fail(checkShareIncomplete, "%s needs its %s part: give --share-part", pkg.Name(), role)
		}
	}
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
	defer stop()
	report := func(err error) {
		//unchecked: diagnostics have no return path
		fmt.Fprintf(stderr, "modelhostd check-share: %v\n", err)
	}
	logger := slog.New(slog.NewTextHandler(stderr, nil))
	files := programfiles.NewVerifier(programfiles.Options{})
	tree, err := pkg.Install(ctx, files, pkg.InstallRoot(*stateDir), pkg.InstallRecord(*stateDir))
	if err != nil {
		return fail(checkShareIncomplete, "the second package's engine: %v", err)
	}
	temp := filepath.Join(*stateDir, "temp")
	if err := os.MkdirAll(temp, 0o700); err != nil {
		return fail(checkShareIncomplete, "%v", err)
	}
	engine, err := host.NewIPCEngine(host.IPCEngineOptions{Package: pkg, Tree: tree, Files: files, Temp: temp,
		Logger: logger, Ready: host.DefaultReady, Report: report, Exited: engineproc.Report(logger, stderr, "engine check"),
		Watch: 30 * time.Second, Parts: parts, Options: options})
	if err != nil {
		return fail(checkShareIncomplete, "the second package's engine: %v", err)
	}
	machine := client.NewVerified(*endpoint, *expect)
	leases, err := machine.ResolveResourceLeases(ctx, client.Requirements{Scope: client.ScopeLocal})
	if err != nil {
		return fail(checkShareIncomplete, "the runtime's leases: %v", err)
	}
	h, err := holder.New(holder.Options{Leases: leases, Resource: *resourceName, Idle: time.Hour, Wait: time.Minute,
		OnError: report, Label: func(string) string { return pkg.Name() }})
	if err != nil {
		return fail(checkShareIncomplete, "the second engine's holder: %v", err)
	}
	runCtx, stopRun := context.WithCancel(ctx)
	ran := make(chan struct{})
	go func() {
		defer close(ran)
		h.Run(runCtx)
	}()
	defer func() {
		h.Unload(pkg.Name(), "share case done")
		stopRun()
		<-ran
		h.Close()
	}()
	err = h.Ensure(ctx, pkg.Name(), func() (holder.Component, error) {
		return holder.Component{Amount: amount, Start: engine.Start}, nil
	})
	if err != nil {
		return fail(1, "the second engine asked for %d bytes of %s: %v", amount, *resourceName, err)
	}
	picture, err := checkSharePicture(ctx, engine, pkg.Name())
	if err != nil {
		return fail(1, "the second engine's picture: %v", err)
	}
	if err := os.WriteFile(*picturePath, picture, 0o600); err != nil {
		return fail(checkShareIncomplete, "the picture: %v", err)
	}
	if _, err := fmt.Fprintf(stdout, "drawn %s\n", pkg.Name()); err != nil {
		return 1
	}
	// The lease stays held while the check measures the card after the
	// picture; the check closes standard input when it has.
	//unchecked: any end of standard input releases the lease
	_, _ = io.Copy(io.Discard, bufio.NewReader(stdin))
	return 0
}

// imageWire is the image contract the share case's second engine serves.
const imageWire = "abstraction.inference/image@1"

// checkSharePicture draws one picture on the engine over its own OA IPC
// connection and returns its bytes.
func checkSharePicture(ctx context.Context, engine *host.IPCEngine, model string) ([]byte, error) {
	connection, ok := engine.Client()
	if !ok {
		return nil, errors.New("the engine is not running")
	}
	results, reply, err := inferenceclient.NewImageWithTransport(connection).Generate(ctx, iwire.ImageRequest{Model: model,
		Mode: iwire.ImageModeGenerate, Prompt: "A red apple on a white table.", Size: "256x256", Count: 1,
		Guarantees: []iwire.RequestGuarantee{iwire.RequestGuaranteeLocalOnly}})
	if err != nil {
		return nil, fmt.Errorf("image@1: %w", err)
	}
	if reply.Outcome != iwire.ReplyOutcomeCompleted || len(results) != 1 {
		return nil, fmt.Errorf("%s with %d pictures: %s", reply.Outcome, len(results), reply.Reason)
	}
	var picture strings.Builder
	if err := service.ReadEngineMedia(ctx, connection, results[0].Delivery, &picture); err != nil {
		return nil, fmt.Errorf("content-reader@1: %w", err)
	}
	return []byte(picture.String()), nil
}

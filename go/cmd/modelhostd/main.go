// Command modelhostd is the model host: it loads one model file with the
// pinned llama.cpp release staged on this machine, holds its residency under a lease of
// abstraction.resource/leases@1, serves abstraction.inference/chat@1 on its own
// OA endpoint for as long as calls arrive, and gives the model and the lease
// back when something else needs its memory.
//
// It bundles no engine and downloads nothing.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/openabstractions/abstraction-facade/go-core/crashoutput"
	timestampwire "github.com/openabstractions/abstraction-job/go/rec"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	configclient "github.com/openabstractions/abstraction-config/go/client"
	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	registration "github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	modelservice "github.com/openabstractions/abstraction-model/go/service"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-provider-kit/go/modelpack"
	"github.com/openabstractions/abstraction-provider-kit/go/modelplace"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	resource "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
	router "github.com/openabstractions/abstraction-router/go"
	"github.com/openabstractions/abstraction-storage/go/digest"
	"github.com/openabstractions/abstraction-storage/go/layout"

	"github.com/openabstractions/abstraction-provider-kit/go/runtimeprog"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
)

const usage = `modelhostd loads one model file with the pinned llama.cpp release staged here,
holds its residency under a lease of abstraction.resource/leases@1, and serves
abstraction.inference/chat@1 on its own OA endpoint. One copy is loaded and
every caller the runtime forwards shares it. When another load or the system
needs its memory, and no call runs on it or waits for it, the engine saves its
conversations and stops, and the lease is released.

The daemon downloads nothing. --engine names the llama-server of the one
llama.cpp release this provider launches, staged by 'modelhostd engine install
--bundle' from the reduced ZIP in the OA package. The build ZIP lacks
the Microsoft Visual C++ runtime the engine needs, so --archive refuses it.
Before each start the engine folder is hashed against the pin and held
unchanged while the engine runs. Without --engine, when the path names no
file, and when the folder differs from the pin in any file, every call is
refused engine:none.

The pinned release on Windows x64 is OA's llama.cpp build b13171-oa.3, Vulkan:
  source   llama.cpp b13171, commit 88405c1afe4557e6e90e078650d94d61a3a568aa,
           with adopters/llamacpp/oa-native.patch
  archive  the build ZIP llama-b13171-oa.3-build-win-vulkan-x64.zip
  bundle   reduced ZIP with exactly the reviewed files of that build and
           3 app-local Microsoft Visual C++ runtime files; see
           modelhostd engine pin --json for its name, size and SHA-256
No other platform has a reviewed release; there every call is refused.

With --video-model it also serves abstraction.inference/video@1 with the
pinned stable-diffusion.cpp sd-server and one reviewed video model set
(research/security-reviews/stable-diffusion.cpp-master-843-462d675-video-addendum.md):
  archive  sd-master-462d675-bin-win-vulkan-x64.zip, 38865230 bytes
  SHA-256  b9248856707de2e125538ede8a7dc71a9d800bba67e469e60881dae2a5a1c0a2
  from     https://github.com/leejet/stable-diffusion.cpp/releases/download/master-843-462d675/
  models   fastwan2.2-ti2v-5b: FastWan2.2-TI2V-5B-q8_0.gguf,
           umt5-xxl-encoder-Q8_0.gguf, taew2_2.safetensors;
           hummingbird-xt-i2v: AMD's Hummingbird-XT i2v transformer where
           ASUS's AICreator store keeps it, with the same encoder and
           decoder, under the AMD Responsible AI Use Policy
           (research/security-reviews/hummingbird-xt-i2v-files.md);
           ltx-2.5: LTX-2.5 (video with sound), its Q8_0 transformer,
           Q8_0 Gemma 4 encoder, video and audio VAEs and x2 latent
           upscaler, under the LTX-2 Community License;
           each read where 'modelhostd models install' found it
sd-server has no authentication: while it runs, any local process that
finds its loopback port can use it (README "Video").

The OA PyTorch engine is its own provider, pytorchd; --video-kind torch,
--torch-python, --torch-source, --video-model-option, --image-model and
--kind torch are refused with its name.

Usage:
  modelhostd declare <serve options>
                  emit the typed registration document for these arguments;
                  reads no engine or model and starts no provider
  modelhostd serve --endpoint NAME --engine PATH --model NAME=STORE/OBJECT
                   [--model NAME=STORE/OBJECT]... [--resource-endpoint PATH]
                   [--model-content STORE/OBJECT=sha256:HEX:BYTES]...
                   [--resource NAME] [--residency NAME] [--key-wrap NAME] [--engine-arg ARG]... [--embeddings]
                   [--idle DURATION] [--wait DURATION]
                   [--ready DURATION] [--chat-memory-limit BYTES]
                   [--runtime-program PATH]
                   [--config FILE] [--home DIR] [--state DIR]
                   [--model-store DIR]
                   [--video-model SET --video-engine PATH
                    [--video-engine-arg ARG]... [--video-time-limit DURATION]
                    [--video-ready DURATION]
                    [--video-memory-limit BYTES]]
  modelhostd serve --media-package --endpoint NAME --model NAME [serve-package options]
                  serve image@1 from the bundled picture package installed
                  in the state folder
  modelhostd check-share --runtime ENDPOINT --package DIR [options]
                  the share case of "openabstractions engine check"
  modelhostd check-package --package DIR
                  open this platform's build of the package, as
                  serve-package would, before any runtime starts
  modelhostd engine pin --json
  modelhostd engine install --media-package --archive ZIP [--state DIR]
  modelhostd engine install [--kind KIND] (--archive ZIP | --bundle ZIP) [--dir DIR] [--state DIR]
  modelhostd engine check [--kind KIND] --engine PATH [--engine-arg ARG]... [--state DIR]
  modelhostd engine unlock [--kind KIND] [--dir DIR] [--state DIR]
  modelhostd models install --kind sdcpp [--set SET] [--from DIR]...
                   [--config FILE] [--home DIR] [--state DIR]
  modelhostd models check --kind sdcpp [--set SET] [--state DIR]
  modelhostd models protect [--models-root DIR] [--home DIR] [--state DIR]
                   [--job-store DIR] [--dry-run]
  modelhostd gpu list [--state DIR]
  modelhostd gpu clear (KEY | --all) [--state DIR]
  modelhostd help

Commands:
  serve           answer abstraction.inference/chat@1 (Start, Observe,
                  Cancel), and abstraction.inference/embed@1 with
                  --embeddings, on the identity-bound local endpoint NAME, for
                  the designated runtime program, until interrupted
  engine pin      print the versioned JSON pin for Setup and package derivation
  engine install  check the reduced OA package ZIP (--bundle; llama.cpp) or the
                  publisher ZIP (--archive; --kind sdcpp) against its own
                  pinned size and SHA-256, write
                  exactly the pinned files into DIR (restaging an earlier pin;
                  default <state>\engines\llama.cpp-<release> with --state,
                  else <account data>\OpenAbstractions\engines\llama.cpp-
                  <release>), make DIR read-only for this account and print
                  the llama-server path to pass as --engine
  engine check    prove PATH's folder against the pin as a call would;
                  exit 0 when serve would start it, 1 with the reason, and
                  2 when an --engine-arg is outside the reviewed list
  engine unlock   give DIR, an engine folder this provider recorded, back
                  to this account so it can be removed; without --dir, the
                  folder the engine record names, and nothing when no
                  record exists (uninstallers run it this way)
  models install  find each pinned file of SET in each --from folder, by its
                  name and known locators, then in every store the inventory
                  reads, and record where the first one whose size and
                  SHA-256 are the pin's lies; a candidate whose digest
                  differs, or behind a junction or link, is refused. No file
                  is copied or moved: sd-server reads each file where it
                  lies, held read-only while it runs. A file that this
                  account or the machine's administrators alone can change
                  (a --from folder) or the machine's alone (a store) is
                  hashed in full once and then proved by its record; any other at
                  every launch
  models check    prove the recorded files where they lie, as a video call
                  would
  models protect  make each recorded set folder under the models root (one
                  a places record in --state uses, or one named as a set)
                  owned by this account with a protected ACL of this
                  account, SYSTEM and Administrators that every file below
                  carries as inherited, replacing entries a move left on
                  them; run once for set folders made before OA protected
                  them. Every other folder under the root is listed and left
                  alone. A root that is a drive root, the home, a known
                  folder or behind a link is refused; a set folder holding a
                  link, or a file with another name outside the models root
                  and the job store, is refused unchanged. --dry-run reports
                  and writes nothing
  gpu list        print the requests paused after a graphics driver reset:
                  key, strikes, until when, and what they dispatch; a
                  damaged quarantine file is named with where it was moved
  gpu clear       let the request KEY (or every paused request with --all)
                  run again; a running serve reads the change at its next
                  check
  help            print this help (also -h, --help, or no arguments)

GPU faults: serve reads the Windows driver-reset and standby records
(WerKernel 1001 WATCHDOG, LiveKernelEvent 141/117, Display 4101, Kernel-Power
506/507) and each engine's own device-lost line. On a reset it stops every
engine it runs and releases their leases, fails the running request gpu:reset
and pauses an identical request (10 minutes, doubling; held after three until
cleared), and reloads only once the adapter is listed again. GPU work runs
with the display off. While a video runs it holds the wake lease. It
never changes the Windows TDR settings (resource CONTRACT.md RES-G7).

Options:
  Endpoint shortcuts use [a-z0-9-]+. Absolute paths and full named pipes are
  used verbatim. Other short spellings (dot, underscore, uppercase, spaces)
  are no longer shortcuts; use the runtime-assigned explicit endpoint path.
  --endpoint NAME          local endpoint name; the platform endpoint is
                           \\.\pipe\openabstractions-user-<SID>-NAME on Windows and a
                           socket in a per-account directory elsewhere
  --runtime-program P      absolute runtime executable permitted to call;
                           repeat to name both runtime forms on Windows;
                           default is the installed runtime beside this
                           provider (both forms on Windows)
  --engine PATH            serve, engine check: absolute path of the
                           llama-server that engine install staged
  --engine-arg ARG         one extra llama-server argument; repeatable. Only
                           the reviewed list passes: options that size, place
                           or schedule the model (--ctx-size, --n-gpu-layers,
                           --threads, --batch-size, --parallel, --flash-attn,
                           --cache-type-k/-v, --pooling, --device and the
                           like) and switches that turn a feature off. An
                           option that loads code, reads a named file, opens
                           a listener or reaches the network (--rpc, --lora,
                           --host, --path, -hf, --model-url, --tools and
                           every other) is refused by name. Under a card
                           lease the engine starts with --load-mode none and
                           its own --fit layer count, under a memory lease
                           with --n-gpu-layers 0; a given --n-gpu-layers or
                           --load-mode replaces that default
  --embeddings             start the engine with embeddings and publish
                           abstraction.inference/embed@1 beside chat@1
  --model NAME=STORE/OBJECT
                           one entry of the explicit allowlist: the name
                           callers ask for, and the object the storage
                           inventory names. Repeatable; nothing outside the
                           list is ever loaded
  --resource-endpoint PATH the platform endpoint abstraction.resource/leases@1
                           answers on, not a name: a pipe path on Windows and
                           a socket path elsewhere, which is what the runtime
                           serving it is listening on. This flag in the
                           declaration comes first; without it,
                           $ABSTRACTION_RESOURCE_ENDPOINT, which the runtime
                           that starts the provider sets to its own; without
                           that, the installed runtime's
  --resource NAME          the resource the residency is held on; default card:0
  --residency NAME         model residency's endpoint (residencyd beside this
                           program, normally residency). An engine OA built
                           borrows its model there and reads no model file;
                           without it, or when the borrow fails, the engine
                           reads the model file
  --key-wrap NAME          the credentials service that wraps the persisted
                           prompt cache's keys (normally credentials-v1, the
                           starting runtime's own); without it no prompt
                           cache is kept on disk
  --idle DURATION          unload a model nothing has asked for this long;
                           default none: a model stays until something
                           needs its memory
  --wait DURATION          how long holders have to yield for one load; default 1m
  --ready DURATION         how long a model has to load; default 3m
  --chat-memory-limit N    serve: optional Windows per-process job limit for
                           llama-server, in bytes; 0 leaves it unset
  --config FILE            the store configuration
                           abstraction-storage-over-local-stores reads, JSON;
                           default $INVENTORYD_CONFIG. serve takes it more
                           than once and reads every store each one names;
                           any --config replaces $INVENTORYD_CONFIG, which
                           is then not read
  --home DIR               read this directory as the user's home
  --state DIR              this provider's private state, where the engine
                           folder's metadata record lives; default
                           <account data>\OpenAbstractions\providers\modelhost.
                           Engine sockets live under %LOCALAPPDATA%\oa\s on
                           Windows, $XDG_RUNTIME_DIR/oa or /tmp/oa-<uid> on
                           Linux and $TMPDIR/oa on macOS, whatever --state is
  --model-store DIR        OA's model store, whose catalogue records each
                           pinned model the engine reads by path, so its
                           plain file stays; default the runtime's under
                           %LOCALAPPDATA%\openabstractions\runtime-v1\models;
                           an empty value records nothing
  --archive ZIP            engine install --kind sdcpp: the publisher's reviewed
                           archive; llama.cpp refuses it (it lacks the Visual
                           C++ runtime the engine needs; use --bundle)
  --bundle ZIP             engine install: OA's reviewed-files-only package ZIP
  --json                   engine pin: machine-readable pin (schema 1)
  --dir DIR                engine install, engine unlock: the engine folder
  --kind KIND              engine and models commands: llamacpp (the default
                           for engine) or sdcpp (the video engine and its
                           model set)
  --set SET                models: the reviewed video model set,
                           fastwan2.2-ti2v-5b (the default),
                           hummingbird-xt-i2v or ltx-2.5
  --from DIR               models install: a folder that may hold the set's
                           files, such as the one a person downloaded them to;
                           repeatable. A set folder under the models root
                           that holds a recorded file is protected as models
                           protect does after placing
  --models-root DIR        models: the folder OA keeps its model sets in, one
                           folder per set; default <home>\OA-models
  --job-store DIR          models: the runtime's job store, whose results may
                           share a file with a set folder; default
                           %LOCALAPPDATA%\openabstractions\runtime-v1\jobs.
                           An empty value is refused
  --dry-run                models protect: report each recorded set folder
                           and write nothing
  --video-model SET        serve: also serve abstraction.inference/video@1 for
                           the reviewed model set SET with sd-server; the
                           engine starts on the first video and stops an idle
                           time after the last
  --video-engine PATH      serve: absolute path of the sd-server.exe that
                           engine install --kind sdcpp staged
  --video-engine-arg ARG   serve: one extra sd-server option; repeatable. Only
                           --fa, --diffusion-fa, --diffusion-conv-direct,
                           --vae-conv-direct, --offload-to-cpu, --auto-fit,
                           --max-vram N, --backend DEVICE, -t N, --vae-tiling,
                           --temporal-tiling, --vae-tile-size WxH, -v and
                           --color pass; every option the review forbids is
                           refused by name
  --video-time-limit D     serve: how long one video may generate before its
                           engine is stopped; default 30m
  --video-ready D          serve: how long sd-server has to load the model
                           set; default 15m, a cold read of 11.5 GB
  --video-memory-limit N   serve: the engine job's per-process memory limit in
                           bytes; default 42949672960 (40 GiB, the measured
                           peak of the largest preset with a margin) on
                           Windows, and none elsewhere; 0 sets none

Rights: this provider's program needs abstraction.resource/hold on the
resource it holds; the runtime writes that rule for a declared native
inference provider. Applications never reach this endpoint: their calls travel
through the runtime, which binds the caller and decides its rules first.
`

func main() {
	// The runtime that launched this provider names a crash output file
	// and reads it after an exit (logging LOG-S18).
	//unchecked: crash capture is diagnostics; the provider runs without it
	_ = crashoutput.CrashOutputFromEnvironment()
	// The engine's memory is the resource service's to account for, and
	// unloading or cancelling is how it is freed: this host keeps its places
	// and admits no call by OS memory pressure.
	listen.IgnoreMemoryPressure()
	os.Exit(runContext(context.Background(), os.Args[1:], os.Stdout, os.Stderr, os.Getenv))
}

// runContext runs one modelhostd command under ctx, the program's root.
func runContext(ctx context.Context, args []string, stdout, stderr io.Writer, getenv func(string) string) int {
	if len(args) == 0 {
		if _, err := io.WriteString(stdout, usage); err != nil {
			return 1
		}
		return 0
	}
	switch args[0] {
	case "help", "-h", "--help", "-help":
		if _, err := io.WriteString(stdout, usage); err != nil {
			return 1
		}
		return 0
	case "serve":
		if rest, ok := mediaPackageArgs(args[1:]); ok {
			return runServePackage(rest, stdout, stderr, getenv, true)
		}
		return runServe(args[1:], stdout, stderr, getenv)
	case "declare":
		if rest, ok := mediaPackageArgs(args[1:]); ok {
			return runDeclareMedia(rest, stdout, stderr)
		}
		return runServeMode(args[1:], stdout, stderr, getenv, true, programfiles.RefuseElevated)
	case "serve-package":
		return runServePackage(args[1:], stdout, stderr, getenv, false)
	case "check-share":
		return runCheckShare(ctx, args[1:], os.Stdin, stdout, stderr)
	case "check-package":
		return runCheckPackage(args[1:], stdout, stderr)
	case "engine":
		return runEngine(args[1:], stdout, stderr, programfiles.RefuseElevated)
	case "models":
		return runModels(args[1:], stdout, stderr, getenv)
	case "gpu":
		return runGPU(args[1:], stdout, stderr)
	}
	//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
	fmt.Fprintf(stderr, "modelhostd: unknown command %q\n\n%s", args[0], usage)
	return 2
}

func wantsHelp(args []string) bool {
	for _, a := range args {
		if a == "-h" || a == "--help" || a == "-help" {
			return true
		}
	}
	return false
}

// repeated collects one option given more than once.
type repeated []string

func (r *repeated) String() string     { return strings.Join(*r, ",") }
func (r *repeated) Set(v string) error { *r = append(*r, v); return nil }

// parseModel reads one allowlist entry, NAME=STORE/OBJECT. The object is named
// the way the storage inventory names it and never by path.
func applyModelContents(models []host.Model, values []string) error {
	fit := modelservice.FitCatalog(context.Background(), modelwire.CatalogUseCode, modelservice.CatalogSources{
		Pool:   func(context.Context) (int64, error) { return 0, nil },
		Served: func(context.Context, string) ([]modelservice.ServedFamily, error) { return nil, nil },
	})
	seen := map[string]bool{}
	for _, value := range values {
		object, pin, ok := strings.Cut(value, "=")
		parts := strings.Split(pin, ":")
		if !ok || seen[object] || len(parts) != 3 || parts[0] != "sha256" {
			return fmt.Errorf("--model-content takes each STORE/OBJECT=sha256:hex:bytes once")
		}
		if !digest.Valid(parts[0] + ":" + parts[1]) {
			return fmt.Errorf("--model-content requires a canonical SHA-256 digest")
		}
		size, err := strconv.ParseInt(parts[2], 10, 64)
		if err != nil || size <= 0 || strconv.FormatInt(size, 10) != parts[2] {
			return fmt.Errorf("--model-content requires a positive canonical size")
		}
		matches := 0
		for _, entry := range fit.Entries {
			if entry.Digest == "sha256:"+parts[1] && entry.DownloadBytes == size {
				matches++
			}
		}
		if matches != 1 {
			return fmt.Errorf("--model-content digest and size do not name one reviewed catalogue entry")
		}
		bound := false
		for i := range models {
			if models[i].Store+"/"+models[i].Object == object {
				models[i].Content = &programfiles.File{Size: size, SHA256: parts[1]}
				bound = true
			}
		}
		if !bound {
			return fmt.Errorf("--model-content names no --model object")
		}
		seen[object] = true
	}
	return nil
}

// serveLeaseService preserves the holder's ordinary and no-yield reads.
type serveLeaseService interface {
	holder.Leases
	holder.FreeLeases
	Holders(string, bool) (resource.ResourceState, error)
}

// serveLeases records unsettled release calls, including a grant the holder
// could never attach to a resident. Only an applied Release on that grant
// clears its diagnostic.
type serveLeases struct {
	serveLeaseService
	mu       sync.Mutex
	failures map[string]error
}

var errServeReleaseUnconfirmed = errors.New("lease service did not confirm the release")

func (l *serveLeases) Release(id string) (resource.LeaseChange, error) {
	change, err := l.serveLeaseService.Release(id)
	l.mu.Lock()
	defer l.mu.Unlock()
	if err == nil && change.Applied {
		delete(l.failures, id)
	} else {
		if l.failures == nil {
			l.failures = make(map[string]error)
		}
		cause := err
		if cause == nil {
			// A non-applied response does not establish that this grant ended.
			cause = errServeReleaseUnconfirmed
		}
		l.failures[id] = cause
	}
	return change, err
}

func (l *serveLeases) unsettledReleases() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.failures) == 0 {
		return nil
	}
	var first string
	for id := range l.failures {
		if first == "" || id < first {
			first = id
		}
	}
	return fmt.Errorf("host shutdown unconfirmed: %d grant releases were not confirmed: %w", len(l.failures), l.failures[first])
}

// joinServeHost starts host cleanup as soon as shutdown is requested and
// waits for both the close and the background run within the same budget.
func joinServeHost(ctx context.Context, stop context.CancelFunc, runDone <-chan struct{}, closeHost func() error) error {
	stop()
	closeDone := make(chan error, 1)
	go func() { closeDone <- closeHost() }()
	var closeErr error
	for runDone != nil || closeDone != nil {
		select {
		case <-runDone:
			runDone = nil
		case closeErr = <-closeDone:
			closeDone = nil
		case <-ctx.Done():
			return errors.Join(closeErr, fmt.Errorf("host shutdown unconfirmed: %w", ctx.Err()))
		}
	}
	return closeErr
}

func parseModel(entry string) (host.Model, error) {
	name, object, ok := strings.Cut(entry, "=")
	if !ok || name == "" || object == "" {
		return host.Model{}, fmt.Errorf("--model takes NAME=STORE/OBJECT, not %q", entry)
	}
	store, id, ok := strings.Cut(object, "/")
	if !ok || store == "" || id == "" {
		return host.Model{}, fmt.Errorf("--model %q names no object as STORE/OBJECT", entry)
	}
	return host.Model{Name: name, Store: store, Object: id}, nil
}

func runServe(args []string, stdout, stderr io.Writer, getenv func(string) string) int {
	return runServeMode(args, stdout, stderr, getenv, false, programfiles.RefuseElevated)
}

func runServeMode(args []string, stdout, stderr io.Writer, getenv func(string) string, declare bool, refuseInstall func() error) int {
	// ctx is the host's lifetime, ended by an interrupt.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if wantsHelp(args) {
		if _, err := io.WriteString(stdout, usage); err != nil {
			return 1
		}
		return 0
	}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	//unchecked: usage text on a help/error path; a failed write to stderr has nothing further to report
	fs.Usage = func() { fmt.Fprint(stderr, usage) }
	endpoint := fs.String("endpoint", "", "")
	var runtimePrograms repeated
	fs.Var(&runtimePrograms, "runtime-program", "")
	engine := fs.String("engine", getenv("MODELHOST_ENGINE"), "")
	embeddings := fs.Bool("embeddings", false, "")
	resourceEndpoint := fs.String("resource-endpoint", getenv("ABSTRACTION_RESOURCE_ENDPOINT"), "")
	resourceName := fs.String("resource", host.DefaultResource, "")
	residencyName := fs.String("residency", "", "")
	keyWrapName := fs.String("key-wrap", "", "")
	idle := fs.Duration("idle", host.DefaultIdle, "")
	wait := fs.Duration("wait", host.DefaultWait, "")
	ready := fs.Duration("ready", host.DefaultReady, "")
	chatMemory := fs.Uint64("chat-memory-limit", 0, "")
	var configs repeated
	fs.Var(&configs, "config", "")
	home := fs.String("home", "", "")
	stateDir := fs.String("state", "", "")
	modelStore := fs.String("model-store", modelplace.DefaultModelStore(getenv), "")
	var models, modelContents, engineArgs, videoArgs repeated
	fs.Var(&models, "model", "")
	fs.Var(&modelContents, "model-content", "")
	fs.Var(&engineArgs, "engine-arg", "")
	videoModel := fs.String("video-model", "", "")
	videoEngine := fs.String("video-engine", getenv("MODELHOST_VIDEO_ENGINE"), "")
	fs.Var(&videoArgs, "video-engine-arg", "")
	videoTimeLimit := fs.Duration("video-time-limit", host.DefaultVideoTimeLimit, "")
	videoReady := fs.Duration("video-ready", host.DefaultVideoReady, "")
	videoMemory := videoMemoryFlag(fs)
	// The PyTorch engine's options are parsed only to refuse them by name
	// (movedTorch).
	videoKind := fs.String("video-kind", kindSdCpp, "")
	fs.String("torch-python", "", "")
	fs.String("torch-source", "", "")
	var videoOptions repeated
	fs.Var(&videoOptions, "video-model-option", "")
	fs.String("image-model", "", "")
	fs.Duration("image-time-limit", 0, "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	var torch []string
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "torch-python", "torch-source", "video-model-option", "image-model", "image-time-limit":
			torch = append(torch, "--"+f.Name)
		}
	})
	if *videoKind == kindTorch {
		torch = append([]string{"--video-kind torch"}, torch...)
	}
	if len(torch) > 0 {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %s refused: %s; run 'openabstractions models host' once and it moves this declaration's PyTorch sets to that provider\n",
			strings.Join(torch, ", "), movedTorch)
		return 2
	}
	if *videoKind != kindSdCpp {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: --video-kind is sdcpp, not %q\n", *videoKind)
		return 2
	}
	allowed := make([]host.Model, 0, len(models))
	for _, entry := range models {
		m, err := parseModel(entry)
		if err != nil {
			fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
			return 2
		}
		allowed = append(allowed, m)
	}
	if err := applyModelContents(allowed, modelContents); err != nil {
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	if declare {
		var declarationErr error
		declarationArgs := append([]string{}, args...)
		engineGiven := false
		fs.Visit(func(f *flag.Flag) { engineGiven = engineGiven || f.Name == "engine" })
		if !engineGiven && *engine != "" {
			declarationArgs = append(declarationArgs, "--engine", *engine)
		}
		if _, declarationErr = sdcpp.ParseArgs(videoArgs); declarationErr == nil {
			_, declarationErr = host.EngineArguments(engineArgs)
		}
		if declarationErr == nil {
			declarationErr = writeServeDeclaration(stdout, declarationArgs, *endpoint, *engine, *embeddings, *resourceName, models, *videoModel)
		}
		if declarationErr != nil {
			//unchecked: declaration failure is carried by the exit status
			fmt.Fprintf(stderr, "modelhostd declare: %v\n", declarationErr)
			return 2
		}
		return 0
	}
	if *endpoint == "" {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprint(stderr, "modelhostd serve: --endpoint is required\n\n"+usage)
		return 2
	}
	address, err := serveEndpoint(*endpoint)
	if err != nil {
		//unchecked: stderr failure cannot change this pre-provider refusal
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	if len(models) == 0 && *videoModel == "" {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprint(stderr, "modelhostd serve: at least one --model or --video-model is required\n\n"+usage)
		return 2
	}
	if _, err := sdcpp.ParseArgs(videoArgs); err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	if _, err := host.EngineArguments(engineArgs); err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	programs, err := trustedRuntimePrograms(runtimePrograms)
	if err != nil {
		//unchecked: failed stderr is only a lost diagnostic; exit status 2 still refuses to start the provider
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	leaseEndpoint := *resourceEndpoint
	if leaseEndpoint == "" {
		leaseEndpoint, err = runtimeEndpoint(getenv, "ABSTRACTION_RESOURCE_ENDPOINT", "resource-table-v1")
		if err != nil {
			//unchecked: the startup refusal is carried by the exit status
			fmt.Fprintf(stderr, "modelhostd serve: resource endpoint: %v\n", err)
			return 1
		}
	}
	if len(configs) == 0 {
		configs = repeated{getenv("INVENTORYD_CONFIG")}
	}
	cfg, err := host.LoadConfigs(configs)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: configuration: %v\n", err)
		return 2
	}
	env := host.Env{GOOS: runtime.GOOS, Getenv: getenv, Config: cfg, Home: *home}
	if env.Home == "" {
		env.Home = userHome(getenv)
	}
	if env.Home == "" {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprint(stderr, "modelhostd serve: no home directory; pass --home\n")
		return 2
	}

	report := func(err error) {
		//unchecked: callback has no return path; a failed diagnostic cannot turn a failed model action into success
		fmt.Fprintf(stderr, "modelhostd: %v\n", err)
	}
	state, err := providerhost.ResolveStateFolder(*stateDir, statePath, report)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	needs := openSystemNeeds(*resourceName, report)
	defer needs.stop()
	//unchecked: a platform with no pinned release leaves pin zero, and every call is refused engine:none
	pin, _ := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
	engineCheck := service.EngineCheck{Kind: service.EngineCheckKind, Copy: pin.Release, State: service.EngineUnverified,
		Reason: "engine:unobserved", Checked: timestampwire.FormatTimestamp(time.Now())}
	var engineCache string
	if len(allowed) > 0 && pin.Bundle.Name != "" {
		self, err := os.Executable()
		if err == nil {
			dir, cacheErr := layout.DefaultEngineDir("llama.cpp", pin.Release)
			if cacheErr == nil {
				engineCache = filepath.Dir(dir)
				var status int
				engineCheck, *engine, status = prepareServeStartup(context.Background(), pin, *engine, state, self, dir, programfiles.NewVerifier(programfiles.Options{}), stderr, refuseInstall)
				if status != 0 {
					return status
				}
			} else {
				err = cacheErr
			}
		}
		if err != nil {
			//unchecked: startup failure is reported by the exit status
			fmt.Fprintf(stderr, "modelhostd serve: prepare bundled engine: %v\n", err)
			return 1
		}
	}
	if err := os.MkdirAll(state, 0o700); err != nil {
		//unchecked: startup failure is reported by the exit status
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	if engineCache != "" {
		if err := layout.EnsureNoBackup(engineCache); err != nil {
			//unchecked: startup failure is reported by the exit status
			fmt.Fprintf(stderr, "modelhostd serve: prepare bundled engine: %v\n", err)
			return 1
		}
	}

	handler, closeDiagnostics := resolvedDiagnostics("modelhostd")
	defer closeDiagnostics()
	logger := slog.New(handler)
	removeEngineLogs(state, logger)
	// The runtime's own lease and config services are verified as the
	// serving runtime, so their observations park (IPC-A5).
	runtimeServer := startingRuntime(getenv)
	leaseServer := runtimeServer
	if leaseEndpoint != getenv("ABSTRACTION_RESOURCE_ENDPOINT") {
		// A lease endpoint other than the one the runtime handed over is
		// still served by the runtime that started this provider.
		if runtimeServer == nil {
			//unchecked: CLI output; the exit status carries the outcome
			fmt.Fprintln(stderr, "modelhostd serve: resource endpoint: the runtime that started this provider could not be verified")
			return 1
		}
		var err error
		if leaseServer, err = (leaseRuntime{endpoint: leaseEndpoint, program: runtimeServer.Program, process: *runtimeServer.Process}).verify(false); err != nil {
			//unchecked: CLI output; the exit status carries the outcome
			fmt.Fprintf(stderr, "modelhostd serve: resource endpoint: %v\n", err)
			return 1
		}
	}
	leases := resource.NewWithTransport(listen.FrameClient{Endpoint: leaseEndpoint, Server: leaseServer})
	hostLeases := &serveLeases{serveLeaseService: leases}
	gpu, err := newGPUGuard(state, leases, stderr, report, logger)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 1
	}
	// provider is assigned below, after model; Active closes over it so the
	// idle clock can ask the inference provider whether an operation for the
	// loaded model is still open, once calls start arriving (CONTRACT.md
	// MODELHOST-H6). keep only runs from model.Run, called well after provider is
	// assigned, so the nil check below never actually fires in this binary.
	var provider *inference.Provider
	// The model host reads and watches model_context as OA's own provider,
	// under its registration's config key (decision D, 2026-11-08).
	configEndpoint, configErr := runtimeEndpoint(getenv, "ABSTRACTION_CONFIG_ENDPOINT", "config-v1")
	var settings *configclient.Client
	var chooseContext func(context.Context, string) int64
	if configErr != nil {
		report(fmt.Errorf("config endpoint: model_context uses Automatic: %w", configErr))
	} else {
		configServer := runtimeServer
		if configEndpoint != getenv("ABSTRACTION_CONFIG_ENDPOINT") {
			configServer = nil
		}
		settings = configclient.NewWithTransport(listen.FrameClient{Endpoint: configEndpoint, Server: configServer})
		chooseContext = contextChoice(settings, report)
	}
	var video *host.VideoOptions
	// One content store serves this endpoint: the runtime stages chat input
	// images and video first frames in it, and reads video results from it
	// (CONTRACT.md MODELHOST-L12, MODELHOST-V9).
	content, err := providerhost.NewDesignatedContent("modelhost-content", filepath.Join(state, "content"),
		filepath.Join(state, "content-uploads.json"), programs, contentInputLimit)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 1
	}
	if *videoModel != "" {
		videoPin, _ := host.PinnedVideoEngine(runtime.GOOS, runtime.GOARCH)
		set, ok := host.ModelSetFor(router.ProfileVideo, *videoModel)
		if !ok {
			//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
			fmt.Fprintf(stderr, "modelhostd serve: no reviewed sdcpp video model set is named %q\n", *videoModel)
			return 2
		}
		video = &host.VideoOptions{Model: *videoModel, Store: content.Store, TimeLimit: *videoTimeLimit,
			Engine: host.VideoEngine{Program: *videoEngine, Pin: videoPin, Record: host.VideoEngineRecord(state, videoPin),
				Set: set, Places: host.VideoModelPlaces(state, set), ModelRecord: host.VideoModelRecord(state, set),
				Arguments: videoArgs, Ready: *videoReady, MemoryLimit: *videoMemory,
				// OA's build, when engine install staged it here, runs in its
				// launch set's AppContainer on an inherited endpoint; the
				// publisher's --video-engine is the fallback.
				OA: host.OAVideoBuild(state, runtime.GOOS, runtime.GOARCH), Sandboxed: true}}
	}
	lender, err := residencyBorrowing(*residencyName)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: --residency: %v\n", err)
		return 2
	}
	keyWrapper, err := credentialsKeyWrap(*keyWrapName, getenv, programs)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: --key-wrap: %v\n", err)
		return 2
	}
	promptCache := ""
	if keyWrapper != nil {
		promptCache = promptCacheDir(stderr)
	}
	model, err := host.New(host.Options{
		BeforeLoad:  needs.beforeLoad,
		KeyWrap:     keyWrapper,
		PromptCache: promptCache,
		Models:      allowed,
		Engine: host.Engine{Program: *engine, Pin: pin, Record: host.EngineRecord(state, pin),
			Arguments: engineArgs, Embeddings: *embeddings, Ready: *ready, MemoryLimit: *chatMemory, Borrowing: lender,
			// Each launch runs where the kernel denies it the network
			// (KIT-P7, MODELHOST-L7).
			Sandboxed: true},
		Source:   host.NewLocalStores(env),
		Leases:   hostLeases,
		GPU:      gpu,
		Resource: *resourceName,
		Idle:     needs.idle(*idle, report),
		Wait:     *wait,
		// Each curated model load reads this machine's memory pool and the
		// person's chosen context through the runtime's own services.
		Capacity:      machineCapacity(leases, *resourceName),
		ContextChoice: chooseContext,
		Active: func(name string) bool {
			if provider == nil {
				return false
			}
			return provider.ActiveForModel(name)
		},
		// A yield waits only for requests in flight, never for a reply kept
		// for observation, and new requests wait behind it (resource RES-L3).
		InFlight: func(name string) int {
			if provider == nil {
				return 0
			}
			return provider.InFlightForModel(name)
		},
		OnError:      report,
		OnEngineExit: engineExitReport(stderr, logger),
		Video:        video,
		Packages:     modelPackages(ctx, *modelStore, logger),
	})
	if err != nil {
		//unchecked: the construction failure is reported below
		content.Component.Close()
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 2
	}
	shutdownOwned := false
	defer func() {
		if !shutdownOwned {
			model.Close()
		}
	}()
	// The engine hosts declare each model's facts, read from its files
	// before the router is built; a read still running after the bound
	// completes in the background and reaches Describe (MODELHOST-L12).
	factsCtx, factsDone := context.WithTimeout(context.Background(), factsReadBound)
	model.RefreshFacts(factsCtx)
	factsDone()

	// One engine host per allowlist name at its reserved address; embed only
	// with --embeddings (CONTRACT.md MODELHOST-H5).
	r := service.Routes(model, *embeddings)
	// Admit loads model's object after preflight and before execution; a load
	// that cannot happen is this provider's own refusal word (CONTRACT.md
	// MODELHOST-H2). Every engine request passes the media guard
	// (MODELHOST-L8).
	providerConfig := service.ProviderConfig(model, r, report)
	providerConfig.Record = cacheObservationRecord(logger)
	// Chat input images the runtime staged in the content store reach the
	// engine as image_url data (MODELHOST-L12).
	providerConfig.ResolveContent = content.ResolveContent
	provider, err = inference.New(providerConfig)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 1
	}
	defer provider.Close()

	served, err := service.Listen(provider, programs...)
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 1
	}
	served.ProducerChecks = service.EngineChecks(engineCheck)
	// Describe names the loaded models, which the runtime's router reads as
	// this host's residency (MODELHOST-H10).
	served.Residents = model.Residents
	served.ResidentContexts = model.LoadedContexts
	// Each resident's card, size, last use and unload time, which the
	// router reports as the host's residents (models ps).
	served.ResidentModels = model.ResidentModels
	// The chat@3 description states each model's capabilities, which the
	// runtime's router reads as the aliases' (MODELHOST-L12).
	served.ModelCapabilities = service.ModelCapabilities(model)
	// Every service states the binding and reason of the package each kind
	// launches on this machine, which the runtime shows on the engine
	// (architect ruling 2026-11-28 B, amendment).
	// The video kind states OA's sd-server or the publisher fallback, as
	// the host launches it.
	chatServed, videoServed := *engine != "", *videoModel != ""
	served.EngineBindings = func() []router.Engine {
		return host.LaunchedEngineBindings(chatServed, videoServed, model.VideoRunsOABuild())
	}
	// The content store the runtime stages chat images and first frames in,
	// and video@1, share this endpoint (CONTRACT.md MODELHOST-V9).
	served.Content = content.Component
	if *videoModel != "" {
		served.Video = model.VideoServer()
	}
	served.OnError = func(err error) {
		//unchecked: callback has no return path; a failed diagnostic cannot turn a failed call into success
		fmt.Fprintf(stderr, "modelhostd serve: call: %v\n", err)
	}
	done := make(chan struct{})
	go func() { defer close(done); model.Run(ctx) }()
	needsDone := make(chan struct{})
	go func() { defer close(needsDone); needs.watch(ctx, model.YieldToSystem, model.YieldQuietToSystem) }()
	defer func() { stop(); <-needsDone }()
	if settings != nil {
		contextDone := make(chan struct{})
		go func() { defer close(contextDone); watchModelContext(ctx, settings, model.ContextChanged, report) }()
		defer func() { stop(); <-contextDone }()
		if promptCache != "" {
			// The Faster replies settings and Clear apply live (ruling 14;
			// batch-2 ruling of 2026-12-05, item 3).
			apply := func(persist bool, max int64, clear string) error {
				return errors.Join(model.SetPromptCachePolicy(persist, max), model.ClearPromptCacheOnce(clear))
			}
			policyDone := make(chan struct{})
			go func() { defer close(policyDone); watchPromptPolicy(ctx, settings, apply, report) }()
			defer func() { stop(); <-policyDone }()
		}
	}
	gpuDone := make(chan struct{})
	go func() { defer close(gpuDone); gpu.Run(ctx) }()
	defer func() { stop(); <-gpuDone; gpu.Flush() }()
	bases := make([]string, 0, len(model.Models())+1)
	for _, name := range model.Models() {
		bases = append(bases, name+"@"+model.Base(name))
	}
	if *videoModel != "" {
		bases = append(bases, *videoModel+"@sd-server (video@1, started on demand)")
	}
	//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
	fmt.Fprintf(stdout, "modelhostd serving abstraction.inference/chat@1 on %s; engines at %s\n",
		address, strings.Join(bases, ", "))
	err = served.Serve(ctx)
	shutdownOwned = true
	shutdown, endShutdown := context.WithTimeout(context.Background(), engineproc.StopWithin)
	defer endShutdown()
	err = errors.Join(err, joinServeHost(shutdown, stop, done, func() error {
		model.Close()
		names := model.Models()
		if *videoModel != "" {
			names = append(names, *videoModel)
		}
		for _, name := range names {
			if model.Lease(name) != "" {
				return fmt.Errorf("host shutdown unconfirmed: lease for %s is still held", name)
			}
		}
		return nil
	}))
	err = errors.Join(err, hostLeases.unsettledReleases())
	if err != nil {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd serve: %v\n", err)
		return 1
	}
	return 0
}

// prepareServeStartup owns the preparation observation and its CLI exit policy.
// It runs before provider construction, listening or engine execution, and
// returns the program serve launches: the declared one, or the installed
// pin's in dir when the declaration names an earlier pin's folder
// (servedEngineProgram).
func prepareServeStartup(ctx context.Context, pin host.EnginePin, program, state, self, dir string, files *programfiles.Verifier, stderr io.Writer, refuseInstall func() error) (service.EngineCheck, string, int) {
	program, staged := servedEngineProgram(ctx, pin, program, state, self, dir, files, stderr, refuseInstall)
	check, err := prepareServeEngineObserved(ctx, pin, program, state, self, dir, files, stderr, refuseInstall)
	if err != nil {
		//unchecked: startup failure is reported by the exit status
		fmt.Fprintf(stderr, "modelhostd serve: prepare bundled engine: %v\n", err)
		return check, program, 1
	}
	if staged && check.State == service.EngineCurrent {
		check.State = service.EngineRepaired
	}
	return check, program, 0
}

// writeServeDeclaration reports configured producer facts through the same
// generated registration document accepted by the runtime. It reads no engine,
// model, configuration or installation state.
func writeServeDeclaration(out io.Writer, args []string, endpoint, engine string, embeddings bool, resource string, entries []string, video string) (err error) {
	defer func() {
		if value := recover(); value != nil {
			if refusal, ok := value.(*registration.Refusal); ok {
				err = refusal
				return
			}
			panic(value)
		}
	}()
	if endpoint == "" || len(entries) == 0 && video == "" {
		return fmt.Errorf("--endpoint and at least one --model or --video-model are required")
	}
	facet := registration.ProviderFacet{Name: declaration.ProviderName, Arguments: append([]string{"serve"}, args...), Endpoint: endpoint,
		Activation: registration.ActivationOnDemand, Resources: []string{resource}}
	var models []declaration.Model
	if len(entries) > 0 {
		// declaration.Build names model_context for a chat facet.
		facet.Services = append(facet.Services, inference.Contract, inference.PreloadContract)
		if embeddings {
			facet.Services = append(facet.Services, "abstraction.inference/embed@1")
		}
	}
	for _, entry := range entries {
		model, parseErr := parseModel(entry)
		if parseErr != nil {
			return parseErr
		}
		models = append(models, declaration.Model{Name: model.Name, Store: model.Store, Object: model.Object})
		facet.Models = append(facet.Models, registration.ScopedModel{Modality: "chat", Model: model.Name})
		if embeddings {
			facet.Models = append(facet.Models, registration.ScopedModel{Modality: "embed", Model: model.Name})
		}
	}
	if video != "" {
		facet.Services = append(facet.Services, "abstraction.inference/video@1")
		facet.Models = append(facet.Models, registration.ScopedModel{Modality: "video", Model: video})
	}
	program, err := os.Executable()
	if err != nil {
		return err
	}
	spec, err := declaration.Build(program, facet, engine, models)
	if err != nil {
		return err
	}
	encoded := registration.EncodeRegistrationSpec(&spec)
	n, err := out.Write(encoded)
	if err == nil && n != len(encoded) {
		err = io.ErrShortWrite
	}
	return err
}

func userHome(getenv func(string) string) string {
	if runtime.GOOS == "windows" {
		if h := getenv("USERPROFILE"); h != "" {
			return h
		}
	} else if h := getenv("HOME"); h != "" {
		return h
	}
	//unchecked: a failure just leaves h empty, which the caller already checks and reports as "no home directory"
	h, _ := os.UserHomeDir()
	return h
}

// trustedRuntimePrograms is fixed by this provider's installation, never by
// the process connecting to its endpoint (runtimeprog, KIT-E1).
func trustedRuntimePrograms(configured []string) ([]string, error) {
	return runtimeprog.Trusted(configured)
}

func runtimeProgramsAt(self string, configured []string) ([]string, error) {
	return runtimeprog.At(self, configured)
}

// stateFolder is this provider's private state: dir when it is given, or
// <account data>/OpenAbstractions/providers/modelhost (layout.AccountData). It is made when absent.
func stateFolder(dir string) (string, error) {
	return providerhost.PrepareStateFolder(dir, statePath, nil)
}

// statePath is the state folder stateFolder names, without making it.
func statePath(dir string) (string, error) {
	if dir == "" {
		providers, err := layout.DefaultProviderStateRoot()
		if err != nil {
			return "", fmt.Errorf("no state folder; pass --state: %w", err)
		}
		dir = filepath.Join(providers, "modelhost")
	}
	if !filepath.IsAbs(dir) {
		return "", fmt.Errorf("--state %s is not an absolute path", dir)
	}
	return filepath.Clean(dir), nil
}

// runEngine stages and releases the pinned engine folder (VISION 2026-10-01).
func runEngine(args []string, stdout, stderr io.Writer, refuseInstall func() error) int {
	// The one context of this engine command.
	ctx := context.Background()
	if len(args) == 0 || wantsHelp(args) || args[0] == "help" {
		if _, err := io.WriteString(stdout, usage); err != nil {
			return 1
		}
		return 0
	}
	fs := flag.NewFlagSet("engine "+args[0], flag.ContinueOnError)
	fs.SetOutput(stderr)
	//unchecked: usage text on a help/error path; a failed write to stderr has nothing further to report
	fs.Usage = func() { fmt.Fprint(stderr, usage) }
	archive := fs.String("archive", "", "")
	bundle := fs.String("bundle", "", "")
	jsonOutput := fs.Bool("json", false, "")
	dir := fs.String("dir", "", "")
	engine := fs.String("engine", "", "")
	stateDir := fs.String("state", "", "")
	kind := fs.String("kind", kindLlamaCpp, "")
	source := fs.String("source", "", "")
	setName := fs.String("set", "", "")
	media := fs.Bool("media-package", false, "")
	var engineArgs repeated
	fs.Var(&engineArgs, "engine-arg", "")
	if err := fs.Parse(args[1:]); err != nil {
		return 2
	}
	fail := func(code int, format string, a ...any) int {
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stderr, "modelhostd engine %s: %s\n", args[0], fmt.Sprintf(format, a...))
		return code
	}
	if fs.NArg() != 0 {
		return fail(2, "unexpected arguments %q", fs.Args())
	}
	if *media {
		if args[0] != "install" || *bundle != "" || *dir != "" || *engine != "" || len(engineArgs) > 0 {
			return fail(2, "--media-package belongs to engine install with --archive and --state alone")
		}
		return installMediaPackage(ctx, *archive, *stateDir, stdout, fail, refuseInstall)
	}
	if len(engineArgs) > 0 && args[0] != "check" {
		return fail(2, "--engine-arg belongs to engine check and serve")
	}
	if *bundle != "" && (args[0] != "install" || *kind != kindLlamaCpp) {
		return fail(2, "--bundle belongs to llama.cpp engine install")
	}
	if *jsonOutput && args[0] != "pin" {
		return fail(2, "--json belongs to engine pin")
	}
	if _, err := host.EngineArguments(engineArgs); err != nil {
		return fail(2, "%v", err)
	}
	if *kind == kindTorch {
		return fail(2, "%s; check its interpreter with pytorchd engine check", movedTorch)
	}
	if *source != "" || *setName != "" {
		return fail(2, "--source and --set belonged to the PyTorch engine; %s", movedTorch)
	}
	switch *kind {
	case kindLlamaCpp:
	case kindSdCpp:
		return runVideoEngine(args[0], *archive, *dir, *engine, *stateDir, engineArgs, stdout, fail, refuseInstall)
	default:
		return fail(2, "--kind is llamacpp or sdcpp, not %q", *kind)
	}
	switch args[0] {
	case "pin":
		if !*jsonOutput || *archive != "" || *bundle != "" || *dir != "" || *engine != "" || *stateDir != "" {
			return fail(2, "engine pin takes --json alone")
		}
		pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
		if !ok {
			return fail(1, "no reviewed llama.cpp release is pinned for %s/%s", runtime.GOOS, runtime.GOARCH)
		}
		if err := json.NewEncoder(stdout).Encode(pin.Info()); err != nil {
			return fail(1, "writing engine pin: %v", err)
		}
		return 0
	case "install":
		pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
		if !ok {
			return fail(1, "no reviewed llama.cpp release is pinned for %s/%s", runtime.GOOS, runtime.GOARCH)
		}
		if (*archive == "") == (*bundle == "") {
			return fail(2, "give one of --archive (publisher ZIP) or --bundle (reduced OA package ZIP)")
		}
		if *archive != "" && pin.CarriesRuntime() {
			return fail(1, "--archive cannot stage llama.cpp %s: the build ZIP lacks the %s the engine needs; give --bundle with the engine ZIP OpenAbstractions installs in tools\\engines", pin.Release, pin.Runtime.Name)
		}
		if err := refuseInstall(); err != nil {
			return fail(1, "%v", err)
		}
		state, err := stateFolder(*stateDir)
		if err != nil {
			return fail(2, "%v", err)
		}
		target := *dir
		switch {
		case target != "":
		case *stateDir != "":
			// A named state folder keeps its own engine, so an isolated
			// runtime's model host never shares the installed one's.
			target = filepath.Join(state, "engines", "llama.cpp-"+pin.Release)
		default:
			var err error
			target, err = layout.DefaultEngineDir("llama.cpp", pin.Release)
			if err != nil {
				return fail(2, "no default engine folder; pass --dir: %v", err)
			}
			if err := layout.EnsureNoBackup(filepath.Dir(target)); err != nil {
				return fail(2, "the engines folder: %v", err)
			}
		}
		input := *archive
		if *bundle != "" {
			input = *bundle
		}
		source, err := filepath.Abs(input)
		if err != nil {
			return fail(2, "%v", err)
		}
		target, err = filepath.Abs(target)
		if err != nil {
			return fail(2, "%v", err)
		}
		verifier := programfiles.NewVerifier(programfiles.Options{})
		var program string
		if *bundle != "" {
			program, err = host.InstallBundledEngine(ctx, verifier,
				pin, source, target, host.EngineRecord(state, pin))
		} else {
			program, err = host.InstallEngine(ctx, verifier,
				pin, source, target, host.EngineRecord(state, pin))
		}
		if err != nil {
			return fail(1, "%v", err)
		}
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stdout, "installed llama.cpp %s; pass --engine %s\n", pin.Release, program)
		return 0
	case "check":
		if *engine == "" || !filepath.IsAbs(*engine) {
			return fail(2, "--engine names the absolute llama-server path")
		}
		//unchecked: a platform with no pin leaves pin zero, which CheckEngine refuses by name
		pin, _ := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
		state, err := stateFolder(*stateDir)
		if err != nil {
			return fail(2, "%v", err)
		}
		if err := host.CheckEngine(ctx, *engine, host.EngineRecord(state, pin)); err != nil {
			return fail(1, "%v", err)
		}
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stdout, "%s is llama.cpp %s as pinned\n", *engine, pin.Release)
		return 0
	case "unlock":
		if *dir != "" && !filepath.IsAbs(*dir) {
			return fail(2, "--dir names the absolute engine folder")
		}
		//unchecked: a platform with no pin names a record no install wrote, which RecordedEngine refuses
		pin, _ := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
		state, err := statePath(*stateDir)
		if err != nil {
			return fail(2, "%v", err)
		}
		record := host.EngineRecord(state, pin)
		target := *dir
		if target == "" {
			// An uninstaller names no folder: the one the record names is
			// this provider's, and no record means nothing was installed.
			target, err = host.RecordedRoot(record)
			if errors.Is(err, os.ErrNotExist) {
				//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
				fmt.Fprintf(stdout, "no engine record at %s; nothing to unlock\n", record)
				return 0
			}
			if err != nil {
				return fail(1, "%v", err)
			}
		}
		// Only a folder this provider installed or proved is given back; any
		// other folder's ACL is not this command's to change.
		if err := host.RecordedEngine(record, target); err != nil {
			return fail(1, "%v", err)
		}
		// UnlockWithin also reaches the subfolders a killed unlock left
		// read-only, and a recorded folder already removed has nothing to
		// give back.
		if err := programfiles.UnlockWithin(target); err != nil {
			return fail(1, "%v", err)
		}
		//unchecked: CLI output; the process exit code, not a returned error, already reports the outcome
		fmt.Fprintf(stdout, "%s belongs to this account again; modelhost refuses it until it is installed again\n", target)
		return 0
	}
	return fail(2, "unknown command; see modelhostd help")
}

// residencyBorrowing is model residency on the endpoint name names, served by
// residencyd beside this program; nil for an empty name. An engine whose pin
// takes loans borrows its model there (KIT-MB7); a lender that does not
// answer leaves every launch on the model file.
func residencyBorrowing(name string) (lend2.Lending, error) {
	if name == "" {
		return nil, nil
	}
	address, err := serveEndpoint(name)
	if err != nil {
		return nil, err
	}
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	program := "residencyd"
	if runtime.GOOS == "windows" {
		program += ".exe"
	}
	return host.ResidencyBorrowing(address, filepath.Join(filepath.Dir(self), program), 2*time.Minute)
}

// runtimeEndpoint is the endpoint of one of the starting runtime's services:
// the value getenv reads for variable, which a runtime sets for each provider it starts (facade FAC-R8),
// else that service's installed endpoint for this account.
func runtimeEndpoint(getenv func(string) string, variable, service string) (string, error) {
	if endpoint := getenv(variable); endpoint != "" {
		return endpoint, nil
	}
	return bootstrap.InstalledEndpoint(service)
}

// serveEndpoint routes CLI input only; bootstrap owns account placement.
func serveEndpoint(value string) (string, error) {
	windowsDrive := len(value) >= 3 && ((value[0] >= 'A' && value[0] <= 'Z') || (value[0] >= 'a' && value[0] <= 'z')) && value[1] == ':' && (value[2] == '/' || value[2] == '\\')
	if filepath.IsAbs(value) || strings.HasPrefix(value, "/") || strings.HasPrefix(value, `\\`) || windowsDrive || listen.MessageEndpoint(value) {
		return value, nil
	}
	address, err := bootstrap.Endpoint(value)
	if err != nil {
		return "", fmt.Errorf("resolve short endpoint (names use [a-z0-9-]+; use an explicit absolute endpoint path for other names): %w", err)
	}
	return address, nil
}

// factsReadBound is how long start waits for the models' facts before the
// router is built.
const factsReadBound = 10 * time.Second

// modelPackages is OA's model store under dir, the runtime's (provider kit
// INF-MP17). The engines this provider launches read model files by path,
// and the store's catalogue records each pinned model they read, so its
// plain file stays and no package of it is built (INF-MP16). A store the
// runtime has not made yet, or one that cannot be opened, records nothing,
// with one log line.
func modelPackages(ctx context.Context, dir string, logger *slog.Logger) *modelpack.Loader {
	if dir == "" {
		logger.Info("model packages: no model store is named; path reads are not recorded")
		return nil
	}
	l, err := modelpack.OpenLoader(dir, modelpack.LoaderOptions{Context: ctx, Name: "modelhost", Profile: "modelhost",
		Logf: func(format string, args ...any) { logger.Info(fmt.Sprintf(format, args...)) }})
	if err != nil {
		logger.Info("model packages: path reads are not recorded", "error", err)
		return nil
	}
	return l
}

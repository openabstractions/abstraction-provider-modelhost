package reviewed

import (
	"bytes"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/enginebuild"
	router "github.com/openabstractions/abstraction-router/go"
)

// ManifestFile is the file an engine package carries its EngineManifest in
// (provider kit KIT-PK1).
const ManifestFile = "oa-engine.json"

// BundledPackages are the engine packages this provider installs with
// OpenAbstractions: the folder of each holds its oa-engine.json. They travel
// inside the signed provider program, so their manifests carry its signature.
//
// packages/llama.cpp-vulkan is OA's llama.cpp build b13171-oa.3, Windows x64
// Vulkan: upstream b13171 with adopters/llamacpp/oa-native.patch, built by
// adopters/llamacpp/build_native.py. The archive is that build's ZIP, named by
// size, SHA-256 and source commit; it has no download URL. The build's
// outputs are llama-server.exe, the libraries its import tables reach and the
// ggml CPU and Vulkan backends, with the llama.cpp licence; no RPC server, RPC
// client or command-line tool is built. The runtime adds Microsoft's
// redistributable files the imports name, app-locally, from the build
// toolchain's VC\Redist folder. The weights part takes a device:vk_nt loan,
// then a mapping, then the path (KIT-PK3). The profile's slot_state
// "target+draft" states that a saved slot carries the draft context's state
// in a <file>.draft sidecar. `build_native.py repin` writes this manifest from
// the build receipt.
//
// packages/stable-diffusion.cpp-vulkan is stable-diffusion.cpp
// master-843-462d675, Windows x64 Vulkan. The archive's size and SHA-256
// equal GitHub's asset digest
// (research/security-reviews/stable-diffusion.cpp-master-843-462d675.md); the
// 21 files are the archive's entries, all kept (base review condition 2,
// video addendum condition 1), recorded byte for byte from the reviewed
// archive.
//
// packages/stable-diffusion.cpp-oa-ipc-vulkan is OA's sd-oa-engine build
// master-843-462d675-oa.2, Windows x64 Vulkan: the same commit as oa.1,
// with the patch that adds sd_set_memory_file, built by
// adopters/sdcpp/build_native.py and packed by
// adopters/sdcpp/package/pack.py. It serves image@1 and video@1 over OA IPC
// and reads every model part as a loan (oa-loan:<N>) or its path. The
// archive is that build's ZIP, named by size, SHA-256 and source commit; it
// has no download URL.
//
//go:embed packages/*/oa-engine.json
var BundledPackages embed.FS

// Bundled package folders under packages/.
const (
	ChatPackage    = "llama.cpp-vulkan"
	VideoPackage   = "stable-diffusion.cpp-vulkan"
	OAVideoPackage = "stable-diffusion.cpp-oa-vulkan"
	OAMediaPackage = "stable-diffusion.cpp-oa-ipc-vulkan"
)

// Wire names of the capability contracts the bundled packages serve.
const (
	ChatContract  = "abstraction.inference/chat@1"
	VideoContract = "abstraction.inference/video@1"
)

// ReadEnginePackage reads and decodes the oa-engine.json in dir. A manifest
// above engine.MaxManifestBytes, one the generated reader refuses, or one
// whose binding reason does not follow its kind is refused.
func ReadEnginePackage(dir string) (*engine.EngineManifest, error) {
	f, err := os.Open(filepath.Join(dir, ManifestFile))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return decodeManifest(f, filepath.Join(dir, ManifestFile))
}

// OutputProfileKey is the engine profile key that states the output token
// limit of the models the engine serves (architect ruling 49.10).
const OutputProfileKey = "output"

// PackageOutput is the output token limit m's profile states under
// OutputProfileKey, 0 when it states none. A value other than a positive
// integer states none and writes one log line.
func PackageOutput(m *engine.EngineManifest) int64 {
	if m == nil {
		return 0
	}
	raw, ok := m.Profile[OutputProfileKey]
	if !ok {
		return 0
	}
	n, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || n <= 0 {
		slog.Warn("engine package profile output is not a positive integer; no output limit stated", "engine", m.Name, "value", raw)
		return 0
	}
	return n
}

// slotStateProfileKey is the engine profile key that states what a saved
// slot holds (EnginePin.SlotState).
const slotStateProfileKey = "slot_state"

// prefillShareProfileKey is the engine profile key whose value true states
// that the build takes --prefill-share (EnginePin.PrefillShare).
const prefillShareProfileKey = "prefill_share"

// lazyLoanProfileKey is the engine profile key that lists the builds, as
// "<os>-<arch>" words separated by spaces, that read a lazily read table
// from a lent model (EnginePin.LazyLoan). A build's ZIP can lag the
// package's version, so the key names builds and never the whole package.
const lazyLoanProfileKey = "lazy_loan"

// profileString is m's profile value under key as a string: a JSON string
// or the bare text. A missing key is "".
func profileString(m *engine.EngineManifest, key string) string {
	raw, ok := m.Profile[key]
	if !ok {
		return ""
	}
	var text string
	if json.Unmarshal([]byte(raw), &text) == nil {
		return text
	}
	return raw
}

// ChatOutput is the output token limit the bundled chat engine package's
// profile states, 0 when it states none.
func ChatOutput() int64 { return PackageOutput(BundledPackage()[ChatPackage]) }

// DecodeEnginePackage decodes oa-engine.json bytes as ReadEnginePackage
// does; name labels them in errors.
func DecodeEnginePackage(data []byte, name string) (*engine.EngineManifest, error) {
	return decodeManifest(bytes.NewReader(data), name)
}

func decodeManifest(r io.Reader, name string) (*engine.EngineManifest, error) {
	data, err := io.ReadAll(io.LimitReader(r, int64(engine.MaxManifestBytes)+1))
	if err != nil {
		return nil, fmt.Errorf("reading %s: %w", name, err)
	}
	if len(data) > int(engine.MaxManifestBytes) {
		return nil, fmt.Errorf("%s is larger than %d bytes", name, engine.MaxManifestBytes)
	}
	m, err := engine.Decode(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if err := bindingReasonFollowsKind(m.Binding); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return m, nil
}

// bindingReasonFollowsKind is KIT-PK1's rule on binding.reason, which the
// IDL cannot state between two fields: http-inherited, http-path and loopback
// carry a reason, and oa-ipc and oa-engine carry none. A mismatch is
// bad_value.
func bindingReasonFollowsKind(b engine.EngineBinding) error {
	plain := b.Kind == engine.EngineBindingKindOAIPC || b.Kind == engine.EngineBindingKindOAEngine
	switch {
	case plain && b.Reason != "":
		return fmt.Errorf("a %s binding takes no reason: %w", b.Kind, &engine.Refusal{Word: "bad_value"})
	case !plain && b.Reason == "":
		return fmt.Errorf("a %s binding needs its reason: %w", b.Kind, &engine.Refusal{Word: "bad_value"})
	}
	return nil
}

// LaunchedEngineBindings is the binding and reason of the package each kind
// launches on this machine, by the engine id modelhost's declaration names
// it with: llamacpp for chat when chat is served, and sdcpp for video when
// video is served. The endpoint description states them
// (service.Host.EngineBindings). The video kind launches OA's sd-server
// (http-inherited) when oaVideo is set, and otherwise the publisher's
// fallback (loopback), each with its package's reason (architect ruling
// 2026-11-28 D; Host.VideoRunsOABuild).
func LaunchedEngineBindings(chat, video, oaVideo bool) []router.Engine {
	var out []router.Engine
	add := func(id, name string) {
		b := BundledPackage()[name].Binding
		out = append(out, router.Engine{ID: id, Binding: b.Kind.String(), BindingReason: b.Reason})
	}
	if chat {
		add("llamacpp", ChatPackage)
	}
	switch {
	case video && oaVideo:
		add("sdcpp", OAVideoPackage)
	case video:
		add("sdcpp", VideoPackage)
	}
	return out
}

// PackageReason is a bundled package's binding reason (KIT-PK1).
func PackageReason(name string) string { return BundledPackage()[name].Binding.Reason }

// BundledPackage is one bundled package's manifest, decoded once.
var BundledPackage = sync.OnceValue(func() map[string]*engine.EngineManifest {
	out := map[string]*engine.EngineManifest{}
	for _, name := range []string{ChatPackage, VideoPackage, OAVideoPackage, OAMediaPackage} {
		file := path.Join("packages", name, ManifestFile)
		f, err := BundledPackages.Open(file)
		if err != nil {
			panic(fmt.Sprintf("the bundled engine package %s: %v", name, err))
		}
		m, err := decodeManifest(f, file)
		f.Close()
		if err != nil {
			panic(fmt.Sprintf("the bundled engine package %s: %v", name, err))
		}
		out[name] = m
	}
	return out
})

// PackagePin is the EnginePin of m's build for goos and goarch, or false
// when m has no build for that platform. A pin that cannot be enforced as
// written is the error.
//
// The manifest's version is the pin's release, and its build gives the
// program, the files, the app-local runtime, the archives, the excluded
// entries and the review. The pin takes loans when the package's weights
// part lists a loan kind ahead of path (KIT-PK3).
func PackagePin(m *engine.EngineManifest, goos, goarch string) (EnginePin, bool, error) {
	system, arch := PackagePlatform(goos, goarch)
	i := slices.IndexFunc(m.Builds, func(b engine.EngineBuild) bool { return b.OS == system && b.Arch == arch })
	if i < 0 {
		return EnginePin{}, false, nil
	}
	pin, err := BuildPin(m, m.Builds[i])
	if err != nil {
		return EnginePin{}, false, err
	}
	return pin, true, nil
}

// BuildPin is the EnginePin of m's build b.
func BuildPin(m *engine.EngineManifest, b engine.EngineBuild) (EnginePin, error) {
	pin := EnginePin{Release: m.Version, Program: b.Program, Files: pinFiles(b.Files), Excluded: b.Excluded, Review: b.Review,
		Targets: slices.Clone(b.Targets)}
	if a := b.Archive; a != nil {
		pin.Archive, pin.ArchiveURL, pin.ArchiveSize, pin.ArchiveSHA256, pin.SourceCommit = a.Name, a.URL, a.Size, a.SHA256, a.SourceCommit
	}
	if a := b.Bundle; a != nil {
		pin.Bundle = EngineBundle{Name: a.Name, Size: a.Size, SHA256: a.SHA256}
	}
	if r := b.Runtime; r != nil {
		pin.Runtime = EngineRuntime{Name: r.Name, Version: r.Version, Folder: r.Folder, Files: pinFiles(r.Files)}
	}
	for _, p := range m.Parts {
		if p.Role == "weights" && len(p.Loans) > 0 && p.Loans[0] != engine.LoanKindPath {
			pin.Loans = true
			pin.Promise = slices.Contains(p.Loans, engine.LoanKindPromise)
		}
	}
	pin.SlotState = profileString(m, slotStateProfileKey)
	pin.PrefillShare = profileString(m, prefillShareProfileKey) == "true"
	pin.LazyLoan = slices.Contains(strings.Fields(profileString(m, lazyLoanProfileKey)), b.OS+"-"+b.Arch)
	if err := pin.Valid(); err != nil {
		return EnginePin{}, fmt.Errorf("the engine package %s: %w", m.Name, err)
	}
	return pin, nil
}

// PackagePlatform spells Go's platform as a manifest's build names it.
func PackagePlatform(goos, goarch string) (string, string) {
	if goos == "darwin" {
		goos = "macos"
	}
	if goarch == "amd64" {
		goarch = "x64"
	}
	return goos, goarch
}

func pinFiles(files []engine.PackageFile) []programfiles.File { return enginebuild.Files(files) }

// KitPin is the pin of m's build for goos and goarch when m is a package
// modelhost launches with kit and serves contract: its binding names kit
// with a kind this provider implements for it (KIT-PK2): http-path for
// llama.cpp, and http-inherited (OA's sd-server) or loopback (the
// publisher's) for stable-diffusion.cpp. An http-path or http-inherited
// build needs its review: the first engine binds its own socket path, and
// the second admits its launcher by process id without a key.
func KitPin(m *engine.EngineManifest, kit engine.Kit, contract, goos, goarch string) (EnginePin, bool, error) {
	if m.Binding.Kit == nil || *m.Binding.Kit != kit {
		return EnginePin{}, false, fmt.Errorf("the engine package %s does not name the %s kit binding", m.Name, kit)
	}
	kinds := []engine.EngineBindingKind{engine.EngineBindingKindHTTPPath}
	if kit == engine.KitSdcpp {
		kinds = []engine.EngineBindingKind{engine.EngineBindingKindHTTPInherited, engine.EngineBindingKindLoopback}
	}
	if !slices.Contains(kinds, m.Binding.Kind) {
		return EnginePin{}, false, fmt.Errorf("the engine package %s binds %s; this provider launches %s with %v", m.Name, m.Binding.Kind, kit, kinds)
	}
	if !slices.Contains(m.Serves, contract) {
		return EnginePin{}, false, fmt.Errorf("the engine package %s does not serve %s", m.Name, contract)
	}
	pin, ok, err := PackagePin(m, goos, goarch)
	if ok && m.Binding.Kind != engine.EngineBindingKindLoopback && pin.Review == "" {
		return EnginePin{}, false, fmt.Errorf("the engine package %s binds %s with a build no review names", m.Name, m.Binding.Kind)
	}
	return pin, ok, err
}

// bundledPin is the pin a bundled package holds for a platform.
func bundledPin(name string, kit engine.Kit, contract, goos, goarch string) (EnginePin, bool) {
	pin, ok, err := KitPin(BundledPackage()[name], kit, contract, goos, goarch)
	if err != nil {
		panic(err)
	}
	return pin, ok
}

// MediaPin is the pin of the bundled oa-ipc picture package's build for goos
// and goarch.
func MediaPin(goos, goarch string) (EnginePin, error) {
	m := BundledPackage()[OAMediaPackage]
	pin, ok, err := PackagePin(m, goos, goarch)
	if err != nil {
		return EnginePin{}, err
	}
	if !ok {
		return EnginePin{}, fmt.Errorf("the engine package %s has no build for %s/%s", m.Name, goos, goarch)
	}
	return pin, nil
}

// DefaultResource is the device a model host leases when its options name none.
const DefaultResource = "card:0"

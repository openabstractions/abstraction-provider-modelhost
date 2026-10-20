package host

import (
	"archive/zip"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/gpufamily"
	"github.com/openabstractions/abstraction-storage/go/digest"

	identity "github.com/openabstractions/abstraction-identity"
)

// An EnginePin is the one llama.cpp release this provider launches: the
// build ZIP and OA's reduced package ZIP each by size and SHA-256,
// and every runtime file kept from them by size and SHA-256 (VISION 2026-10-01).
// The engine folder holds exactly Files;
// enginefiles refuses a missing, changed or extra file before each start
// (inference CONTRACT.md INF-F1..INF-F4).
type EnginePin struct {
	// Release is the engine release, for example "b13171-oa.1".
	Release string
	// Archive is the build ZIP's name, ArchiveURL where it is published (empty
	// for OA's build, which is never downloaded).
	Archive    string
	ArchiveURL string
	// ArchiveSize and ArchiveSHA256 are the build receipt's record of the ZIP.
	ArchiveSize   int64
	ArchiveSHA256 string
	// SourceCommit is the upstream release commit the build starts from.
	SourceCommit string
	// Bundle is OA's deterministic, reviewed-files-only ZIP derived from Archive.
	// Its member manifest is Files, never a second list of engine files.
	Bundle EngineBundle
	// Program is the file of Files that is started.
	Program string
	// Files are the archive entries the engine folder holds.
	Files []programfiles.File
	// Runtime is the Microsoft Visual C++ runtime the build links
	// to, deployed app-locally beside the engine: the folder holds Files and
	// Runtime.Files and nothing else. A clean Windows has no such runtime.
	Runtime EngineRuntime
	// Excluded are the archive entries the security review requires absent.
	Excluded []string
	// Review is the security review that recorded Files.
	Review string
	// Loans is true for OA's own build (adopters/llamacpp), which takes its
	// model as oa-loan:<N> (KIT-MB7). A build that reads paths has false.
	Loans bool
	// Promise is true for a build whose weights part lists the promise loan
	// kind: it waits on each promised part's ready pipe before it reads the
	// part, so its borrow accepts promise parts.
	Promise bool
	// SlotState is what a slot file this build saves holds, from the
	// package profile's slot_state: "target+draft" when a launch with a
	// draft context writes the draft's state beside the target's (a
	// <file>.draft sidecar), "target+draft-inline" when the slot file holds
	// both, and empty for the target's alone. A launch with
	// a draft context keeps a persisted prompt cache only with both.
	SlotState string
	// PrefillShare is true for a build that takes --prefill-share, from the
	// package profile's prefill_share.
	PrefillShare bool
	// LazyLoan is true for a build that reads a lazily read table
	// (--lazy-mode on) from a lent model: the package profile's lazy_loan
	// names this build's "<os>-<arch>".
	LazyLoan bool
	// Targets are the graphics families the build's device code is built
	// for (EngineManifest builds[].targets); empty runs on any. A computer
	// whose graphics hold none of them gets no launch (fits).
	Targets []string
}

// GPUFamily is the refusal word of a launch on a computer whose graphics
// lack every device target the engine's build declares.
const GPUFamily = "engine:gpu-family"

// fits is nil when this computer's graphics, as read reports them, hold one
// of the pin's Targets, and otherwise the GPUFamily refusal with one sentence
// naming engine and the families. A nil read reads gpufamily.Machine.
func (p EnginePin) fits(engine string, read func() ([]string, error)) error {
	if len(p.Targets) == 0 {
		return nil
	}
	if read == nil {
		read = gpufamily.Machine
	}
	machine, err := read()
	if err != nil {
		return refuse(GPUFamily, "this computer's graphics could not be read: %v", err)
	}
	if err := gpufamily.Check(engine, p.Targets, machine); err != nil {
		return refuse(GPUFamily, "%v", err)
	}
	return nil
}

// EngineRuntime pins the redistributable runtime files OA adds beside the
// build's files: their source (Microsoft's Visual C++ redistributable,
// from the build toolchain's VC\Redist folder) and each file by size and
// SHA-256. They travel only in the reduced bundle; the build ZIP lacks
// them.
type EngineRuntime struct {
	// Name and Version name the redistributable; Folder is its x64 folder.
	Name    string
	Version string
	Folder  string
	Files   []programfiles.File
}

// EngineBundle pins the reduced package ZIP, distinct from the build ZIP.
type EngineBundle struct {
	Name   string
	Size   int64
	SHA256 string
}

// EnginePinInfo is the versioned public metadata Setup and the package builder
// read from modelhostd engine pin --json. Names are basenames; the caller owns
// the installed package path and the engine's destination folder.
type EnginePinInfo struct {
	Schema  int    `json:"schema"`
	Release string `json:"release"`
	Program string `json:"program"`
	Archive struct {
		Name         string `json:"name"`
		URL          string `json:"url"`
		SourceCommit string `json:"source_commit"`
		SizeBytes    int64  `json:"size_bytes"`
		SHA256       string `json:"sha256"`
	} `json:"archive"`
	Bundle struct {
		Name      string `json:"name"`
		SizeBytes int64  `json:"size_bytes"`
		SHA256    string `json:"sha256"`
	} `json:"bundle"`
	Files []struct {
		Path      string `json:"path"`
		SizeBytes int64  `json:"size_bytes"`
		SHA256    string `json:"sha256"`
	} `json:"files"`
	// Runtime names the redistributable and which of Files it supplies;
	// every other file comes from Archive.
	Runtime struct {
		Name    string   `json:"name"`
		Version string   `json:"version"`
		Folder  string   `json:"folder"`
		Files   []string `json:"files"`
	} `json:"runtime"`
}

// Info returns one read-only view of the compiled pin. Setup reads Bundle;
// package derivation reads Archive and Files from this same value.
func (p EnginePin) Info() EnginePinInfo {
	info := EnginePinInfo{Schema: 1, Release: p.Release, Program: p.Program}
	info.Archive.Name, info.Archive.URL = p.Archive, p.ArchiveURL
	info.Archive.SourceCommit = p.SourceCommit
	info.Archive.SizeBytes, info.Archive.SHA256 = p.ArchiveSize, p.ArchiveSHA256
	info.Bundle.Name, info.Bundle.SizeBytes, info.Bundle.SHA256 = p.Bundle.Name, p.Bundle.Size, p.Bundle.SHA256
	for _, f := range p.folderFiles() {
		info.Files = append(info.Files, struct {
			Path      string `json:"path"`
			SizeBytes int64  `json:"size_bytes"`
			SHA256    string `json:"sha256"`
		}{f.Path, f.Size, f.SHA256})
	}
	info.Runtime.Name, info.Runtime.Version, info.Runtime.Folder = p.Runtime.Name, p.Runtime.Version, p.Runtime.Folder
	info.Runtime.Files = []string{}
	for _, f := range p.Runtime.Files {
		info.Runtime.Files = append(info.Runtime.Files, f.Path)
	}
	return info
}

// CarriesRuntime reports a pin whose engine folder holds app-local runtime
// files: only the reduced bundle carries them, so the --archive
// install route refuses it.
func (p EnginePin) CarriesRuntime() bool { return len(p.Runtime.Files) > 0 }

// folderFiles is every file the engine folder holds, by path: the
// build's kept files and the app-local runtime.
func (p EnginePin) folderFiles() []programfiles.File {
	files := append(append([]programfiles.File(nil), p.Files...), p.Runtime.Files...)
	sort.Slice(files, func(i, j int) bool { return files[i].Path < files[j].Path })
	return files
}

func (p EnginePin) manifest() programfiles.Manifest {
	return programfiles.Manifest{Files: p.folderFiles()}
}

// valid reports a pin that cannot be enforced as written.
func (p EnginePin) valid() error {
	if p.Release == "" || p.Program == "" {
		return errors.New("the engine pin names no release or program")
	}
	if err := p.manifest().Validate(); err != nil {
		return err
	}
	kept := map[string]bool{}
	for _, f := range p.folderFiles() {
		if strings.Contains(f.Path, "/") {
			return fmt.Errorf("the engine pin's file %s is not at the archive root", f.Path)
		}
		kept[identity.PathNameKey(f.Path)] = true
	}
	// A publisher's archive lacks the app-local runtime, so a pin that
	// installs from one needs the reduced bundle that carries it; an engine
	// package's build folder carries the runtime files itself.
	if len(p.Runtime.Files) > 0 && (p.Runtime.Name == "" || p.Runtime.Version == "" || p.Runtime.Folder == "" || (p.Archive != "" && p.Bundle.Name == "")) {
		return errors.New("the engine pin's runtime needs its redistributable's name, version and folder, and a reduced bundle to carry it beside a publisher's archive")
	}
	if !kept[identity.PathNameKey(p.Program)] {
		return fmt.Errorf("the engine pin does not list its program %s", p.Program)
	}
	if p.Bundle.Name != "" || p.Bundle.Size != 0 || p.Bundle.SHA256 != "" {
		if !fs.ValidPath(p.Bundle.Name) || strings.ContainsAny(p.Bundle.Name, `/\\:`) || p.Bundle.Size <= 0 ||
			!digest.Valid(digest.Prefix+p.Bundle.SHA256) {
			return errors.New("the reduced engine bundle pin needs one basename, size and lower-case SHA-256")
		}
	}
	for _, name := range p.Excluded {
		if kept[identity.PathNameKey(name)] {
			return fmt.Errorf("the engine pin both keeps and excludes %s", name)
		}
	}
	return nil
}

// PinnedEngine is the reviewed llama.cpp release for a platform, read from
// the bundled llama.cpp-vulkan package's manifest (KIT-PK2). Only the
// Windows x64 Vulkan build has a security review; every other platform has
// no build there, and this provider launches no engine on it.
func PinnedEngine(goos, goarch string) (EnginePin, bool) {
	return bundledPin(chatPackage, engine.KitLlamacpp, chatContract, goos, goarch)
}

// EngineRecord is the metadata record of pin's engine folder in the
// provider's private state folder (inference CONTRACT.md INF-F2).
func EngineRecord(stateDir string, pin EnginePin) string {
	return filepath.Join(stateDir, "engine-llama.cpp-"+pin.Release+".files")
}

// installedEngines are the llama.cpp builds a saved chat state may belong
// to: each engine folder record in the provider state folders beside the
// one holding record, this provider's own engine record, whose folder still
// holds program, named as Engine.promptEngine names a build.
func installedEngines(record, program string) []string {
	if record == "" {
		return nil
	}
	providers := filepath.Dir(filepath.Dir(record))
	folders, err := os.ReadDir(providers)
	if err != nil {
		return nil
	}
	var builds []string
	for _, folder := range folders {
		if !folder.IsDir() {
			continue
		}
		records, err := os.ReadDir(filepath.Join(providers, folder.Name()))
		if err != nil {
			continue
		}
		for _, r := range records {
			release, ok := strings.CutPrefix(r.Name(), "engine-llama.cpp-")
			if release, ok = strings.CutSuffix(release, ".files"); !ok || release == "" {
				continue
			}
			root, sha, ok := programfiles.RecordedFile(filepath.Join(providers, folder.Name(), r.Name()), program)
			if !ok {
				continue
			}
			if info, err := os.Stat(filepath.Join(root, program)); err == nil && info.Mode().IsRegular() {
				builds = append(builds, engineBuild(release, sha))
			}
		}
	}
	return builds
}

// CheckEngine proves program's folder against this platform's pinned release
// the way a call does before its lease, writes record and releases the
// folder. A configuring command uses it so an unpinned engine is refused
// before a declaration names it.
func CheckEngine(ctx context.Context, program, record string) error {
	//unchecked: a platform with no pin leaves pin zero, which present refuses by name
	pin, _ := PinnedEngine(runtime.GOOS, runtime.GOARCH)
	e := Engine{Program: program, Pin: pin, Record: record, Files: programfiles.NewVerifier(programfiles.Options{})}
	return e.present(ctx)
}

// RecordedEngine refuses dir unless record is an engine folder record whose
// root is dir: the folder an install or a proven start recorded.
func RecordedEngine(record, dir string) error {
	root, err := RecordedRoot(record)
	if err != nil {
		return err
	}
	want, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	if resolved, err := filepath.EvalSymlinks(want); err == nil {
		want = resolved
	}
	if same, err := identity.SameFile(root, want); err == nil && same {
		return nil
	}
	return fmt.Errorf("the engine record %s names %s, not %s", record, root, dir)
}

// RecordedRoot is the engine folder an engine folder record names. An
// absent record wraps fs.ErrNotExist.
func RecordedRoot(record string) (string, error) {
	data, err := os.ReadFile(record)
	if err != nil {
		return "", fmt.Errorf("no engine record at %s: %w", record, err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		root, ok := strings.CutPrefix(line, "root\t")
		if !ok {
			continue
		}
		if unc, ok := strings.CutPrefix(root, `\\?\UNC\`); ok {
			root = `\\` + unc
		} else {
			root = strings.TrimPrefix(root, `\\?\`)
		}
		return filepath.Clean(root), nil
	}
	return "", fmt.Errorf("%s is no engine folder record", record)
}

// InstallEngine stages pin's engine from its archive into dir and
// returns the program path to configure. The provider kit's archive install
// does the work (inference CONTRACT.md INF-F6): the archive must have the
// pinned size and SHA-256, each kept entry is written only when its own size
// and SHA-256 equal the pin, every other entry must be one pin.Excluded
// lists and is never written, and files then hashes the folder, gives it the
// read-only ACL and writes record (INF-F1, INF-F3). dir must be absent,
// empty, or already hold exactly the pinned files. A refused install leaves
// dir as it was.
func InstallEngine(ctx context.Context, files *programfiles.Verifier, pin EnginePin, archive, dir, record string) (string, error) {
	if err := pin.valid(); err != nil {
		return "", err
	}
	if !filepath.IsAbs(archive) || !filepath.IsAbs(dir) || !filepath.IsAbs(record) {
		return "", errors.New("the archive, the engine folder and the record must be absolute paths")
	}
	if pin.CarriesRuntime() {
		// The build ZIP lacks the app-local Visual C++ runtime this
		// engine needs on a clean Windows; only the reduced bundle carries it.
		return "", fmt.Errorf("the archive %s lacks the %s this engine needs; install the engine bundled with OpenAbstractions", pin.Archive, pin.Runtime.Name)
	}
	_, err := files.InstallFromArchive(ctx, programfiles.ArchiveInstall{
		Archive:  programfiles.PinnedArchive{Path: archive, Size: pin.ArchiveSize, SHA256: pin.ArchiveSHA256, Name: pin.Archive},
		Tree:     programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir, Manifest: pin.manifest(), Record: record},
		Excluded: pin.Excluded,
	})
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, pin.Program), nil
}

// InstallBundledEngine accepts the reduced package ZIP, whose entries are
// exactly Files. It checks the supplied ZIP even when the destination already
// proves, because the kit's idempotent install returns before reading input.
// The held archive file prevents a Windows writer from changing bytes between
// that proof and the install. The kit still owns staging, ACLs and the record.
func InstallBundledEngine(ctx context.Context, files *programfiles.Verifier, pin EnginePin, bundle, dir, record string) (string, error) {
	return installBundledEngine(ctx, files, pin, bundle, dir, record, false)
}

// RestoreBundledEngine restores only an absent managed destination. The caller
// establishes its recorded placement authority; the archive owner enforces
// absent-only admission and commit. Existing destinations remain untouched.
func RestoreBundledEngine(ctx context.Context, files *programfiles.Verifier, pin EnginePin, bundle, dir, record string) (string, error) {
	return installBundledEngine(ctx, files, pin, bundle, dir, record, true)
}

func installBundledEngine(ctx context.Context, files *programfiles.Verifier, pin EnginePin, bundle, dir, record string, absent bool) (string, error) {
	if err := programfiles.RefuseElevated(); err != nil {
		return "", err
	}
	if err := pin.valid(); err != nil {
		return "", err
	}
	if pin.Bundle.Name == "" {
		return "", errors.New("no reduced engine bundle is pinned")
	}
	if !filepath.IsAbs(bundle) || !filepath.IsAbs(dir) || !filepath.IsAbs(record) {
		return "", errors.New("the bundle, the engine folder and the record must be absolute paths")
	}
	archive := programfiles.PinnedArchive{Path: bundle, Name: pin.Bundle.Name, Size: pin.Bundle.Size, SHA256: pin.Bundle.SHA256}
	held, err := proveBundledEngineArchive(ctx, pin, archive)
	if err != nil {
		return "", err
	}
	defer held.Close()
	// Replace: a folder staged from an earlier pin (the 24-file engine of
	// 0.4.0 and the 1101b previews, before the app-local runtime) no longer
	// proves and must be restaged from this bundle. The kit refuses a folder
	// a running engine holds and keeps the old one as .previous until the new
	// one proves.
	in := programfiles.ArchiveInstall{
		Archive: archive,
		Tree: programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir,
			Manifest: pin.manifest(), Record: record},
		Replace: !absent,
	}
	if absent {
		_, err = files.InstallAbsentFromArchive(ctx, in)
	} else {
		_, err = files.InstallFromArchive(ctx, in)
	}
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, pin.Program), nil
}

// proveBundledEngineArchive holds the source across the kit install so a valid
// destination cannot bypass proof of the supplied ZIP. ArchiveManifest owns
// the archive/content hashing; this bundle also requires flat ZIP entries.
func proveBundledEngineArchive(ctx context.Context, pin EnginePin, archive programfiles.PinnedArchive) (*os.File, error) {
	held, err := holdEngineArchive(archive.Path)
	if err != nil {
		return nil, fmt.Errorf("opening the engine archive: %w", err)
	}
	closeOnError := func(err error) (*os.File, error) {
		held.Close()
		return nil, err
	}
	stat, err := held.Stat()
	if err != nil {
		return closeOnError(err)
	}
	if stat.Size() != archive.Size {
		return closeOnError(fmt.Errorf("the reduced engine bundle is %d bytes, wanted %d", stat.Size(), archive.Size))
	}
	zr, err := zip.NewReader(held, stat.Size())
	if err != nil {
		return closeOnError(fmt.Errorf("the reduced engine bundle is not ZIP: %w", err))
	}
	for _, f := range zr.File {
		if f.Name == "" || strings.ContainsAny(f.Name, `/\\`) || f.FileInfo().IsDir() {
			return closeOnError(fmt.Errorf("the reduced engine bundle has a non-root file or directory %q", f.Name))
		}
	}
	manifest, err := programfiles.ArchiveManifest(ctx, archive, "")
	if err != nil {
		return closeOnError(err)
	}
	want := make(map[string]programfiles.File, len(pin.Files)+len(pin.Runtime.Files))
	for _, f := range pin.folderFiles() {
		want[f.Path] = f
	}
	if len(manifest.Files) != len(want) {
		return closeOnError(fmt.Errorf("the engine archive has %d kept files, wanted %d", len(manifest.Files), len(want)))
	}
	for _, got := range manifest.Files {
		if expected, ok := want[got.Path]; !ok || expected != got {
			return closeOnError(fmt.Errorf("the engine archive file %q differs from the pin", got.Path))
		}
	}
	return held, nil
}

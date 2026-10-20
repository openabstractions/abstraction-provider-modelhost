package host

import (
	"archive/zip"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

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
	if err := pin.Valid(); err != nil {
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
		Tree:     programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir, Manifest: pin.Manifest(), Record: record},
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
	if err := pin.Valid(); err != nil {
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
			Manifest: pin.Manifest(), Record: record},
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
	for _, f := range pin.FolderFiles() {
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

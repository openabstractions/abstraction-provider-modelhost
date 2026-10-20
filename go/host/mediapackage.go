package host

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// MediaPackage is the bundled oa-ipc picture package, OA's sd-oa-engine
// build, for goos and goarch. Its files install from the build's ZIP into a
// provider state folder (InstallMediaPackage); the package has no folder of
// its own.
func MediaPackage(goos, goarch string) (*IPCPackage, error) {
	m := bundledPackage()[oaMediaPackage]
	pin, ok, err := PackagePin(m, goos, goarch)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("the engine package %s has no build for %s/%s", m.Name, goos, goarch)
	}
	system, arch := packagePlatform(goos, goarch)
	for _, b := range m.Builds {
		if b.OS != system || b.Arch != arch {
			continue
		}
		p := &IPCPackage{Manifest: m, Pin: pin, BuildFolder: buildFolder(b)}
		if err := p.checkArguments(); err != nil {
			return nil, err
		}
		return p, nil
	}
	return nil, fmt.Errorf("the engine package %s has no build for %s/%s", m.Name, goos, goarch)
}

// InstallMediaPackage installs p's build from archive, the build's pinned
// ZIP, into state's install root and writes its install record. Entries the
// pin excludes are left out; any other entry outside the pin refuses the
// install.
func InstallMediaPackage(ctx context.Context, files *programfiles.Verifier, p *IPCPackage, archive, state string) (programfiles.Tree, error) {
	if p.Pin.Archive == "" {
		return programfiles.Tree{}, fmt.Errorf("the engine package %s names no build archive", p.Name())
	}
	if !filepath.IsAbs(archive) || !filepath.IsAbs(state) {
		return programfiles.Tree{}, errors.New("the archive and the state folder must be absolute paths")
	}
	tree := p.InstallTree(p.InstallRoot(state), p.InstallRecord(state))
	_, err := files.InstallFromArchive(ctx, programfiles.ArchiveInstall{
		Archive:  programfiles.PinnedArchive{Path: archive, Size: p.Pin.ArchiveSize, SHA256: p.Pin.ArchiveSHA256, Name: p.Pin.Archive},
		Tree:     tree,
		Excluded: p.Pin.Excluded,
		Replace:  true,
	})
	if err != nil {
		return programfiles.Tree{}, fmt.Errorf("installing the engine package %s: %w", p.Name(), err)
	}
	return tree, nil
}

// InstalledTree is p's build installed in state, proved against its install
// record and its pins. It is the error when the record is absent or the
// folder no longer proves.
func (p *IPCPackage) InstalledTree(ctx context.Context, files *programfiles.Verifier, state string) (programfiles.Tree, error) {
	tree := p.InstallTree(p.InstallRoot(state), p.InstallRecord(state))
	if err := files.Check(ctx, tree); err != nil {
		return programfiles.Tree{}, fmt.Errorf("the engine package %s is not installed in %s: %w", p.Name(), state, err)
	}
	return tree, nil
}

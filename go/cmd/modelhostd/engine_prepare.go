package main

import (
	"context"
	"errors"
	"fmt"
	timestampwire "github.com/openabstractions/abstraction-job/go/rec"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/fileid"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
	"github.com/openabstractions/abstraction-storage/go/layout"
)

// prepareServeEngineObserved writes one line to diagnostics when it sets the
// read-only engine ACL again on a folder whose files all prove.
func prepareServeEngineObserved(ctx context.Context, pin host.EnginePin, program, state, self, dir string, files *programfiles.Verifier, diagnostics io.Writer, refuseInstall func() error) (check service.EngineCheck, result error) {
	check = service.EngineCheck{Kind: service.EngineCheckKind, Copy: pin.Release, State: service.EngineUnverified, Reason: "engine:custom_path"}
	defer func() {
		check.Checked = timestampwire.FormatTimestamp(time.Now())
		if result != nil {
			check.State = service.EngineRefused
			check.Reason = host.WordOf(result)
			if check.Reason == "" {
				check.Reason = "engine:unavailable"
			}
		}
	}()
	if !filepath.IsAbs(program) || !identity.SamePathName(filepath.Base(program), pin.Program) {
		return check, nil
	}
	if _, err := os.Lstat(dir); errors.Is(err, fs.ErrNotExist) {
		canonical, canonicalErr := fileid.ResolveLeaf(ctx, fileid.Self, dir)
		declared, declaredErr := fileid.ResolveLeaf(ctx, fileid.Self, filepath.Dir(program))
		missingParent := errors.Is(canonicalErr, fs.ErrNotExist) && errors.Is(declaredErr, fs.ErrNotExist)
		if missingParent {
			// A deleted cache parent needs creating before ResolveLeaf can name
			// its child. PlaceKey can compare missing names. It only decides
			// whether to prepare the parent. Restore still proves the held leaf.
			want, wantErr := identity.PlaceKey(dir)
			got, gotErr := identity.PlaceKey(filepath.Dir(program))
			if wantErr != nil || gotErr != nil || got != want {
				return check, nil
			}
		} else if canonicalErr != nil || declaredErr != nil || canonical.Key() != declared.Key() {
			return check, nil
		}
		if err := refuseInstall(); err != nil {
			return check, errManualEngineInstall
		}
		if missingParent {
			if err := layout.EnsureNoBackup(filepath.Dir(dir)); err != nil {
				return check, err
			}
			canonical, canonicalErr = fileid.ResolveLeaf(ctx, fileid.Self, dir)
			declared, declaredErr = fileid.ResolveLeaf(ctx, fileid.Self, filepath.Dir(program))
			if canonicalErr != nil || declaredErr != nil || canonical.Key() != declared.Key() {
				return check, nil
			}
		}
		if err := restoreMissingServeEngine(ctx, pin, program, state, self, dir, files); err != nil {
			if errors.Is(err, errUnprovenManagedEngine) {
				return check, nil
			}
			return check, err
		}
		check.State, check.Reason = service.EngineRepaired, ""
		return check, nil
	}
	if same, err := identity.SameFile(filepath.Dir(program), dir); err != nil || !same {
		return check, nil
	}
	record := host.EngineRecord(state, pin)
	if err := host.RecordedEngine(record, dir); err != nil {
		return check, err
	}
	manifest := append(append([]programfiles.File{}, pin.Files...), pin.Runtime.Files...)
	sort.Slice(manifest, func(i, j int) bool { return manifest[i].Path < manifest[j].Path })
	tree := programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir, Manifest: programfiles.Manifest{Files: manifest}, Record: record}
	// A removal of OpenAbstractions runs `engine unlock` (INF-F3) and a later
	// install keeps the unlocked folder. CheckRepairing sets the read-only ACL
	// again when every file proves against the pin. A file that differs goes
	// on to the bundled copy below.
	if repaired, err := files.CheckRepairing(ctx, tree, diagnostics); err == nil {
		check.State, check.Reason = service.EngineCurrent, ""
		if repaired {
			check.State = service.EngineRepaired
		}
		return check, nil
	} else if !errors.Is(err, programfiles.ErrMismatch) {
		return check, err
	}
	if err := refuseInstall(); err != nil {
		return check, errManualEngineInstall
	}
	siblings, err := os.ReadDir(filepath.Dir(dir))
	if err != nil {
		return check, errManualEngineInstall
	}
	name := filepath.Base(dir)
	keptPrefix := identity.PathNameKey(name + ".kept-")
	stagePrefix := identity.PathNameKey(name + ".partial-")
	for _, sibling := range siblings {
		entry := identity.PathNameKey(sibling.Name())
		if strings.HasPrefix(entry, keptPrefix) || strings.HasPrefix(entry, stagePrefix) {
			return check, errManualEngineInstall
		}
	}
	_, err = host.InstallBundledEngine(ctx, files, pin, filepath.Join(filepath.Dir(self), "engines", pin.Bundle.Name), dir, record)
	if err != nil {
		return check, fmt.Errorf("%s: the files in %s differ from the pinned release and the copy that ships with OpenAbstractions could not replace them: %w. "+
			"Repair OpenAbstractions in Windows Settings > Apps > Installed apps, then start a new chat", tree.Name, dir, err)
	}
	check.State, check.Reason = service.EngineRepaired, ""
	return check, nil
}

// servedEngineProgram is the program serve launches for the declared one.
// An upgrade leaves the hosted models declared on the earlier pin's folder,
// engines\llama.cpp-<earlier release>, until the Presenter declares them
// again (monitor reconcileSetupModelHost). That folder holds another
// release's files and never proves against this pin. serve launches the
// installed pin's program in dir, its own pin-named folder, and stages it
// there from the copy that ships with OpenAbstractions when dir is absent;
// staged reports that. The earlier folder stays as it is. Any other program
// is returned unchanged, and a failed staging leaves dir for
// prepareServeEngineObserved and the launch to refuse.
func servedEngineProgram(ctx context.Context, pin host.EnginePin, program, state, self, dir string, files *programfiles.Verifier, diagnostics io.Writer, refuseInstall func() error) (served string, staged bool) {
	if !earlierPinEngine(pin, program, dir) {
		return program, false
	}
	served = filepath.Join(dir, pin.Program)
	//unchecked: diagnostic line; the engine check observation reports the outcome
	fmt.Fprintf(diagnostics, "modelhostd serve: %s holds an earlier llama.cpp release; serving llama.cpp %s from %s until the hosted models are declared again\n",
		filepath.Dir(program), pin.Release, dir)
	if _, err := os.Lstat(dir); !errors.Is(err, fs.ErrNotExist) {
		return served, false
	}
	if err := refuseInstall(); err != nil {
		return served, false
	}
	bundle := filepath.Join(filepath.Dir(self), "engines", pin.Bundle.Name)
	if _, err := host.RestoreBundledEngine(ctx, files, pin, bundle, dir, host.EngineRecord(state, pin)); err != nil {
		//unchecked: diagnostic line; the engine check observation reports the outcome
		fmt.Fprintf(diagnostics, "modelhostd serve: staging llama.cpp %s in %s: %v\n", pin.Release, dir, err)
		return served, false
	}
	return served, true
}

// earlierPinEngine reports a pin's program in a llama.cpp-<release> folder
// beside dir, the installed pin's folder, other than dir itself.
func earlierPinEngine(pin host.EnginePin, program, dir string) bool {
	if dir == "" || !filepath.IsAbs(program) || !identity.SamePathName(filepath.Base(program), pin.Program) {
		return false
	}
	folder := filepath.Base(filepath.Dir(program))
	if !strings.HasPrefix(identity.PathNameKey(folder), identity.PathNameKey("llama.cpp-")) || identity.SamePathName(folder, filepath.Base(dir)) {
		return false
	}
	same, err := identity.SameFile(filepath.Dir(filepath.Dir(program)), filepath.Dir(dir))
	return err == nil && same
}

var errManualEngineInstall = errors.New("The chat engine is unavailable. Try installing it again in Setup.")

// The missing-leaf path has no directory FileID to compare. Bind its existing
// native parent and leaf identity instead, under the ordinary namespace hold.
// The record and declared target must name that same canonical placement.
var errUnprovenManagedEngine = errors.New("engine record does not prove the managed leaf")

func restoreMissingServeEngine(ctx context.Context, pin host.EnginePin, program, state, self, dir string, files *programfiles.Verifier) error {
	parent, err := programfiles.HoldDirectory(filepath.Dir(dir))
	if err != nil {
		return err
	}
	defer parent.Release()
	record := host.EngineRecord(state, pin)
	if err = programfiles.CheckPlainPath(record); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return errUnprovenManagedEngine
		}
		return err
	}
	root, err := host.RecordedRoot(record)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return errUnprovenManagedEngine
		}
		return err
	}
	canonical, err := fileid.ResolveLeaf(ctx, fileid.Self, dir)
	if err != nil {
		return err
	}
	for _, target := range []string{filepath.Dir(program), root} {
		hold, err := programfiles.HoldDirectory(filepath.Dir(target))
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return errUnprovenManagedEngine
			}
			return err
		}
		defer hold.Release()
		leaf, err := fileid.ResolveLeaf(ctx, fileid.Self, target)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return errUnprovenManagedEngine
			}
			return err
		}
		if leaf.Key() != canonical.Key() {
			return errUnprovenManagedEngine
		}
	}
	if h, err := fileid.Open(ctx, fileid.Self, dir, fileid.Options{Links: fileid.RefuseLinks}); err == nil {
		h.Close()
		return fs.ErrExist
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if _, err = host.RestoreBundledEngine(ctx, files, pin, filepath.Join(filepath.Dir(self), "engines", pin.Bundle.Name), dir, record); err != nil {
		return err
	}
	if err = host.RecordedEngine(record, dir); err != nil {
		return err
	}
	manifest := append(append([]programfiles.File{}, pin.Files...), pin.Runtime.Files...)
	return files.Check(ctx, programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir, Manifest: programfiles.Manifest{Files: manifest}, Record: record})
}

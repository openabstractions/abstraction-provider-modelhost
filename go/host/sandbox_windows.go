//go:build windows

package host

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// sandboxMu keeps this provider's own builds of one sandbox from
// interleaving; the kit's lock keeps every other process out (KIT-S2).
var sandboxMu sync.Mutex

// containChat prepares the sandbox one chat launch runs in (KIT-S3):
// modelPath and projector when the engine reads them by path ("" for a
// model the engine borrows, which arrives by handle, KIT-S6).
func (e Engine) containChat(modelPath, projector string) (*sandbox.Launch, error) {
	if !filepath.IsAbs(e.Record) {
		return nil, errors.New("the engine has no state folder for its sandbox")
	}
	state := filepath.Dir(e.Record)
	return contain(launchSet{state: state, kit: "llamacpp", program: e.Program, tree: e.tree(), files: e.Files,
		reads: []string{modelPath, projector}, label: func(key string) string {
			return sandboxLabel(state, e.Pin.Release+"\x00"+key, modelPath, projector)
		}})
}

// containVideo prepares the sandbox one launch of OA's sd-server runs in:
// read on each model file it is passed, by the final path the launch holds
// (ENGINE-E7, point D).
func (e VideoEngine) containVideo(b videoBuild, reads []string) (*sandbox.Launch, error) {
	if !filepath.IsAbs(b.record) {
		return nil, errors.New("the engine has no state folder for its sandbox")
	}
	state := filepath.Dir(b.record)
	return contain(launchSet{state: state, kit: "sdcpp", program: b.program, tree: b.tree(), files: e.Files, reads: reads,
		label: func(key string) string {
			return sandboxLabel(state, "sdcpp\x00"+b.pin.Release+"\x00"+key, strings.Join(reads, "\x00"), "")
		}})
}

// A launchSet is what one engine launch's sandbox is made for: the engine's
// installed tree and the files it reads by path.
type launchSet struct {
	state, kit, program string
	tree                programfiles.Tree
	files               *programfiles.Verifier
	// reads are the files the engine reads by path; an empty entry is
	// skipped.
	reads []string
	// label names the set's sandbox from the read files' identities.
	label func(key string) string
}

// contain prepares the sandbox of one launch set (KIT-S3). The sandbox
// grants read on reads and nothing else: the engine folder is read through
// its read-only engine ACL, which admits every AppContainer to read and run
// it (a folder installed before that entry is installed again for it), and
// the engine's temporary folder is its launch folder, which admits this
// launch's container alone and goes with the launch. The sandbox of a
// launch set is made at its first launch and remade when a build stopped
// before it finished. The returned launch is held until the engine has
// ended; an error is the reason this launch runs without the deny.
func contain(set launchSet) (*sandbox.Launch, error) {
	read, err := programfiles.ContainersRead(set.tree.Root)
	if err != nil {
		return nil, fmt.Errorf("the engine folder's access list: %w", err)
	}
	if !read {
		// Install proves every file against the pin again before it sets
		// the read-only ACL with the AppContainers' read entry.
		if err := set.files.Install(context.Background(), set.tree); err != nil {
			return nil, fmt.Errorf("the engine folder's read entry for AppContainers: %w", err)
		}
	}
	// The files' identities are part of the label: a replaced model file
	// gets a sandbox of its own instead of one whose recorded grant no
	// longer names it (KIT-S3).
	key := ""
	var grants []sandbox.Grant
	for _, p := range set.reads {
		if p == "" {
			continue
		}
		id, err := identity.FileKey(p)
		if err != nil {
			return nil, fmt.Errorf("the identity of %s: %w", p, err)
		}
		key += id + "\x00"
		grants = append(grants, sandbox.Grant{Path: p, Access: sandbox.ReadExecute})
	}
	label := set.label(key)
	profile, err := sandbox.ProfileName("modelhost", set.kit, label)
	if err != nil {
		return nil, err
	}
	folder := SandboxFolder(set.state)
	if err := os.MkdirAll(folder, 0o700); err != nil {
		return nil, err
	}
	manifest := filepath.Join(folder, label+".json")
	needs := grants
	sandboxMu.Lock()
	defer sandboxMu.Unlock()
	l, err := sandbox.Prepare(manifest, needs)
	switch {
	case err == nil:
		return reachesEngine(l, set.program)
	case errors.Is(err, sandbox.ErrBusy):
		// A build that stopped before it finished is taken back whole
		// (KIT-S5); Remove refuses while an engine runs in the sandbox.
		if _, rerr := sandbox.Remove(manifest, true); rerr != nil {
			return nil, errors.Join(err, rerr)
		}
	case errors.Is(err, sandbox.ErrNotInstalled), errors.Is(err, sandbox.ErrNotGranted):
	default:
		return nil, err
	}
	s, berr := sandbox.Begin(manifest, profile)
	if berr != nil {
		return nil, errors.Join(err, berr)
	}
	defer s.Close()
	if err := s.Grant(grants...); err != nil {
		return nil, err
	}
	if err := s.Commit(); err != nil {
		return nil, err
	}
	l, err = sandbox.Prepare(manifest, needs)
	if err != nil {
		return nil, err
	}
	return reachesEngine(l, set.program)
}

// reachesEngine keeps l when its container may read and run program through
// the program's own access list, and lets it go otherwise.
func reachesEngine(l *sandbox.Launch, program string) (*sandbox.Launch, error) {
	ok, err := sandbox.Reaches(program, l.SID, sandbox.ReadExecute)
	if err == nil && !ok {
		err = fmt.Errorf("the container may not read and run %s", program)
	}
	if err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

// denyByStart reports whether this platform's deny is made by the start
// itself (engineproc.Spec.DenyNetwork); on Windows it is the container.
func denyByStart() bool { return false }

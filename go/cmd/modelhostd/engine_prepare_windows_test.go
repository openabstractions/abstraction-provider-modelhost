//go:build windows

package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-provider-modelhost/go/service"
	"github.com/openabstractions/abstraction-storage/go/layout"
)

func TestServeRefusedArchiveInstallerCreatesNoStartupFolders(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("the bundled chat engine uses the Windows x64 pin")
	}
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	t.Setenv("ABSTRACTION_RUNTIME_ENDPOINT", "")
	pin, ok := host.PinnedEngine(runtime.GOOS, runtime.GOARCH)
	if !ok || pin.Bundle.Name == "" {
		t.Fatal("the bundled chat engine pin is unavailable")
	}
	for _, variant := range []struct{ name, request string }{
		{name: "local"},
		{name: "unc", request: `\\unused.invalid\fixture\state`},
	} {
		t.Run(variant.name, func(t *testing.T) {
			cache := accountDataFixture(t)
			dir := layout.EngineCacheDir(cache, "llama.cpp", pin.Release)
			state := variant.request
			if state == "" {
				state = filepath.Join(cache, "state")
			}
			inputs := t.TempDir()
			program := filepath.Join(inputs, "openabstractions.exe")
			if err := os.WriteFile(program, []byte("inert fixture"), 0o600); err != nil {
				t.Fatal(err)
			}
			endpoint := filepath.Join(inputs, "fixture.sock")
			var out, diagnostics bytes.Buffer
			checks := 0
			// An invalid video set also prevents provider startup if the expected
			// refusal regresses. Logging and the service endpoints stay isolated.
			status := runServeMode([]string{"--endpoint", endpoint, "--resource-endpoint", endpoint, "--runtime-program", program,
				"--home", inputs, "--state", state, "--model", "fixture=store/model", "--video-model", "fixture-invalid",
				"--engine", filepath.Join(dir, pin.Program)}, &out, &diagnostics, noEnv, false, func() error {
				checks++
				if entries, err := os.ReadDir(cache); err != nil || len(entries) != 0 {
					t.Fatalf("startup changed the account fixture before the archive check: %v %v", entries, err)
				}
				return programfiles.ErrArchive
			})
			if status != 1 || checks != 1 || out.Len() != 0 || !strings.Contains(diagnostics.String(), errManualEngineInstall.Error()) {
				t.Fatalf("startup returned %d, install checks %d, stdout %q, stderr %q", status, checks, out.String(), diagnostics.String())
			}
			if variant.request != "" {
				notice := fmt.Sprintf("%q: provider state must be on this machine's own disk", variant.request)
				if strings.Count(diagnostics.String(), notice) != 1 {
					t.Fatalf("expected one locality warning: %q", diagnostics.String())
				}
			}
			if entries, err := os.ReadDir(cache); err != nil || len(entries) != 0 {
				t.Fatalf("refused startup changed the account fixture: %v %v", entries, err)
			}
		})
	}
}

func TestServePreparationRefusedArchiveInstallerKeepsMatchingEngine(t *testing.T) {
	for _, variant := range []string{"matching", "changed", "missing"} {
		t.Run(variant, func(t *testing.T) {
			ctx := t.Context()
			cache, state, tools := t.TempDir(), t.TempDir(), t.TempDir()
			pin := host.EnginePin{Release: "fixture", Program: "llama-server.exe", Bundle: host.EngineBundle{Name: "missing.zip"}}
			pin.Files = fixtureEngineFiles(map[string]string{pin.Program: "fixture engine"})
			dir := layout.EngineCacheDir(cache, "llama.cpp", pin.Release)
			program := filepath.Join(dir, pin.Program)
			record := host.EngineRecord(state, pin)
			if err := os.MkdirAll(dir, 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(program, []byte("fixture engine"), 0o600); err != nil {
				t.Fatal(err)
			}
			files := programfiles.NewVerifier(programfiles.Options{})
			if err := files.Install(ctx, programfiles.Tree{Name: "fixture", Root: dir, Record: record, Manifest: programfiles.Manifest{Files: pin.Files}}); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = programfiles.Unlock(dir) })
			if err := programfiles.Unlock(dir); err != nil {
				t.Fatal(err)
			}
			switch variant {
			case "changed":
				if err := os.WriteFile(program, []byte("different engine"), 0o600); err != nil {
					t.Fatal(err)
				}
			case "missing":
				if err := os.Rename(dir, dir+".previous"); err != nil {
					t.Fatal(err)
				}
			}
			before, err := os.ReadFile(record)
			if err != nil {
				t.Fatal(err)
			}
			checks := 0
			check, err := prepareServeEngineObserved(ctx, pin, program, state, filepath.Join(tools, "modelhostd.exe"), dir, files, io.Discard, func() error {
				checks++
				return programfiles.ErrArchive
			})
			if variant == "matching" {
				if checks != 0 || err != nil || check.State != service.EngineRepaired {
					t.Fatalf("matching engine did not re-prove: %#v %v, install checks %d", check, err, checks)
				}
				return
			}
			if checks != 1 || !errors.Is(err, errManualEngineInstall) || check.State != service.EngineRefused {
				t.Fatalf("startup repair = %#v %v, install checks %d", check, err, checks)
			}
			if after, err := os.ReadFile(record); err != nil || !bytes.Equal(after, before) {
				t.Fatalf("refusal changed the engine record: %v", err)
			}
			wantEntry, keptProgram, wantBody := filepath.Base(dir), program, "different engine"
			if variant == "missing" {
				wantEntry += ".previous"
				keptProgram, wantBody = filepath.Join(dir+".previous", pin.Program), "fixture engine"
			}
			if entries, err := os.ReadDir(filepath.Dir(dir)); err != nil || len(entries) != 1 || entries[0].Name() != wantEntry {
				t.Fatalf("refusal changed the engine folder roster: %v %v", entries, err)
			}
			if data, err := os.ReadFile(keptProgram); err != nil || string(data) != wantBody {
				t.Fatalf("refusal changed engine bytes: %v", err)
			}
		})
	}
}

// A removal of OpenAbstractions runs `modelhostd engine unlock`, and a later
// install keeps the engine folder with the account's full control. The next
// start sets the read-only ACL again when every file proves, and only a file
// that differs from the pin, with no bundled copy to replace it, refuses.
func TestServePreparationRelocksUnlockedEngine(t *testing.T) {
	skipElevatedInstall(t)
	for _, variant := range []string{"good-files", "bad-file", "bad-file-bundled"} {
		t.Run(variant, func(t *testing.T) {
			cache, state, tools := t.TempDir(), t.TempDir(), t.TempDir()
			dir := filepath.Join(cache, "OpenAbstractions", "engines", "llama.cpp-b10825")
			pin := host.EnginePin{Release: "b10825", Program: "llama-server.exe"}
			bodies := map[string]string{"llama-server.exe": "inert server"}
			for i := 0; i < 4; i++ {
				bodies[fmt.Sprintf("engine-%02d.dll", i)] = fmt.Sprintf("inert library %d", i)
			}
			pin.Files = fixtureEngineFiles(bodies)
			bundle := fixtureEngineBundle(t, &pin, bodies, filepath.Join(tools, "engines", "bundle.zip"))
			record := host.EngineRecord(state, pin)
			program, err := host.InstallBundledEngine(t.Context(), programfiles.NewVerifier(programfiles.Options{}), pin, bundle, dir, record)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = programfiles.Unlock(dir) })
			if err := programfiles.Unlock(dir); err != nil {
				t.Fatal(err)
			}
			changed := filepath.Join(dir, "engine-01.dll")
			if variant != "good-files" {
				if err := os.WriteFile(changed, []byte("inert library X"), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			if variant != "bad-file-bundled" {
				if err := os.Remove(bundle); err != nil {
					t.Fatal(err)
				}
			}
			var diagnostics bytes.Buffer
			managed := layout.EngineCacheDir(cache, "llama.cpp", pin.Release)
			files := programfiles.NewVerifier(programfiles.Options{})
			check, err := prepareServeEngineObserved(t.Context(), pin, program, state, filepath.Join(tools, "modelhostd.exe"), managed, files, &diagnostics, programfiles.RefuseElevated)
			locked, lockErr := programfiles.Installed(dir)
			if lockErr != nil {
				t.Fatal(lockErr)
			}
			if variant == "bad-file" {
				if err == nil || check.State != service.EngineRefused || !strings.Contains(err.Error(), "Repair OpenAbstractions") {
					t.Fatalf("a changed file without a bundle was not refused: %#v %v", check, err)
				}
				if locked || diagnostics.Len() != 0 {
					t.Fatalf("a refused tree was locked (%v) or reported repaired: %q", locked, diagnostics.String())
				}
				if got, err := os.ReadFile(changed); err != nil || string(got) != "inert library X" {
					t.Fatalf("a refused tree changed: %q %v", got, err)
				}
				return
			}
			if err != nil || check.State != service.EngineRepaired || !locked {
				t.Fatalf("unlocked engine not repaired: %#v locked=%v %v", check, locked, err)
			}
			lines := strings.Count(diagnostics.String(), "\n")
			if variant == "good-files" && (lines != 1 || !strings.Contains(diagnostics.String(), "set the read-only folder ACL")) {
				t.Fatalf("diagnostics %q", diagnostics.String())
			}
			if variant == "bad-file-bundled" && lines != 0 {
				t.Fatalf("a restaged tree reported an ACL-only repair: %q", diagnostics.String())
			}
			if got, err := os.ReadFile(changed); err != nil || string(got) != bodies["engine-01.dll"] {
				t.Fatalf("engine file %q %v", got, err)
			}
			// The repaired tree serves: a fresh process launches and holds it.
			hold, err := programfiles.NewVerifier(programfiles.Options{}).Launch(t.Context(),
				programfiles.Tree{Name: "llama.cpp " + pin.Release, Root: dir, Manifest: programfiles.Manifest{Files: pin.Files}, Record: record})
			if err != nil {
				t.Fatal(err)
			}
			if err := hold.Release(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestMissingEngineRestoreKeepsLegacySiblings(t *testing.T) {
	skipElevatedInstall(t)
	ctx := t.Context()
	cache, state, tools := t.TempDir(), t.TempDir(), t.TempDir()
	pin := host.EnginePin{Release: "b10825", Program: "llama-server.exe"}
	dir := layout.EngineCacheDir(cache, "llama.cpp", pin.Release)
	record := host.EngineRecord(state, pin)
	bodies := map[string]string{pin.Program: "reviewed fixture"}
	pin.Files = fixtureEngineFiles(bodies)
	bundle := fixtureEngineBundle(t, &pin, bodies, filepath.Join(tools, "engines", "bundle.zip"))
	files := programfiles.NewVerifier(programfiles.Options{})
	program, err := host.InstallBundledEngine(ctx, files, pin, bundle, dir, record)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = programfiles.Unlock(dir) })
	if err := programfiles.Unlock(dir); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(dir, dir+".previous"); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(dir+".partial", 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir+".partial", "partial.txt"), []byte("earlier stage"), 0o600); err != nil {
		t.Fatal(err)
	}
	var diagnostics bytes.Buffer
	check, err := prepareServeEngineObserved(ctx, pin, program, state, filepath.Join(tools, "modelhostd.exe"), dir, files, &diagnostics, programfiles.RefuseElevated)
	if err != nil || check.State != service.EngineRepaired {
		t.Fatalf("the earlier siblings blocked absent-only restore: %+v, %v", check, err)
	}
	for path, want := range map[string]string{
		program: "reviewed fixture",
		filepath.Join(dir+".previous", pin.Program):  "reviewed fixture",
		filepath.Join(dir+".partial", "partial.txt"): "earlier stage",
	} {
		if got, err := os.ReadFile(path); err != nil || string(got) != want {
			t.Fatalf("restore didn't preserve or publish the expected bytes: %q, %v", got, err)
		}
	}
}

// An upgrade from 0.8.1 leaves the hosted models declared on
// engines\llama.cpp-b10825, whose files (LICENSE-LLVM-OpenMP among them)
// never prove against b10825-oa.1. Serve startup stages the installed pin in
// its own folder and launches it from there; the earlier folder stays as it
// is and keeps refusing against the new pin.
func TestServeStartupStagesUpgradedEngineInPinFolder(t *testing.T) {
	skipElevatedInstall(t)
	ctx := t.Context()
	cache, state, tools := t.TempDir(), t.TempDir(), t.TempDir()
	files := programfiles.NewVerifier(programfiles.Options{})

	old := host.EnginePin{Release: "b10825", Program: "llama-server.exe"}
	oldBodies := map[string]string{old.Program: "upstream b10825 server", "LICENSE-LLVM-OpenMP": "licence text"}
	old.Files = fixtureEngineFiles(oldBodies)
	oldBundle := fixtureEngineBundle(t, &old, oldBodies, filepath.Join(t.TempDir(), "old.zip"))
	oldDir := layout.EngineCacheDir(cache, "llama.cpp", old.Release)
	declared, err := host.InstallBundledEngine(ctx, files, old, oldBundle, oldDir, host.EngineRecord(state, old))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = programfiles.Unlock(oldDir) })

	pin := host.EnginePin{Release: "b10825-oa.1", Program: "llama-server.exe"}
	bodies := map[string]string{pin.Program: "OA b10825-oa.1 server"}
	pin.Files = fixtureEngineFiles(bodies)
	fixtureEngineBundle(t, &pin, bodies, filepath.Join(tools, "engines", "bundle.zip"))
	dir := layout.EngineCacheDir(cache, "llama.cpp", pin.Release)
	t.Cleanup(func() { _ = programfiles.Unlock(dir) })
	tree := programfiles.Tree{Name: "llama.cpp " + pin.Release, Manifest: programfiles.Manifest{Files: pin.Files}, Record: host.EngineRecord(state, pin)}

	for _, want := range []service.EngineCheck{{State: service.EngineRepaired}, {State: service.EngineCurrent}} {
		var diagnostics bytes.Buffer
		check, program, status := prepareServeStartup(ctx, pin, declared, state, filepath.Join(tools, "modelhostd.exe"), dir, files, &diagnostics, programfiles.RefuseElevated)
		if status != 0 || check.State != want.State || check.Reason != "" {
			t.Fatalf("startup status %d, check %+v, diagnostics %q", status, check, diagnostics.String())
		}
		if program != filepath.Join(dir, pin.Program) || !strings.Contains(diagnostics.String(), "earlier llama.cpp release") {
			t.Fatalf("serve launches %s; diagnostics %q", program, diagnostics.String())
		}
		tree.Root = dir
		if err := files.Check(ctx, tree); err != nil {
			t.Fatalf("the pin's folder does not prove: %v", err)
		}
	}
	for name, body := range oldBodies {
		if got, err := os.ReadFile(filepath.Join(oldDir, name)); err != nil || string(got) != body {
			t.Fatalf("the earlier folder changed: %s %q, %v", name, got, err)
		}
	}
	tree.Root = oldDir
	if err := files.Check(ctx, tree); !errors.Is(err, programfiles.ErrMismatch) {
		t.Fatalf("the earlier folder proved against the new pin: %v", err)
	}
}

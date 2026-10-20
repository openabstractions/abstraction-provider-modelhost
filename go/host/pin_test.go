package host

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/fileid"
	"github.com/openabstractions/abstraction-identity/go/privatedir"
)

func TestBundledEngineChecksItsOwnProcessBeforeOpeningArchive(t *testing.T) {
	base := t.TempDir()
	pin := reviewedChatPin()
	archive := filepath.Join(base, pin.Bundle.Name)
	root, record := filepath.Join(base, "engine"), filepath.Join(base, "record")
	files := programfiles.NewVerifier(programfiles.Options{})
	want := programfiles.RefuseElevated()
	for _, tc := range []struct {
		name    string
		install func(context.Context, *programfiles.Verifier, EnginePin, string, string, string) (string, error)
	}{
		{"install", InstallBundledEngine},
		{"restore", RestoreBundledEngine},
	} {
		t.Run(tc.name, func(t *testing.T) {
			program, err := tc.install(t.Context(), files, pin, archive, root, record)
			if program != "" {
				t.Fatalf("failed archive returned program %s", program)
			}
			if want != nil {
				if !errors.Is(err, programfiles.ErrArchive) || err.Error() != want.Error() {
					t.Fatalf("bundle installer = %v, want caller refusal %v", err, want)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("ordinary process did not reach missing bundle: %v", err)
			}
			if entries, err := os.ReadDir(base); err != nil || len(entries) != 0 {
				t.Fatalf("bundle installer changed the fixture folder: %v %v", entries, err)
			}
		})
	}
}

func TestRuntimeReleaseInputMatchesProviderPin(t *testing.T) {
	data, err := os.ReadFile(privateInput(t, "..", "..", "..", "..", "monitor", "internal", "setup", "vc_runtime_asset.json"))
	if err != nil {
		t.Fatal(err)
	}
	var asset struct {
		Runtime struct {
			Name, Version, Folder string
			Files                 []struct {
				Path   string `json:"path"`
				Size   int64  `json:"size_bytes"`
				SHA256 string `json:"sha256"`
			}
		}
	}
	if err := json.Unmarshal(data, &asset); err != nil {
		t.Fatal(err)
	}
	pin := reviewedChatPin().Runtime
	if asset.Runtime.Name != pin.Name || asset.Runtime.Version != pin.Version || asset.Runtime.Folder != pin.Folder || len(asset.Runtime.Files) != len(pin.Files) {
		t.Fatal("runtime release input differs from the provider pin")
	}
	for index, file := range pin.Files {
		got := asset.Runtime.Files[index]
		if got.Path != file.Path || got.Size != file.Size || got.SHA256 != file.SHA256 {
			t.Fatalf("runtime release member %s differs from the provider pin", file.Path)
		}
	}
}

func TestBareContentDigestGrammar(t *testing.T) {
	good := strings.Repeat("a", 64)
	for _, value := range []string{good, "", good[:63], good + "a", strings.ToUpper(good), strings.Repeat("g", 64), "sha256:" + good, " " + good} {
		pin := EnginePin{Release: "test", Program: "engine.exe", Files: []programfiles.File{{Path: "engine.exe", Size: 1, SHA256: good}}}
		pin.Bundle.Name, pin.Bundle.Size, pin.Bundle.SHA256 = "bundle.zip", 1, value
		err := pin.valid()
		if (err == nil) != (value == good) {
			t.Fatalf("bundle content digest %q: %v", value, err)
		}
	}
}

// VISION 2026-10-01: this provider launches only the pinned llama.cpp
// release. An engine path outside the pin is refused with engine:none before
// any lease is asked for, and nothing starts.
func TestAnEngineOutsideThePinIsRefusedBeforeTheLease(t *testing.T) {
	leases := newFakeLeases()
	h := composed(t, leases, func(o *Options) {
		o.Engine = Engine{Program: engineProgram(t), Ready: testReady(t), Sockets: socketFolder(t)}
	})
	_, err := h.Ensure(context.Background(), "tiny:1b")
	if WordOf(err) != NoEngine {
		t.Fatalf("an unpinned engine: %v, wanted %s", err, NoEngine)
	}
	if acquires, _, _ := leases.counts(); acquires != 0 || h.Loaded("tiny:1b") {
		t.Fatalf("an unpinned engine took %d leases, loaded=%v", acquires, h.Loaded("tiny:1b"))
	}
}

// copiedEngine is the stand-in engine copied into a folder of its own, under
// a pin of that copy.
func copiedEngine(t *testing.T) Engine {
	t.Helper()
	source := engineProgram(t)
	raw, err := os.ReadFile(source)
	if err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(t.TempDir(), filepath.Base(source))
	if err := os.WriteFile(program, raw, 0o755); err != nil {
		t.Fatal(err)
	}
	e := pinnedEngine(t)
	e.Program = program
	e.Pin = fakePin(t, program)
	return e
}

// An engine folder that differs from the pin in any file is refused before
// the lease: a planted file beside the program (Windows loads a DLL found
// there) and a program whose bytes changed.
func TestAnEngineFolderThatDiffersFromThePinIsRefused(t *testing.T) {
	cases := map[string]func(t *testing.T, e Engine){
		"extra file": func(t *testing.T, e Engine) {
			if err := os.WriteFile(filepath.Join(filepath.Dir(e.Program), "ggml-planted.dll"), []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
		},
		"changed program": func(t *testing.T, e Engine) {
			raw, err := os.ReadFile(e.Program)
			if err != nil {
				t.Fatal(err)
			}
			raw[len(raw)-1] ^= 0xff
			if err := os.WriteFile(e.Program, raw, 0o755); err != nil {
				t.Fatal(err)
			}
		},
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			e := copiedEngine(t)
			change(t, e)
			leases := newFakeLeases()
			h := composed(t, leases, func(o *Options) { o.Engine = e })
			_, err := h.Ensure(context.Background(), "tiny:1b")
			if WordOf(err) != NoEngine || !strings.Contains(err.Error(), "not the pinned llama.cpp") {
				t.Fatalf("%s: %v, wanted %s naming the pin", name, err, NoEngine)
			}
			if acquires, _, _ := leases.counts(); acquires != 0 {
				t.Fatalf("%s: took %d leases", name, acquires)
			}
		})
	}
}

// The pinned folder loads, and the same folder answers again after an unload.
func TestThePinnedEngineFolderLoads(t *testing.T) {
	requireEnginePeer(t)
	h := composed(t, newFakeLeases(), func(o *Options) { o.Engine = copiedEngine(t) })
	base, err := h.Ensure(context.Background(), "tiny:1b")
	if err != nil {
		t.Fatal(err)
	}
	if answer := answered(t, h, base); !strings.Contains(answer, "tiny:1b") {
		t.Fatalf("the pinned engine answered %q", answer)
	}
	h.Unload("tiny:1b", "test")
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatalf("the second load: %v", err)
	}
}

// llama.cpp's backend loader also loads ggml-*.dll from the working
// directory, so the engine runs in its own proven folder (b10825 review,
// condition 1).
func TestTheEngineRunsInItsProvenFolder(t *testing.T) {
	requireEnginePeer(t)
	e := copiedEngine(t)
	cwdFile := filepath.Join(t.TempDir(), "cwd")
	e.fixture = []string{"--fake-cwd-file", cwdFile}
	h := composed(t, newFakeLeases(), func(o *Options) { o.Engine = e })
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(cwdFile)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := filepath.EvalSymlinks(string(raw))
	want, _ := filepath.EvalSymlinks(filepath.Dir(e.Program))
	if !strings.EqualFold(filepath.Clean(got), filepath.Clean(want)) {
		t.Fatalf("the engine ran in %s, wanted its folder %s", got, want)
	}
}

// The pins are OA's reviewed b13171 Windows Vulkan and Linux CPU builds: no
// other platform launches an engine.
func TestThePinnedReleaseIsTheReviewedB13122(t *testing.T) {
	pin, ok := PinnedEngine("windows", "amd64")
	if !ok || pin.Release != "b13171-oa.1" {
		t.Fatalf("windows/amd64 pin = %+v, %v", pin.Release, ok)
	}
	linux, ok := PinnedEngine("linux", "amd64")
	if !ok || linux.Release != "b13171-oa.1" || linux.Review != "research/security-reviews/llama.cpp-b13171-linux-cpu-x64.md" {
		t.Fatalf("linux/amd64 pin = %+v, %v", linux.Release, ok)
	}
	if err := linux.valid(); err != nil {
		t.Fatal(err)
	}
	for _, platform := range [][2]string{{"darwin", "arm64"}, {"windows", "arm64"}} {
		if _, ok := PinnedEngine(platform[0], platform[1]); ok {
			t.Fatalf("%s/%s has a pin and no review", platform[0], platform[1])
		}
	}
	if err := pin.valid(); err != nil {
		t.Fatal(err)
	}
	// The archive is OA's build ZIP: the programs, libraries and licence text
	// its build recipe names (testdata/pinned-build.json), and nothing else.
	if pin.Archive != "llama-b13171-oa.1-build-win-vulkan-x64.zip" || pin.ArchiveURL != "" || pin.ArchiveSize <= 0 {
		t.Fatalf("archive pin %s %q %d", pin.Archive, pin.ArchiveURL, pin.ArchiveSize)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "pinned-build.json"))
	if err != nil {
		t.Fatal(err)
	}
	var recipe struct {
		Build struct {
			Outputs  []string `json:"outputs"`
			Licences []struct {
				Name string `json:"name"`
			} `json:"licences"`
		} `json:"build"`
	}
	if err := json.Unmarshal(raw, &recipe); err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(recipe.Build.Outputs)
	for _, l := range recipe.Build.Licences {
		want = append(want, l.Name)
	}
	slices.Sort(want)
	var got []string
	for _, f := range pin.Files {
		got = append(got, f.Path)
	}
	slices.Sort(got)
	if !slices.Equal(got, want) {
		t.Fatalf("kept files %v, the recipe builds %v", got, want)
	}
	for _, name := range []string{"ggml-rpc-server.exe", "ggml-rpc.dll", "llama-cli.exe", "llama.exe", "libomp.dll"} {
		if kept(pin, name) {
			t.Fatalf("%s is kept; OA's build makes only llama-server", name)
		}
	}
}

func kept(pin EnginePin, name string) bool {
	for _, f := range pin.Files {
		if f.Path == name {
			return true
		}
	}
	return false
}

// testArchive writes a ZIP of entries and returns its path and a pin that
// keeps keep and excludes the rest.
func testArchive(t *testing.T, entries map[string]string, keep ...string) (string, EnginePin) {
	t.Helper()
	var buf bytes.Buffer
	w := zip.NewWriter(&buf)
	names := make([]string, 0, len(entries))
	for name := range entries {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		f, err := w.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write([]byte(entries[name])); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "engine.zip")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	pin := EnginePin{Release: "test", Archive: "engine.zip", ArchiveSize: int64(buf.Len()),
		ArchiveSHA256: hex.EncodeToString(sum[:]), Program: keep[0]}
	for _, name := range names {
		keepIt := false
		for _, k := range keep {
			keepIt = keepIt || k == name
		}
		if !keepIt {
			pin.Excluded = append(pin.Excluded, name)
			continue
		}
		digest := sha256.Sum256([]byte(entries[name]))
		pin.Files = append(pin.Files, programfiles.File{Path: name, Size: int64(len(entries[name])), SHA256: hex.EncodeToString(digest[:])})
	}
	return path, pin
}

type bundleEntry struct {
	name string
	body string
	mode os.FileMode
}

func testBundle(t *testing.T, pin *EnginePin, entries ...bundleEntry) string {
	t.Helper()
	var buf bytes.Buffer
	w := zip.NewWriter(&buf)
	for _, e := range entries {
		h := &zip.FileHeader{Name: e.name, Method: zip.Store}
		h.SetMode(e.mode)
		f, err := w.CreateHeader(h)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write([]byte(e.body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "bundle.zip")
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	pin.Bundle = EngineBundle{Name: "bundle.zip", Size: int64(buf.Len()), SHA256: hex.EncodeToString(sum[:])}
	return path
}

func testBundleFiles() []bundleEntry {
	return []bundleEntry{{"ggml.dll", "library", 0o644}, {"llama-server.exe", "server", 0o644}}
}

func folderNames(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	return names
}

func testRecordState(t *testing.T, root string) string {
	t.Helper()
	folder, err := fileid.Resolve(context.Background(), fileid.Self, root, fileid.Options{})
	if err != nil {
		t.Fatal(err)
	}
	state := filepath.Join(folder.Path(), "state")
	if err := privatedir.Make(state); err != nil {
		t.Fatal(err)
	}
	return state
}

var testEntries = map[string]string{"llama-server.exe": "server", "ggml.dll": "library", "llama-cli.exe": "tool"}

// Install stages the kept entries of the pinned archive and nothing else,
// then proves and records the folder.
func TestInstallEngineStagesOnlyThePinnedFiles(t *testing.T) {
	skipElevatedInstall(t)
	archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	dir := filepath.Join(t.TempDir(), "engine")
	record := filepath.Join(testRecordState(t, t.TempDir()), "engine.files")
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	program, err := InstallEngine(context.Background(), v, pin, archive, dir, record)
	if err != nil {
		t.Fatal(err)
	}
	if program != filepath.Join(dir, "llama-server.exe") {
		t.Fatalf("program %s", program)
	}
	if got := strings.Join(folderNames(t, dir), ","); got != "ggml.dll,llama-server.exe" {
		t.Fatalf("staged %s", got)
	}
	if _, err := os.Stat(record); err != nil {
		t.Fatalf("no record: %v", err)
	}
	e := Engine{Program: program, Pin: pin, Record: record, Files: v}
	if err := e.present(context.Background()); err != nil {
		t.Fatalf("the installed folder: %v", err)
	}
}

func TestInstallBundledEngineProvesInputEvenWhenFolderAlreadyMatches(t *testing.T) {
	skipElevatedInstall(t)
	_, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	bundle := testBundle(t, &pin, testBundleFiles()...)
	dir := filepath.Join(t.TempDir(), "engine")
	record := filepath.Join(t.TempDir(), "state", "engine.files")
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	program, err := InstallBundledEngine(context.Background(), v, pin, bundle, dir, record)
	if err != nil {
		t.Fatal(err)
	}
	if program != filepath.Join(dir, pin.Program) {
		t.Fatalf("program %q", program)
	}
	if got := strings.Join(folderNames(t, dir), ","); got != "ggml.dll,llama-server.exe" {
		t.Fatalf("staged %s", got)
	}
	if _, err := InstallBundledEngine(context.Background(), v, pin, bundle, dir, record); err != nil {
		t.Fatalf("idempotent install: %v", err)
	}
	bad := filepath.Join(t.TempDir(), "another-bundle.zip")
	if err := os.WriteFile(bad, []byte("wrong bundle"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := InstallBundledEngine(context.Background(), v, pin, bad, dir, record); err == nil {
		t.Fatal("an already-proven folder hid the wrong bundle")
	}
	if got := strings.Join(folderNames(t, dir), ","); got != "ggml.dll,llama-server.exe" {
		t.Fatalf("refused bundle changed folder: %s", got)
	}
}

// A folder staged from the pin before the app-local runtime (the 24-file
// engine of 0.4.0 and the 1101b previews) no longer proves against the pin
// that carries it; installing the new bundle restages it and the engine then
// proves (review B2: without Replace the kit refused the full folder).
func TestInstallBundledEngineRestagesAFolderFromTheEarlierPin(t *testing.T) {
	skipElevatedInstall(t)
	_, old := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	oldBundle := testBundle(t, &old, testBundleFiles()...)
	dir := filepath.Join(t.TempDir(), "engine")
	record := filepath.Join(t.TempDir(), "state", "engine.files")
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	if _, err := InstallBundledEngine(context.Background(), v, old, oldBundle, dir, record); err != nil {
		t.Fatal(err)
	}
	updated := old
	runtimeBody := "runtime"
	digest := sha256.Sum256([]byte(runtimeBody))
	updated.Runtime = EngineRuntime{Name: "Microsoft Visual C++ 2015-2026 Redistributable (x64)", Version: "14.51.36231",
		Folder: "Microsoft.VC145.CRT", Files: []programfiles.File{{Path: "vcruntime140.dll", Size: int64(len(runtimeBody)), SHA256: hex.EncodeToString(digest[:])}}}
	newBundle := testBundle(t, &updated, append(testBundleFiles(), bundleEntry{"vcruntime140.dll", runtimeBody, 0o644})...)
	e := Engine{Program: filepath.Join(dir, updated.Program), Pin: updated, Record: record, Files: v}
	if err := e.present(context.Background()); err == nil {
		t.Fatal("the earlier pin's folder proved against the pin with the runtime")
	}
	program, err := InstallBundledEngine(context.Background(), v, updated, newBundle, dir, record)
	if runtime.GOOS != "windows" {
		if !errors.Is(err, programfiles.ErrArchive) || strings.Join(folderNames(t, dir), ",") != "ggml.dll,llama-server.exe" {
			t.Fatalf("the previous Unix tree was changed or the replacement was accepted: %v", err)
		}
		return
	}
	if err != nil {
		t.Fatalf("restaging the earlier pin's folder: %v", err)
	}
	if got := strings.Join(folderNames(t, dir), ","); got != "ggml.dll,llama-server.exe,vcruntime140.dll" {
		t.Fatalf("staged %s", got)
	}
	e.Program = program
	if err := e.present(context.Background()); err != nil {
		t.Fatalf("the restaged folder: %v", err)
	}
}

func TestInstallBundledEngineRefusesNonExactMembers(t *testing.T) {
	cases := map[string][]bundleEntry{
		"directory":      append(testBundleFiles(), bundleEntry{"unused/", "", os.ModeDir | 0o755}),
		"extra file":     append(testBundleFiles(), bundleEntry{"llama-cli.exe", "tool", 0o644}),
		"case duplicate": append(testBundleFiles(), bundleEntry{"GGML.dll", "library", 0o644}),
		"link":           append(testBundleFiles(), bundleEntry{"other", "target", os.ModeSymlink | 0o644}),
	}
	for name, entries := range cases {
		t.Run(name, func(t *testing.T) {
			_, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
			bundle := testBundle(t, &pin, entries...)
			dir := filepath.Join(t.TempDir(), "engine")
			record := filepath.Join(t.TempDir(), "engine.files")
			v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
			if _, err := InstallBundledEngine(context.Background(), v, pin, bundle, dir, record); err == nil {
				t.Fatal("non-exact bundle was installed")
			}
			if _, err := os.Stat(dir); !os.IsNotExist(err) {
				t.Fatalf("refused bundle left folder: %v", err)
			}
		})
	}
}

func TestBundledEnginePinNamesOnlyABasename(t *testing.T) {
	skipElevatedInstall(t)
	_, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	bundle := testBundle(t, &pin, testBundleFiles()...)
	pin.Bundle.Name = "../bundle.zip"
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	if _, err := InstallBundledEngine(context.Background(), v, pin, bundle,
		filepath.Join(t.TempDir(), "engine"), filepath.Join(t.TempDir(), "engine.files")); err == nil ||
		!strings.Contains(err.Error(), "one basename") {
		t.Fatalf("bundle path in public pin: %v", err)
	}
}

// Install refuses an archive other than the pinned one, a folder that holds
// anything, and an entry whose bytes differ from the pin, and leaves nothing
// of its own behind.
func TestInstallEngineRefusesAnythingOutsideThePin(t *testing.T) {
	skipElevatedInstall(t)
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	record := filepath.Join(t.TempDir(), "engine.files")
	t.Run("another archive", func(t *testing.T) {
		archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
		pin.ArchiveSHA256 = strings.Repeat("0", 64)
		dir := filepath.Join(t.TempDir(), "engine")
		if _, err := InstallEngine(context.Background(), v, pin, archive, dir, record); err == nil || !strings.Contains(err.Error(), "is not the pinned") {
			t.Fatalf("another archive: %v", err)
		}
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Fatalf("a refused archive left %s: %v", dir, err)
		}
	})
	t.Run("a folder that holds something", func(t *testing.T) {
		archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "other"), nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := InstallEngine(context.Background(), v, pin, archive, dir, record); err == nil || !strings.Contains(err.Error(), "not empty") {
			t.Fatalf("a used folder: %v", err)
		}
	})
	t.Run("an entry that differs from the pin", func(t *testing.T) {
		archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
		pin.Files[0].SHA256 = strings.Repeat("1", 64)
		dir := filepath.Join(t.TempDir(), "engine")
		if _, err := InstallEngine(context.Background(), v, pin, archive, dir, record); err == nil || !strings.Contains(err.Error(), "wanted") {
			t.Fatalf("a changed entry: %v", err)
		}
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Fatalf("a refused entry left %s: %v", dir, err)
		}
	})
}

// CheckEngine is the call's own proof against this platform's pin, for a
// configuring command: the stand-in engine is no pinned llama-server.
func TestCheckEngineRefusesAnUnpinnedProgram(t *testing.T) {
	err := CheckEngine(context.Background(), engineProgram(t), filepath.Join(t.TempDir(), "engine.files"))
	if err == nil {
		t.Fatal("the stand-in engine passed the platform's pin")
	}
	if !strings.Contains(err.Error(), "pinned") {
		t.Fatalf("the refusal %q does not name the pin", err)
	}
}

// RecordedEngine accepts only the folder the record names.
func TestRecordedEngineNamesOnlyTheInstalledFolder(t *testing.T) {
	skipElevatedInstall(t)
	archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	dir := filepath.Join(t.TempDir(), "engine")
	record := filepath.Join(testRecordState(t, t.TempDir()), "engine.files")
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	if _, err := InstallEngine(context.Background(), v, pin, archive, dir, record); err != nil {
		t.Fatal(err)
	}
	if err := RecordedEngine(record, dir); err != nil {
		t.Fatalf("the installed folder: %v", err)
	}
	if err := RecordedEngine(record, t.TempDir()); err == nil {
		t.Fatal("another folder matched the record")
	}
	if err := RecordedEngine(filepath.Join(t.TempDir(), "absent.files"), dir); err == nil {
		t.Fatal("a missing record was accepted")
	}
}

// OA_LLAMA_B10825_ZIP names a copy of the reviewed archive. The real pin
// installs from it, and the installed folder proves against the pin.
func TestInstallTheReviewedArchive(t *testing.T) {
	archive := os.Getenv("OA_LLAMA_B10825_ZIP")
	if archive == "" {
		t.Skip("OA_LLAMA_B10825_ZIP names no copy of llama-b10825-bin-win-vulkan-x64.zip")
	}
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	dir := filepath.Join(t.TempDir(), "llama.cpp-b10825")
	record := EngineRecord(t.TempDir(), reviewedChatPin())
	// The publisher's ZIP lacks the app-local Visual C++ runtime the pin
	// requires; the reviewed archive is refused before anything is staged.
	if _, err := InstallEngine(context.Background(), v, reviewedChatPin(), archive, dir, record); err == nil ||
		!strings.Contains(err.Error(), "lacks the Microsoft Visual C++") {
		t.Fatalf("install from the publisher archive = %v", err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("a refused archive left %s: %v", dir, err)
	}
}

// OA_LLAMA_B10825_BUNDLE names the deterministic reduced ZIP derived from the
// reviewed publisher archive. This installs its exact 27-file manifest (24 publisher files and the
// app-local Visual C++ runtime) without
// starting llama-server or any other executable.
func TestInstallTheReviewedBundle(t *testing.T) {
	bundle := os.Getenv("OA_LLAMA_B10825_BUNDLE")
	if bundle == "" {
		t.Skip("OA_LLAMA_B10825_BUNDLE names no reduced b10825 package ZIP")
	}
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	dir := filepath.Join(t.TempDir(), "llama.cpp-b10825")
	record := EngineRecord(t.TempDir(), reviewedChatPin())
	program, err := InstallBundledEngine(context.Background(), v, reviewedChatPin(), bundle, dir, record)
	if err != nil {
		t.Fatal(err)
	}
	want := len(reviewedChatPin().Files) + len(reviewedChatPin().Runtime.Files)
	if n := len(folderNames(t, dir)); n != want {
		t.Fatalf("staged %d files, wanted %d", n, want)
	}
	for _, f := range reviewedChatPin().Runtime.Files {
		if _, err := os.Stat(filepath.Join(dir, f.Path)); err != nil {
			t.Fatalf("the runtime file %s is not beside the engine: %v", f.Path, err)
		}
	}
	e := Engine{Program: program, Pin: reviewedChatPin(), Record: record, Files: v}
	if err := e.present(context.Background()); err != nil {
		t.Fatal(err)
	}
}

// A clean Windows has no Visual C++ runtime (llama-server exited 0xC0000135
// in Windows Sandbox). The pin carries the runtime files the publisher's
// imports name, app-locally: the engine folder holds them beside the kept
// files, the bundle proof requires them, and the published pin names them.
func TestThePinCarriesTheVisualCppRuntimeAppLocally(t *testing.T) {
	pin := reviewedChatPin()
	names := map[string]bool{}
	for _, f := range pin.Runtime.Files {
		names[f.Path] = true
		if kept(pin, f.Path) {
			t.Fatalf("%s is both a publisher file and a runtime file", f.Path)
		}
	}
	if len(names) != 3 || !names["vcruntime140.dll"] || !names["vcruntime140_1.dll"] || !names["msvcp140.dll"] ||
		pin.Runtime.Version == "" || pin.Runtime.Folder != "Microsoft.VC145.CRT" {
		t.Fatalf("runtime pin %+v", pin.Runtime)
	}
	folder := map[string]bool{}
	for _, f := range pin.manifest().Files {
		folder[f.Path] = true
	}
	if len(folder) != len(pin.Files)+len(pin.Runtime.Files) || !folder["vcruntime140.dll"] {
		t.Fatalf("the engine folder manifest has %d files", len(folder))
	}
	info := pin.Info()
	if len(info.Files) != len(folder) || len(info.Runtime.Files) != 3 || info.Runtime.Folder != pin.Runtime.Folder {
		t.Fatalf("published pin %+v", info.Runtime)
	}
	broken := pin
	broken.Runtime.Name = ""
	if err := broken.valid(); err == nil {
		t.Fatal("a runtime with no redistributable name is valid")
	}
}

package host

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
)

// reviewedChatPin is the bundled llama.cpp package's Windows x64 pin.
func reviewedChatPin() EnginePin {
	pin, ok := PinnedEngine("windows", "amd64")
	if !ok {
		panic("the bundled llama.cpp package has no Windows x64 build")
	}
	return pin
}

// reviewedVideoPin is the bundled stable-diffusion.cpp package's Windows x64
// pin.
func reviewedVideoPin() EnginePin {
	pin, ok := PinnedVideoEngine("windows", "amd64")
	if !ok {
		panic("the bundled stable-diffusion.cpp package has no Windows x64 build")
	}
	return pin
}

// writeEnginePackage writes m as the oa-engine.json of a new package folder
// and answers the folder.
func writeEnginePackage(t testing.TB, m *engine.EngineManifest) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, manifestFile), engine.Encode(m), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

// packageFiles are files as a manifest's build lists them.
func packageFiles(files []programfiles.File) []engine.PackageFile {
	out := []engine.PackageFile{}
	for _, f := range files {
		out = append(out, engine.PackageFile{Path: f.Path, Size: f.Size, SHA256: f.SHA256})
	}
	return out
}

// KIT-PK1, KIT-PK2: both bundled packages decode, name their kit binding and
// contract, and give the reviewed pins: OA's llama.cpp build (the 17 programs
// and libraries and llama.cpp's licence text, as adopters/llamacpp/
// build_native.py repin writes them from the build's receipt) with the
// three-file Visual C++ runtime and the installer's bundle, taking loans; and
// the 21 stable-diffusion.cpp files, taking none.
func TestBundledPackagesGiveTheReviewedPins(t *testing.T) {
	chat := reviewedChatPin()
	if chat.Release != "b13171-oa.3" || chat.Program != "llama-server.exe" || len(chat.Files) != 18 || len(chat.Runtime.Files) != 3 ||
		chat.Archive != "llama-b13171-oa.3-build-win-vulkan-x64.zip" || chat.ArchiveURL != "" ||
		chat.SourceCommit != "88405c1afe4557e6e90e078650d94d61a3a568aa" || chat.Bundle.Name != "llama-b13171-oa.3-win-vulkan-x64.zip" ||
		chat.Review != "research/security-reviews/llama.cpp-b13171-win-vulkan-x64.md" || len(chat.Excluded) != 0 || !chat.Loans {
		t.Fatalf("chat pin %+v", chat)
	}
	// b13171-oa.2 and later read a lazily read table from a lent model (the loan
	// fuzz suite's --lazy-mode cases); oa.1 ended after loading one.
	if !chat.LazyLoan {
		t.Fatal("the chat package does not state lazy_loan for windows-x64")
	}
	// b13171-oa.3 waits on a promised weights part's ready pipe.
	if !chat.Promise {
		t.Fatal("the chat package's weights part does not take the promise loan")
	}
	// The Linux ZIP is still the b13171-oa.1 build.
	if linux, ok := PinnedEngine("linux", "amd64"); !ok || linux.LazyLoan {
		t.Fatalf("the linux build states lazy_loan: %v %v", linux.LazyLoan, ok)
	}
	if got := bundledPackage()[chatPackage].Profile["slot_state"]; string(got) != `"target+draft-inline"` {
		t.Fatalf("chat package slot_state %s", got)
	}
	video := reviewedVideoPin()
	if video.Release != "master-843-462d675" || video.Program != "sd-server.exe" || len(video.Files) != 21 ||
		video.ArchiveSHA256 != "b9248856707de2e125538ede8a7dc71a9d800bba67e469e60881dae2a5a1c0a2" ||
		video.Review != videoReview || video.Bundle != (EngineBundle{}) || video.CarriesRuntime() || video.Loans {
		t.Fatalf("video pin %+v", video)
	}
	linux, ok := PinnedEngine("linux", "amd64")
	if !ok || linux.Release != "b13171-oa.3" || linux.Program != "llama-server" || len(linux.Files) != 2 ||
		linux.Bundle.Name != "llama-b13171-oa.1-linux-cpu-x64.zip" || linux.Review != "research/security-reviews/llama.cpp-b13171-linux-cpu-x64.md" {
		t.Fatalf("linux chat pin %+v, %v", linux, ok)
	}
	if _, ok := PinnedVideoEngine("linux", "amd64"); ok {
		t.Fatal("a video pin for linux/amd64")
	}
	for _, platform := range [][2]string{{"darwin", "arm64"}, {"windows", "arm64"}} {
		if _, ok := PinnedEngine(platform[0], platform[1]); ok {
			t.Fatalf("a chat pin for %v", platform)
		}
		if _, ok := PinnedVideoEngine(platform[0], platform[1]); ok {
			t.Fatalf("a video pin for %v", platform)
		}
	}
	// Each bundled manifest is its canonical encoding.
	for _, name := range []string{chatPackage, videoPackage, oaVideoPackage, oaMediaPackage} {
		data, err := bundledPackages.ReadFile("packages/" + name + "/" + manifestFile)
		if err != nil {
			t.Fatal(err)
		}
		if got := engine.Encode(bundledPackage()[name]); string(got) != string(data) {
			t.Fatalf("%s is not in its canonical encoding", name)
		}
	}
}

// KIT-PK1..PK3: a package folder's manifest is read with the generated
// reader; the weights part's first loan kind decides loans; a package with
// another kit, binding or contract, an unknown field or word, or a build
// that cannot be enforced is refused.
func TestEnginePackageFolderGivesItsPin(t *testing.T) {
	base := func() *engine.EngineManifest {
		m, err := engine.Decode(engine.Encode(bundledPackage()[chatPackage]))
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	m := base()
	m.Parts[0].Loans = []engine.LoanKind{engine.LoanKindDeviceVkNt, engine.LoanKindMapping}
	read, err := ReadEnginePackage(writeEnginePackage(t, m))
	if err != nil {
		t.Fatal(err)
	}
	pin, ok, err := KitPin(read, engine.KitLlamacpp, chatContract, "windows", "amd64")
	if err != nil || !ok || !pin.Loans || pin.Release != "b13171-oa.3" {
		t.Fatalf("pin %+v, %v, %v", pin, ok, err)
	}
	if linux, ok, err := KitPin(read, engine.KitLlamacpp, chatContract, "linux", "amd64"); !ok || err != nil || linux.Program != "llama-server" {
		t.Fatalf("the linux build: %+v, %v, %v", linux, ok, err)
	}
	if _, ok, err := KitPin(read, engine.KitLlamacpp, chatContract, "darwin", "arm64"); ok || err != nil {
		t.Fatalf("a darwin build: %v, %v", ok, err)
	}

	refused := map[string]func(*engine.EngineManifest){
		"kit":       func(m *engine.EngineManifest) { k := engine.KitSdcpp; m.Binding.Kit = &k },
		"binding":   func(m *engine.EngineManifest) { m.Binding.Kind, m.Binding.Reason = engine.EngineBindingKindOAIPC, "" },
		"inherited": func(m *engine.EngineManifest) { m.Binding.Kind = engine.EngineBindingKindHTTPInherited },
		"review":    func(m *engine.EngineManifest) { m.Builds[0].Review = "" },
		"contract":  func(m *engine.EngineManifest) { m.Serves = []string{videoContract} },
		"program":   func(m *engine.EngineManifest) { m.Builds[0].Program = "absent.exe" },
		"excluded":  func(m *engine.EngineManifest) { m.Builds[0].Excluded = append(m.Builds[0].Excluded, "llama.dll") },
	}
	for name, change := range refused {
		m := base()
		change(m)
		read, err := ReadEnginePackage(writeEnginePackage(t, m))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if _, _, err := KitPin(read, engine.KitLlamacpp, chatContract, "windows", "amd64"); err == nil {
			t.Fatalf("%s: a package the provider cannot launch gave a pin", name)
		}
	}

	encoded := string(engine.Encode(base()))
	for name, text := range map[string]string{
		"unknown field": strings.Replace(encoded, `"name":`, `"port": 8080, "name":`, 1),
		"unknown loan":  strings.Replace(encoded, `"path"`, `"writable"`, 1),
		"unknown kind":  strings.Replace(encoded, `"http-path"`, `"tcp"`, 1),
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, manifestFile), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ReadEnginePackage(dir); err == nil {
			t.Fatalf("%s: the reader accepted it", name)
		}
	}
	big := t.TempDir()
	if err := os.WriteFile(filepath.Join(big, manifestFile), make([]byte, engine.MaxManifestBytes+1), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadEnginePackage(big); err == nil || !strings.Contains(err.Error(), "larger than") {
		t.Fatalf("an oversized manifest: %v", err)
	}
}

// KIT-PK1 (ruling 2026-11-28 B): the reader refuses a reason with oa-ipc and
// a missing reason with http-inherited, http-path or loopback, as bad_value.
func TestManifestBindingReasonFollowsTheKind(t *testing.T) {
	for _, kind := range []engine.EngineBindingKind{engine.EngineBindingKindOAIPC, engine.EngineBindingKindHTTPInherited,
		engine.EngineBindingKindHTTPPath, engine.EngineBindingKindLoopback} {
		for _, reason := range []string{"", "a reason a person reads"} {
			m, err := engine.Decode(engine.Encode(bundledPackage()[chatPackage]))
			if err != nil {
				t.Fatal(err)
			}
			m.Binding.Kind, m.Binding.Reason = kind, reason
			_, err = ReadEnginePackage(writeEnginePackage(t, m))
			wantAccepted := (kind == engine.EngineBindingKindOAIPC) == (reason == "")
			if wantAccepted {
				if err != nil {
					t.Fatalf("%s with reason %q: %v", kind, reason, err)
				}
				continue
			}
			var refusal *engine.Refusal
			if !errors.As(err, &refusal) || refusal.Word != "bad_value" {
				t.Fatalf("%s with reason %q: %v, want bad_value", kind, reason, err)
			}
		}
	}
}

// Ruling 2026-11-28 I.1: each bundled package declares its binding, kit and
// recorded reason, and an http-path or http-inherited build names its review.
func TestEveryBundledPackageDeclaresItsBindingReason(t *testing.T) {
	want := map[string]struct {
		kind   engine.EngineBindingKind
		kit    engine.Kit
		reason string
	}{
		chatPackage: {engine.EngineBindingKindHTTPPath, engine.KitLlamacpp,
			"OA's llama-server binds its own socket path; E2's OA IPC package replaces it"},
		videoPackage: {engine.EngineBindingKindLoopback, engine.KitSdcpp,
			"the publisher's sd-server listens on TCP alone; OA's build is not installed here"},
		oaVideoPackage: {engine.EngineBindingKindHTTPInherited, engine.KitSdcpp,
			"sd-server serves its HTTP API until E2's sd.cpp package serves video@1 over OA IPC"},
		oaMediaPackage: {engine.EngineBindingKindOAIPC, engine.KitSdcpp, ""},
	}
	folders, err := bundledPackages.ReadDir("packages")
	if err != nil {
		t.Fatal(err)
	}
	if len(folders) != len(want) {
		t.Fatalf("%d bundled packages, the table names %d", len(folders), len(want))
	}
	for _, folder := range folders {
		w, ok := want[folder.Name()]
		if !ok {
			t.Fatalf("the bundled package %s is not in the table", folder.Name())
		}
		b := bundledPackage()[folder.Name()].Binding
		if b.Kind != w.kind || b.Kit == nil || *b.Kit != w.kit || b.Reason != w.reason {
			t.Fatalf("%s binding %+v", folder.Name(), b)
		}
		if b.Kind == engine.EngineBindingKindHTTPPath || b.Kind == engine.EngineBindingKindHTTPInherited {
			for _, build := range bundledPackage()[folder.Name()].Builds {
				if build.Review == "" {
					t.Fatalf("%s: an %s build without its review", folder.Name(), b.Kind)
				}
			}
		}
	}
	got := LaunchedEngineBindings(true, true, false)
	if len(got) != 2 || got[0].ID != "llamacpp" || got[0].Binding != "http-path" || got[0].BindingReason != want[chatPackage].reason ||
		got[1].ID != "sdcpp" || got[1].Binding != "loopback" || got[1].BindingReason != want[videoPackage].reason {
		t.Fatalf("launched bindings %+v", got)
	}
	if got := LaunchedEngineBindings(false, true, false); len(got) != 1 || got[0].ID != "sdcpp" {
		t.Fatalf("a video-only host states %+v", got)
	}
	// OA's sd-server, when it is the build launched, states its own binding.
	if got := LaunchedEngineBindings(false, true, true); len(got) != 1 || got[0].ID != "sdcpp" || got[0].Binding != "http-inherited" ||
		got[0].BindingReason != want[oaVideoPackage].reason {
		t.Fatalf("OA's video build states %+v", got)
	}
}

// testVideoPackagePin writes the bundled stable-diffusion.cpp package with
// one build of program for this platform and answers the pin the provider
// reads from that package's folder (KIT-PK1, KIT-PK2).
func testVideoPackagePin(t testing.TB, program programfiles.File) EnginePin {
	t.Helper()
	return testSdcppPackagePin(t, videoPackage, program)
}

// testSdcppPackagePin is testVideoPackagePin for the bundled package name:
// the publisher's (loopback) or OA's (http-inherited).
func testSdcppPackagePin(t testing.TB, name string, program programfiles.File) EnginePin {
	t.Helper()
	m, err := engine.Decode(engine.Encode(bundledPackage()[name]))
	if err != nil {
		t.Fatal(err)
	}
	system, arch := packagePlatform(runtime.GOOS, runtime.GOARCH)
	m.Version = "test"
	m.Builds = []engine.EngineBuild{{OS: system, Arch: arch, Backend: engine.EngineBackendCPU, Program: program.Path,
		Files: packageFiles([]programfiles.File{program}), Review: m.Builds[0].Review}}
	read, err := ReadEnginePackage(writeEnginePackage(t, m))
	if err != nil {
		t.Fatal(err)
	}
	pin, ok, err := KitPin(read, engine.KitSdcpp, videoContract, runtime.GOOS, runtime.GOARCH)
	if err != nil || !ok {
		t.Fatalf("the stand-in video package: %v, %v", ok, err)
	}
	return pin
}

// A package whose build declares device targets (EngineManifest
// builds[].targets) is refused before any lease or launch on a computer
// whose graphics lack them, with one sentence; the same package and engine
// run on a computer of that family. The targets are the package's data,
// read through the production manifest reader.
func TestEnginePackageTargetsRefuseAnotherGPUFamilyBeforeLaunch(t *testing.T) {
	skipElevatedInstall(t)
	m, err := engine.Decode(engine.Encode(bundledPackage()[chatPackage]))
	if err != nil {
		t.Fatal(err)
	}
	m.Builds[0].Targets = []string{"gfx9999"}
	read, err := ReadEnginePackage(writeEnginePackage(t, m))
	if err != nil {
		t.Fatal(err)
	}
	packaged, ok, err := KitPin(read, engine.KitLlamacpp, chatContract, "windows", "amd64")
	if err != nil || !ok || strings.Join(packaged.Targets, ",") != "gfx9999" {
		t.Fatalf("pin targets %v, %v, %v", packaged.Targets, ok, err)
	}
	archive, pin := testArchive(t, testEntries, "llama-server.exe", "ggml.dll")
	pin.Targets = packaged.Targets
	dir := filepath.Join(t.TempDir(), "engine")
	record := filepath.Join(testRecordState(t, t.TempDir()), "engine.files")
	v := programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})
	program, err := InstallEngine(t.Context(), v, pin, archive, dir, record)
	if err != nil {
		t.Fatal(err)
	}
	e := Engine{Program: program, Pin: pin, Record: record, Files: v,
		gpuFamilies: func() ([]string, error) { return []string{"gfx1151"}, nil }}
	err = e.present(t.Context())
	if WordOf(err) != GPUFamily || !strings.Contains(err.Error(), "llama.cpp "+pin.Release+" is built for other (gfx9999) graphics, and this computer has none.") {
		t.Fatalf("present on another family: %v", err)
	}
	if _, err := e.start("model.gguf", "", "", leaseGrant{}); WordOf(err) != GPUFamily {
		t.Fatalf("start on another family: %v", err)
	}
	e.gpuFamilies = func() ([]string, error) { return []string{"gfx9999"}, nil }
	if err := e.present(t.Context()); err != nil {
		t.Fatalf("present on the declared family: %v", err)
	}
}

// An engine package states its models' output token limit in its profile
// key output (architect ruling 49.10); a package that states none, or a
// value other than a positive integer, states no limit.
func TestPackageOutputReadsTheProfileKey(t *testing.T) {
	for _, c := range []struct {
		profile map[string]engine.Raw
		want    int64
	}{
		{map[string]engine.Raw{OutputProfileKey: "32768"}, 32768},
		{nil, 0},
		{map[string]engine.Raw{OutputProfileKey: "-1"}, 0},
		{map[string]engine.Raw{OutputProfileKey: `"8192"`}, 0},
	} {
		if got := PackageOutput(&engine.EngineManifest{Name: "fixture", Profile: c.profile}); got != c.want {
			t.Fatalf("profile %v: output %d, want %d", c.profile, got, c.want)
		}
	}
	if got := ChatOutput(); got != 0 {
		t.Fatalf("the bundled chat package states no output limit, read %d", got)
	}
}

// Every security review a bundled package's build names is in the
// repository, by the path the package gives (KIT-PK2): a review is the
// record a build is pinned by, and a name with no file proves nothing.
func TestEveryBundledPackageReviewIsInTheRepository(t *testing.T) {
	root := privateInput(t, "..", "..", "..", "..", "research", "security-reviews")
	folders, err := bundledPackages.ReadDir("packages")
	if err != nil {
		t.Fatal(err)
	}
	for _, folder := range folders {
		for _, build := range bundledPackage()[folder.Name()].Builds {
			if build.Review == "" {
				continue
			}
			rel, ok := strings.CutPrefix(build.Review, "research/security-reviews/")
			if !ok || strings.ContainsAny(rel, `/\`) {
				t.Fatalf("%s names the review %q outside research/security-reviews", folder.Name(), build.Review)
			}
			if info, err := os.Stat(filepath.Join(root, rel)); err != nil || !info.Mode().IsRegular() {
				t.Fatalf("%s names the review %s, which is not in the repository: %v", folder.Name(), build.Review, err)
			}
		}
	}
}

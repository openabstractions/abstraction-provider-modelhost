package host

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
)

// An engine package's measured need outlives modelhostd for the same launch
// (RES-L9), and a launch of another model file reads none. A damaged record
// reads none and is replaced at the next measurement.
func TestPackageNeedIsKeptPerLaunch(t *testing.T) {
	state := t.TempDir()
	model := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(model, make([]byte, 88), 0o600); err != nil {
		t.Fatal(err)
	}
	pkg := &IPCPackage{Manifest: &engine.EngineManifest{Name: "llama-oa"}, Pin: EnginePin{Release: "b1"}, BuildFolder: "windows-x64-vulkan"}
	parts := map[string]PartSource{"model": {Model: "qwen", Path: model}}
	var reported []error
	report := func(err error) { reported = append(reported, err) }

	NewPackageNeeds(state, pkg, parts, nil, report).Measured("llama-oa", 530<<20)
	if got := NewPackageNeeds(state, pkg, parts, nil, report).Need("llama-oa"); got != 530<<20 {
		t.Fatalf("a restarted modelhostd reads %d bytes for the same launch; want 530 MiB", got)
	}
	if got := NewPackageNeeds(state, pkg, parts, map[string]string{"ctx": "8192"}, report).Need("llama-oa"); got != 0 {
		t.Fatalf("another launch's need read %d bytes", got)
	}
	if err := os.WriteFile(model, make([]byte, 99), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := NewPackageNeeds(state, pkg, parts, nil, report).Need("llama-oa"); got != 0 {
		t.Fatalf("a changed model file read the old need %d", got)
	}
	record := filepath.Join(state, "package-needs", "llama-oa.json")
	if err := os.WriteFile(record, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	needs := NewPackageNeeds(state, pkg, parts, nil, report)
	if got := needs.Need("llama-oa"); got != 0 || len(reported) != 1 {
		t.Fatalf("a damaged record read %d bytes, reports %v", got, reported)
	}
	needs.Measured("llama-oa", 600<<20)
	if got := needs.Need("llama-oa"); got != 600<<20 {
		t.Fatalf("the replaced record reads %d", got)
	}
}

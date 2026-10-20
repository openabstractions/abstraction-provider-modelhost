package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestServePreparesLocalDefaultForUNCState(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	dir := t.TempDir()
	t.Setenv("LOCALAPPDATA", dir)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	const remote = `\\unused.invalid\fixture\state`
	var out, diagnostics bytes.Buffer
	status := run([]string{"serve", "--endpoint", filepath.Join(dir, "modelhost.sock"),
		"--video-model", "unreviewed-fixture", "--home", dir, "--runtime-program", self,
		"--resource-endpoint", "fixture-resource", "--state", remote}, &out, &diagnostics, func(string) string { return "" })
	line := fmt.Sprintf("%q: provider state must be on this machine's own disk", remote)
	if status != 2 || strings.Count(diagnostics.String(), line) != 1 || !strings.Contains(diagnostics.String(), "no reviewed sdcpp video model set") {
		t.Fatalf("expected the local state check followed by the reviewed model check: status %d, %s", status, diagnostics.String())
	}
	state, err := statePath("")
	if err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(state); err != nil || !info.IsDir() {
		t.Fatal("local default state was not prepared", state, err)
	}
}

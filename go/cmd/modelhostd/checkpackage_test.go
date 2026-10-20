package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// check-package refuses a package folder that does not open, with its cause,
// and refuses misuse.
func TestCheckPackageRefusesAnUnopenablePackage(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "oa-engine.json"), []byte(`{"name":"x"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	var out, errs strings.Builder
	if code := run([]string{"check-package", "--package", dir}, &out, &errs, func(string) string { return "" }); code != 1 || !strings.Contains(errs.String(), "check-package:") {
		t.Fatalf("exit %d\n%s%s", code, out.String(), errs.String())
	}
	if code := run([]string{"check-package"}, &out, &errs, func(string) string { return "" }); code != 2 {
		t.Fatalf("no --package exits %d, want 2", code)
	}
}

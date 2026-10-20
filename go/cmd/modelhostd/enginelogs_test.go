package main

import (
	"bytes"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// engineLogNames are the files earlier releases of this provider kept.
var engineLogNames = []string{"llama-0123456789abcdef.log", "llama-0123456789abcdef.log.1", "sd-server.log", "sd-server.log.1"}

// link makes link a junction to target on Windows and a symbolic link
// elsewhere.
func link(t *testing.T, link, target string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		if out, err := exec.Command(filepath.Join(os.Getenv("SystemRoot"), "System32", "cmd.exe"), "/d", "/c", "mklink", "/J", link, target).CombinedOutput(); err != nil {
			t.Fatalf("mklink: %v %s", err, out)
		}
	} else if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Remove(link) })
}

func writeFiles(t *testing.T, dir string, names ...string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("prompt text"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

// The engine output files earlier releases kept go at start with one INFO
// record naming the count; other files stay, a linked file or folder is not
// followed, and a later start writes nothing (ruling 2026-11-24 engine
// output records 4).
func TestStartRemovesEarlierEngineLogs(t *testing.T) {
	state, outside := t.TempDir(), t.TempDir()
	logs := filepath.Join(state, "logs")
	writeFiles(t, logs, append([]string{"keep.txt"}, engineLogNames...)...)
	writeFiles(t, filepath.Join(outside, "folder"), "inner.log")
	link(t, filepath.Join(logs, "linked.log"), filepath.Join(outside, "folder"))
	var buf bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&buf, nil))
	removeEngineLogs(state, logger)
	for _, name := range engineLogNames {
		if _, err := os.Lstat(filepath.Join(logs, name)); !os.IsNotExist(err) {
			t.Fatalf("%s stays: %v", name, err)
		}
	}
	for _, kept := range []string{filepath.Join(logs, "keep.txt"), filepath.Join(outside, "folder", "inner.log")} {
		if _, err := os.Stat(kept); err != nil {
			t.Fatalf("%s: %v", kept, err)
		}
	}
	if lines := strings.Split(strings.TrimSpace(buf.String()), "\n"); len(lines) != 1 ||
		!strings.Contains(lines[0], `"level":"INFO"`) || !strings.Contains(lines[0], `"msg":"earlier engine logs removed"`) || !strings.Contains(lines[0], `"removed":4`) {
		t.Fatalf("records %q", buf.String())
	}
	buf.Reset()
	removeEngineLogs(state, logger)
	if buf.Len() != 0 {
		t.Fatalf("a later start wrote %q", buf.String())
	}

	// A logs folder that is a link is not followed.
	linked := t.TempDir()
	writeFiles(t, filepath.Join(outside, "target"), engineLogNames...)
	link(t, filepath.Join(linked, "logs"), filepath.Join(outside, "target"))
	removeEngineLogs(linked, logger)
	for _, name := range engineLogNames {
		if _, err := os.Stat(filepath.Join(outside, "target", name)); err != nil {
			t.Fatalf("followed the linked folder: %s %v", name, err)
		}
	}
	if buf.Len() != 0 {
		t.Fatalf("a linked folder wrote %q", buf.String())
	}

	// An emptied folder goes too.
	empty := t.TempDir()
	writeFiles(t, filepath.Join(empty, "logs"), "sd-server.log")
	removeEngineLogs(empty, logger)
	if _, err := os.Lstat(filepath.Join(empty, "logs")); !os.IsNotExist(err) {
		t.Fatalf("the emptied folder stays: %v", err)
	}
}

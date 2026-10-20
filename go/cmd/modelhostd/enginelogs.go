package main

import (
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
)

// removeEngineLogs removes the engine output files earlier releases kept in
// state's logs folder, llama-server's and sd-server's *.log and *.log.1,
// then the folder once empty. Engine output is now this provider's records
// (KIT-P2), and a prompt left in an orphaned file is the exposure the ruling
// of 2026-11-24 closes. A logs folder that is a link or junction is never
// followed, and only regular files go. One INFO record names the count.
func removeEngineLogs(state string, logger *slog.Logger) {
	dir := filepath.Join(state, "logs")
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() || info.Mode()&(os.ModeSymlink|os.ModeIrregular) != 0 {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	removed := 0
	var failed []error
	for _, entry := range entries {
		name := entry.Name()
		if !entry.Type().IsRegular() || !(strings.HasSuffix(name, ".log") || strings.HasSuffix(name, ".log.1")) {
			continue
		}
		if err := os.Remove(filepath.Join(dir, name)); err != nil {
			failed = append(failed, err)
			continue
		}
		removed++
	}
	//unchecked: a folder that still holds anything else stays
	_ = os.Remove(dir)
	if logger == nil || removed == 0 && len(failed) == 0 {
		return
	}
	attrs := []any{"removed", removed}
	if len(failed) > 0 {
		attrs = append(attrs, "error", errors.Join(failed...).Error())
	}
	logger.Info("earlier engine logs removed", attrs...)
}

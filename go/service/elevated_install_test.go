package service

import (
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// skipElevatedInstall skips a test that installs an archive when this
// process is elevated: programfiles.RefuseElevated refuses every archive
// install from an elevated process.
func skipElevatedInstall(t *testing.T) {
	t.Helper()
	if err := programfiles.RefuseElevated(); err != nil {
		t.Skipf("archive installs run only from a process that is not elevated (programfiles.RefuseElevated): %v", err)
	}
}

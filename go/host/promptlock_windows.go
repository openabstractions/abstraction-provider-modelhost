//go:build windows

package host

import (
	"os"

	"golang.org/x/sys/windows"
)

// tryLockSave takes f's exclusive lock without waiting; false while another
// handle, in this program or another, holds it.
func tryLockSave(f *os.File) bool {
	var overlapped windows.Overlapped
	return windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &overlapped) == nil
}

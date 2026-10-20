//go:build darwin || linux

package host

import (
	"os"

	"golang.org/x/sys/unix"
)

// tryLockSave takes f's exclusive lock without waiting; false while another
// open file, in this program or another, holds it.
func tryLockSave(f *os.File) bool {
	return unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB) == nil
}

//go:build !windows && !darwin && !linux

package host

import "os"

// tryLockSave has no lock here: every save counts as in progress, and the
// sweep leaves its file.
func tryLockSave(*os.File) bool { return false }

//go:build !windows

package host

import "syscall"

// setPreparePriority gives the engine process pid the lowest scheduling
// priority while background is set, and the default otherwise.
func setPreparePriority(pid int, background bool) error {
	nice := 0
	if background {
		nice = 19
	}
	return syscall.Setpriority(syscall.PRIO_PROCESS, pid, nice)
}

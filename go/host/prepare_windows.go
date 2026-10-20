//go:build windows

package host

import "golang.org/x/sys/windows"

// setPreparePriority puts the engine process pid at idle processor priority
// while background is set, and back at normal priority otherwise.
func setPreparePriority(pid int, background bool) error {
	process, err := windows.OpenProcess(windows.PROCESS_SET_INFORMATION, false, uint32(pid))
	if err != nil {
		return err
	}
	defer windows.CloseHandle(process)
	class := uint32(windows.NORMAL_PRIORITY_CLASS)
	if background {
		class = windows.IDLE_PRIORITY_CLASS
	}
	return windows.SetPriorityClass(process, class)
}

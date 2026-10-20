//go:build windows

package host

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The engine-process inspection the loan acceptance reads (architect
// rulings 2026-11-23, A, 0.9.0 row): the process's own command line and
// environment as the kernel holds them, every handle in its handle table
// with its object type and, for a file, its final path, and every mapped
// view with the file it maps.

var (
	ntdll                     = windows.NewLazySystemDLL("ntdll.dll")
	ntQueryInformationProcess = ntdll.NewProc("NtQueryInformationProcess")
	ntQueryObject             = ntdll.NewProc("NtQueryObject")
	psapi                     = windows.NewLazySystemDLL("psapi.dll")
	getMappedFileName         = psapi.NewProc("GetMappedFileNameW")
)

const (
	processBasicInformation         = 0
	processHandleInformation        = 51
	processCommandLineInformation   = 60
	objectTypeInformation           = 2
	statusInfoLengthMismatch        = 0xC0000004
	processParametersOffset         = 0x20  // PEB.ProcessParameters, x64
	parametersEnvironmentOffset     = 0x80  // RTL_USER_PROCESS_PARAMETERS.Environment, x64
	parametersEnvironmentSizeOffset = 0x3F0 // RTL_USER_PROCESS_PARAMETERS.EnvironmentSize, x64
	memImage                        = 0x1000000
	memMapped                       = 0x40000
)

// openedHandle is one entry of a process's handle table.
type openedHandle struct {
	Value  uintptr
	Type   string
	Access uint32
	// TypeIndex is the kernel's object type number, which names the type of
	// a handle this process cannot duplicate (an ETW registration).
	TypeIndex uint32
	// Path is a file handle's final path; empty for any other object and for
	// a file whose path the system does not give (a pipe, a console).
	Path string
}

func (h openedHandle) String() string {
	if h.Path != "" {
		return fmt.Sprintf("0x%x %s %#x %s", h.Value, h.Type, h.Access, h.Path)
	}
	return fmt.Sprintf("0x%x %s %#x", h.Value, h.Type, h.Access)
}

type processInspection struct {
	CommandLine string
	Environment []string
	Handles     []openedHandle
	// Mapped are the files the process's mapped views name.
	Mapped []string
}

func inspectProcess(pid int) (processInspection, error) {
	var out processInspection
	process, err := windows.OpenProcess(windows.PROCESS_QUERY_INFORMATION|windows.PROCESS_VM_READ|windows.PROCESS_DUP_HANDLE, false, uint32(pid))
	if err != nil {
		return out, err
	}
	defer windows.CloseHandle(process)
	if out.CommandLine, err = commandLine(process); err != nil {
		return out, fmt.Errorf("command line: %w", err)
	}
	if out.Environment, err = environment(process); err != nil {
		return out, fmt.Errorf("environment: %w", err)
	}
	if out.Handles, err = handleTable(process); err != nil {
		return out, fmt.Errorf("handles: %w", err)
	}
	if out.Mapped, err = mappedFiles(process); err != nil {
		return out, fmt.Errorf("mapped views: %w", err)
	}
	return out, nil
}

func queryProcess(process windows.Handle, class uintptr) ([]byte, error) {
	size := uint32(4096)
	for {
		buf := make([]byte, size)
		var need uint32
		status, _, _ := ntQueryInformationProcess.Call(uintptr(process), class, uintptr(unsafe.Pointer(&buf[0])), uintptr(size), uintptr(unsafe.Pointer(&need)))
		if status == 0 {
			return buf, nil
		}
		if uint32(status) != statusInfoLengthMismatch || need <= size && size >= 64<<20 {
			return nil, fmt.Errorf("NtQueryInformationProcess(%d): status %#x", class, uint32(status))
		}
		size = max(need, size*2)
	}
}

func unicodeString(buf []byte) string {
	length := binary.LittleEndian.Uint16(buf[0:2])
	pointer := binary.LittleEndian.Uint64(buf[8:16])
	base := uint64(uintptr(unsafe.Pointer(&buf[0])))
	start := pointer - base
	return utf16String(buf[start : start+uint64(length)])
}

func utf16String(b []byte) string {
	u := make([]uint16, len(b)/2)
	for i := range u {
		u[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return string(utf16.Decode(u))
}

func commandLine(process windows.Handle) (string, error) {
	buf, err := queryProcess(process, processCommandLineInformation)
	if err != nil {
		return "", err
	}
	return unicodeString(buf), nil
}

func readRemote(process windows.Handle, address uintptr, n int) ([]byte, error) {
	buf := make([]byte, n)
	var done uintptr
	if err := windows.ReadProcessMemory(process, address, &buf[0], uintptr(n), &done); err != nil || int(done) != n {
		return nil, fmt.Errorf("ReadProcessMemory at %#x: %v (%d of %d bytes)", address, err, done, n)
	}
	return buf, nil
}

func environment(process windows.Handle) ([]string, error) {
	var basic windows.PROCESS_BASIC_INFORMATION
	var need uint32
	status, _, _ := ntQueryInformationProcess.Call(uintptr(process), processBasicInformation, uintptr(unsafe.Pointer(&basic)), unsafe.Sizeof(basic), uintptr(unsafe.Pointer(&need)))
	if status != 0 {
		return nil, fmt.Errorf("ProcessBasicInformation: status %#x", uint32(status))
	}
	peb, err := readRemote(process, uintptr(unsafe.Pointer(basic.PebBaseAddress))+processParametersOffset, 8)
	if err != nil {
		return nil, err
	}
	parameters := uintptr(binary.LittleEndian.Uint64(peb))
	pointer, err := readRemote(process, parameters+parametersEnvironmentOffset, 8)
	if err != nil {
		return nil, err
	}
	size, err := readRemote(process, parameters+parametersEnvironmentSizeOffset, 8)
	if err != nil {
		return nil, err
	}
	n := int(binary.LittleEndian.Uint64(size))
	if n <= 0 || n > 16<<20 {
		return nil, fmt.Errorf("environment size %d", n)
	}
	block, err := readRemote(process, uintptr(binary.LittleEndian.Uint64(pointer)), n)
	if err != nil {
		return nil, err
	}
	var vars []string
	for _, v := range strings.Split(utf16String(block), "\x00") {
		if v != "" {
			vars = append(vars, v)
		}
	}
	return vars, nil
}

func handleTable(process windows.Handle) ([]openedHandle, error) {
	buf, err := queryProcess(process, processHandleInformation)
	if err != nil {
		return nil, err
	}
	// PROCESS_HANDLE_SNAPSHOT_INFORMATION: NumberOfHandles, Reserved, then
	// PROCESS_HANDLE_TABLE_ENTRY_INFO entries of 40 bytes on x64.
	count := binary.LittleEndian.Uint64(buf[0:8])
	const entry = 40
	var handles []openedHandle
	for i := uint64(0); i < count; i++ {
		e := buf[16+i*entry:]
		value := uintptr(binary.LittleEndian.Uint64(e[0:8]))
		access := binary.LittleEndian.Uint32(e[24:28])
		h := openedHandle{Value: value, Access: access, TypeIndex: binary.LittleEndian.Uint32(e[28:32])}
		var local windows.Handle
		if err := windows.DuplicateHandle(process, windows.Handle(value), windows.CurrentProcess(), &local, 0, false, windows.DUPLICATE_SAME_ACCESS); err != nil {
			h.Type = "(not duplicable)"
			handles = append(handles, h)
			continue
		}
		h.Type = objectType(local)
		if h.Type == "File" {
			if t, _ := windows.GetFileType(local); t == windows.FILE_TYPE_DISK {
				h.Path = finalPath(local)
			}
		}
		//unchecked: a duplicate this inspection made
		windows.CloseHandle(local)
		handles = append(handles, h)
	}
	// A handle this process could not duplicate takes the type name another
	// handle of the same type number showed.
	names := map[uint32]string{}
	for _, h := range handles {
		if !strings.HasPrefix(h.Type, "(") {
			names[h.TypeIndex] = h.Type
		}
	}
	for i, h := range handles {
		if h.Type == "(not duplicable)" {
			if name, ok := names[h.TypeIndex]; ok {
				handles[i].Type = name + " (not duplicable)"
			} else {
				handles[i].Type = fmt.Sprintf("type %d (not duplicable)", h.TypeIndex)
			}
		}
	}
	return handles, nil
}

func objectType(h windows.Handle) string {
	buf := make([]byte, 1024)
	var need uint32
	status, _, _ := ntQueryObject.Call(uintptr(h), objectTypeInformation, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), uintptr(unsafe.Pointer(&need)))
	if status != 0 {
		return "(unknown)"
	}
	return unicodeString(buf)
}

func finalPath(h windows.Handle) string {
	buf := make([]uint16, 1024)
	n, err := windows.GetFinalPathNameByHandle(h, &buf[0], uint32(len(buf)), 0)
	if err != nil || int(n) > len(buf) {
		return "(path unavailable)"
	}
	return windows.UTF16ToString(buf[:n])
}

func mappedFiles(process windows.Handle) ([]string, error) {
	seen := map[string]bool{}
	var files []string
	var address uintptr
	for {
		var info windows.MemoryBasicInformation
		if err := windows.VirtualQueryEx(process, address, &info, unsafe.Sizeof(info)); err != nil {
			break
		}
		if info.Type == memMapped || info.Type == memImage {
			name := make([]uint16, 1024)
			n, _, _ := getMappedFileName.Call(uintptr(process), info.BaseAddress, uintptr(unsafe.Pointer(&name[0])), uintptr(len(name)))
			if n > 0 {
				file := windows.UTF16ToString(name[:n])
				if !seen[file] {
					seen[file] = true
					files = append(files, file)
				}
			}
		}
		next := info.BaseAddress + info.RegionSize
		if next <= address {
			break
		}
		address = next
	}
	return files, nil
}

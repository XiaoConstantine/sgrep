//go:build darwin

package server

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"time"

	"golang.org/x/sys/unix"
)

// nativeProcessStart returns when pid started, from the kernel's process table.
func nativeProcessStart(pid int) (time.Time, error) {
	info, err := unix.SysctlKinfoProc("kern.proc.pid", pid)
	if err != nil {
		return time.Time{}, err
	}
	if int(info.Proc.P_pid) != pid {
		return time.Time{}, fmt.Errorf("process %d not found", pid)
	}
	return time.Unix(info.Proc.P_starttime.Sec, 0), nil
}

// nativeProcessArgs returns the arguments pid was started with.
func nativeProcessArgs(pid int) ([]string, error) {
	data, err := unix.SysctlRaw("kern.procargs2", pid)
	if err != nil {
		return nil, err
	}
	return parseProcArgs2(data)
}

// parseProcArgs2 reads the kern.procargs2 layout: the argument count, the
// executable path, padding, then each argument, all NUL-terminated.
func parseProcArgs2(data []byte) ([]string, error) {
	if len(data) < 4 {
		return nil, fmt.Errorf("process arguments are truncated")
	}
	count := int(binary.LittleEndian.Uint32(data))
	data = data[4:]
	end := bytes.IndexByte(data, 0)
	if end < 0 {
		return nil, fmt.Errorf("process arguments are truncated")
	}
	data = bytes.TrimLeft(data[end:], "\x00")
	args := make([]string, 0, count)
	for len(args) < count {
		end := bytes.IndexByte(data, 0)
		if end < 0 {
			return nil, fmt.Errorf("process arguments are truncated")
		}
		args = append(args, string(data[:end]))
		data = data[end+1:]
	}
	if len(args) == 0 {
		return nil, fmt.Errorf("process has no arguments")
	}
	return args, nil
}

//go:build linux

package server

import (
	"bytes"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

// linuxClockTicks is USER_HZ, the unit of process start times in /proc. It
// is 100 on every Linux architecture Go runs on. Were it not, the start time
// would not match the one ps printed, and processStartedAt would ask ps.
const linuxClockTicks = 100

// nativeProcessStart returns when pid started, as procps computes it: the
// boot time plus the start time /proc records in clock ticks since boot.
func nativeProcessStart(pid int) (time.Time, error) {
	stat, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return time.Time{}, err
	}
	ticks, err := parseProcStatStart(string(stat))
	if err != nil {
		return time.Time{}, err
	}
	system, err := os.ReadFile("/proc/stat")
	if err != nil {
		return time.Time{}, err
	}
	boot, err := parseProcStatBoot(string(system))
	if err != nil {
		return time.Time{}, err
	}
	return time.Unix(boot+int64(ticks/linuxClockTicks), 0), nil
}

// parseProcStatStart returns field 22 of /proc/<pid>/stat, the start time in
// clock ticks. The command name, field 2, is in parentheses and may itself
// hold spaces and parentheses, so fields are counted after its last ")".
func parseProcStatStart(stat string) (uint64, error) {
	end := strings.LastIndexByte(stat, ')')
	if end < 0 {
		return 0, fmt.Errorf("malformed process stat")
	}
	fields := strings.Fields(stat[end+1:])
	// fields[0] is field 3, the state.
	if len(fields) < 20 {
		return 0, fmt.Errorf("malformed process stat")
	}
	return strconv.ParseUint(fields[19], 10, 64)
}

// parseProcStatBoot returns the boot time in /proc/stat, in seconds since
// the epoch.
func parseProcStatBoot(stat string) (int64, error) {
	for _, line := range strings.Split(stat, "\n") {
		if value, ok := strings.CutPrefix(line, "btime "); ok {
			return strconv.ParseInt(strings.TrimSpace(value), 10, 64)
		}
	}
	return 0, fmt.Errorf("boot time not found")
}

// nativeProcessArgs returns the arguments pid was started with.
func nativeProcessArgs(pid int) ([]string, error) {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/cmdline")
	if err != nil {
		return nil, err
	}
	data = bytes.TrimRight(data, "\x00")
	if len(data) == 0 {
		return nil, fmt.Errorf("process has no arguments")
	}
	return strings.Split(string(data), "\x00"), nil
}

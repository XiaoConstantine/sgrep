package server

import (
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

// The kernel's view of this process must agree with what ps prints, since
// PID files hold the ps spelling of a start time.
func TestNativeProcessInspectionAgreesWithPS(t *testing.T) {
	pid := os.Getpid()
	identity := processStartIdentity(pid)
	if identity == "" {
		t.Skip("ps is unavailable")
	}
	if !processStartedAt(pid, identity) {
		t.Fatalf("processStartedAt(%d, %q) = false", pid, identity)
	}
	if processStartedAt(pid, "Thu Jan  1 00:00:00 1970") {
		t.Fatal("a process matched a start time that is not its own")
	}

	args, err := processArgs(pid)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(args, os.Args) {
		t.Fatalf("processArgs = %q, want %q", args, os.Args)
	}

	started, err := nativeProcessStart(pid)
	if err != nil {
		t.Skipf("no native process inspection: %v", err)
	}
	native, err := nativeProcessArgs(pid)
	if err != nil || !slices.Equal(native, os.Args) {
		t.Fatalf("nativeProcessArgs = %q, %v; want %q", native, err, os.Args)
	}
	// ps prints the layout below in the C and English locales; elsewhere
	// processStartedAt falls back to ps, which the check above covers.
	for _, name := range []string{"LC_ALL", "LC_TIME", "LANG"} {
		if value := os.Getenv(name); value != "" {
			// The language comes before any codeset, as in C.UTF-8.
			language, _, _ := strings.Cut(value, ".")
			if language != "C" && language != "POSIX" && !strings.HasPrefix(language, "en") {
				t.Skipf("%s=%s prints start times in another layout", name, value)
			}
			break
		}
	}
	printed, err := time.ParseInLocation(psStartLayout, identity, time.Local)
	if err != nil {
		t.Fatalf("ps printed the start time as %q: %v", identity, err)
	}
	// Some versions of ps on Linux derive the boot time from the uptime and
	// print a start time a second off the kernel's; processStartedAt then
	// takes the answer of ps.
	tolerance := time.Duration(0)
	if runtime.GOOS == "linux" {
		tolerance = time.Second
	}
	if difference := started.Sub(printed).Abs(); difference > tolerance {
		t.Fatalf("native start time %v, ps prints %q", started.Local().Format(psStartLayout), identity)
	}
}

//go:build linux

package server

import "testing"

func TestParseProcStat(t *testing.T) {
	// The command name holds spaces and a parenthesis; the start time is the
	// 22nd field.
	stat := "4242 (llama server) x) S 1 4242 4242 0 -1 4194560 1000 0 0 0 10 5 0 0 20 0 8 0 987654 1000000 500 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 3 0 0 0 0 0"
	ticks, err := parseProcStatStart(stat)
	if err != nil || ticks != 987654 {
		t.Fatalf("start = %d, %v; want 987654", ticks, err)
	}
	if _, err := parseProcStatStart("4242 (x) S 1 2 3"); err == nil {
		t.Fatal("a truncated stat line parsed")
	}
	boot, err := parseProcStatBoot("cpu  1 2 3\nbtime 1798761600\nprocesses 5\n")
	if err != nil || boot != 1798761600 {
		t.Fatalf("boot = %d, %v; want 1798761600", boot, err)
	}
	if _, err := parseProcStatBoot("cpu  1 2 3\n"); err == nil {
		t.Fatal("a stat file without btime parsed")
	}
}

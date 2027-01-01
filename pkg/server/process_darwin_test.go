//go:build darwin

package server

import (
	"slices"
	"testing"
)

func TestParseProcArgs2(t *testing.T) {
	// argc, executable path, padding, arguments, then the environment.
	data := []byte("\x03\x00\x00\x00/opt/bin/llama-server\x00\x00\x00\x00llama-server\x00--port\x008090\x00HOME=/Users/me\x00")
	args, err := parseProcArgs2(data)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"llama-server", "--port", "8090"}; !slices.Equal(args, want) {
		t.Fatalf("args = %q, want %q", args, want)
	}
	for _, truncated := range [][]byte{nil, []byte("\x03\x00"), []byte("\x03\x00\x00\x00/bin/x"), []byte("\x03\x00\x00\x00/bin/x\x00x\x00--port")} {
		if args, err := parseProcArgs2(truncated); err == nil {
			t.Errorf("parseProcArgs2(%q) = %q, want an error", truncated, args)
		}
	}
}

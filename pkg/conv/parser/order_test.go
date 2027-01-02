package parser

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

// Agents write several messages within one tick of their clock: the blocks of
// one answer, a tool's result and the answer that follows it. Some lines are
// written late, with the time of what they record. The turns a session was
// read as must keep their places and their text when lines of a later time
// are added to its file, or every later turn is stored, embedded and cited
// anew each time the file grows.
func TestTurnsKeepTheirPlacesAsASessionFileGrows(t *testing.T) {
	dir := t.TempDir()
	started := time.Date(2026, 5, 1, 10, 0, 0, 0, time.UTC)
	encode := func(value any) []byte {
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		return append(encoded, '\n')
	}
	formats := []struct {
		parser Parser
		line   func(i int, role, stamp, text string) []byte
	}{
		{NewClaudeParserWithPath(dir), func(i int, role, stamp, text string) []byte {
			return encode(map[string]any{
				"sessionId": "claude-session", "type": role, "uuid": fmt.Sprintf("uuid-%d", i), "timestamp": stamp, "cwd": "/repo",
				"message": map[string]any{"role": role, "content": text},
			})
		}},
		{NewCodexParserWithPath(dir), func(i int, role, stamp, text string) []byte {
			if i == 0 {
				return encode(map[string]any{"timestamp": stamp, "type": "session_meta", "payload": map[string]any{"id": "codex-session", "cwd": "/repo"}})
			}
			return encode(map[string]any{"timestamp": stamp, "type": "message", "payload": map[string]any{"role": role, "content": text}})
		}},
	}
	const (
		lateUntil = 150 // lines among which some are written late
		lines     = 450
	)
	for _, format := range formats {
		t.Run(string(format.parser.AgentType()), func(t *testing.T) {
			rng := rand.New(rand.NewSource(5))
			path := filepath.Join(t.TempDir(), "session.jsonl")
			file, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = file.Close() }()

			var before []conv.Turn
			tick, ties, late := 10, 0, 0
			for i := 0; i < lines; i++ {
				// The clock moves on for one message in three.
				if rng.Intn(3) == 0 {
					tick++
				} else {
					ties++
				}
				at := tick
				if i > 0 && i < lateUntil && rng.Intn(5) == 0 {
					at -= 2 + rng.Intn(4)
					late++
				}
				role := "user"
				if rng.Intn(5) < 3 {
					role = "assistant"
				}
				stamp := started.Add(time.Duration(at) * time.Second).Format(time.RFC3339)
				if _, err := file.Write(format.line(i, role, stamp, fmt.Sprintf("%s message %d", role, i))); err != nil {
					t.Fatal(err)
				}
				sessions, err := format.parser.Parse(path)
				if err != nil {
					t.Fatal(err)
				}
				if len(sessions) > 1 {
					t.Fatalf("%d sessions", len(sessions))
				}
				var turns []conv.Turn
				if len(sessions) == 1 {
					turns = sessions[0].Turns
				}
				// A line of no earlier time than the lines before it adds to
				// the end. The last turn read before may have been waiting
				// for its answer; every turn before that one is finished.
				if i >= lateUntil {
					for n := 0; n < len(before)-1; n++ {
						if n >= len(turns) {
							t.Fatalf("after message %d, %d turns are left of %d", i, len(turns), len(before))
						}
						if !reflect.DeepEqual(turns[n], before[n]) {
							t.Fatalf("after message %d, turn %d changed:\n  was %+v\n   is %+v", i, n, before[n], turns[n])
						}
					}
				}
				before = turns
			}
			if len(before) < 100 || ties < 100 || late < 10 {
				t.Fatalf("%d turns, %d messages of the time of the one before, %d written late: too few to tell", len(before), ties, late)
			}
		})
	}
}

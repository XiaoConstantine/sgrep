package parser

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

// canonicalSessions prints sessions so that two parses of a file compare
// equal whatever order they return its sessions in.
func canonicalSessions(t *testing.T, sessions []*conv.Session, err error) string {
	t.Helper()
	if err != nil {
		return "error: " + err.Error()
	}
	sorted := append([]*conv.Session(nil), sessions...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].ID < sorted[j].ID })
	encoded, err := json.Marshal(sorted)
	if err != nil {
		t.Fatal(err)
	}
	return string(encoded)
}

// sessionLines returns the lines of a made-up session file of one agent:
// valid lines of every kind the parser reads, lines it skips, lines that are
// not JSON, and empty lines. Timestamps repeat, so that the order the parsers
// sort messages into depends on the order of the lines.
func sessionLines(rng *rand.Rand, agent conv.AgentType, count int) []string {
	started := time.Date(2026, 5, 1, 10, 0, 0, 0, time.UTC)
	stamp := func() string {
		return started.Add(time.Duration(rng.Intn(count/2+1)) * time.Second).Format(time.RFC3339)
	}
	words := strings.Fields("deploy the parser then read ```go\nfunc main() {}\n``` rollback cache 東京 schema ```sh\nmake\n```")
	text := func() string {
		n := 1 + rng.Intn(8)
		parts := make([]string, n)
		for i := range parts {
			parts[i] = words[rng.Intn(len(words))]
		}
		return strings.Join(parts, " ")
	}
	encode := func(value any) string {
		encoded, err := json.Marshal(value)
		if err != nil {
			panic(err)
		}
		return string(encoded)
	}
	content := func() any {
		switch rng.Intn(4) {
		case 0:
			return text()
		case 1:
			return []any{map[string]any{"type": "text", "text": text()}, map[string]any{"type": "tool_use", "input": strings.Repeat("x", rng.Intn(300))}, map[string]any{"type": "text", "text": text()}}
		case 2:
			return []any{map[string]any{"type": "tool_result", "content": strings.Repeat("output ", rng.Intn(200))}}
		}
		return []any{map[string]any{"type": "text", "text": "  " + text() + " "}}
	}
	roles := []string{"user", "assistant", "assistant", "user", "system", "toolResult"}

	var lines []string
	var ids []string
	for i := 0; i < count; i++ {
		switch rng.Intn(14) {
		case 0:
			lines = append(lines, "")
			continue
		case 1:
			lines = append(lines, `{"type": "message", "broken`)
			continue
		case 2:
			lines = append(lines, `[1, 2, 3]`)
			continue
		}
		role := roles[rng.Intn(len(roles))]
		switch agent {
		case conv.AgentClaudeCode:
			// The agent's own records, some with a copy of a message.
			switch rng.Intn(10) {
			case 0:
				lines = append(lines, encode(map[string]any{
					"type": "api-request-blob", "sessionId": fmt.Sprintf("session-%d", rng.Intn(3)), "hash": fmt.Sprintf("hash-%d", i),
					"message": map[string]any{"role": role, "content": content()},
				}))
				continue
			case 1:
				lines = append(lines, encode(map[string]any{"type": "mode", "sessionId": fmt.Sprintf("session-%d", rng.Intn(3)), "mode": "default"}))
				continue
			}
			message := map[string]any{
				"sessionId":   fmt.Sprintf("session-%d", rng.Intn(3)),
				"type":        role,
				"uuid":        fmt.Sprintf("uuid-%d", i),
				"timestamp":   stamp(),
				"cwd":         fmt.Sprintf("/repo/%d", rng.Intn(2)),
				"version":     fmt.Sprintf("2.%d", rng.Intn(3)),
				"gitBranch":   "main",
				"isSidechain": rng.Intn(5) == 0,
				"message":     map[string]any{"role": role, "content": content()},
			}
			if rng.Intn(3) != 0 {
				message["parentUuid"] = fmt.Sprintf("uuid-%d", rng.Intn(i+1))
			}
			if rng.Intn(12) == 0 {
				message["timestamp"] = 17 // not a string: the line is skipped
			}
			lines = append(lines, encode(message))
		case conv.AgentCodexCLI:
			entry := map[string]any{"timestamp": stamp()}
			switch rng.Intn(6) {
			case 0:
				entry["type"] = "session_meta"
				entry["payload"] = map[string]any{"id": fmt.Sprintf("codex-%d", rng.Intn(2)), "cwd": "/repo/codex", "model_provider": "openai", "git": map[string]any{"branch": "main", "commit_hash": "abc"}}
			case 1:
				entry["type"] = "message"
				entry["payload"] = map[string]any{"role": role, "content": text()}
			case 2:
				entry["type"] = "event_msg"
				entry["payload"] = map[string]any{"type": "token_count", "blob": strings.Repeat("y", rng.Intn(400))}
			case 3:
				entry["type"] = "response_item"
				entry["payload"] = map[string]any{"type": "function_call_output", "output": strings.Repeat("z", rng.Intn(400))}
			default:
				entry["type"] = "response_item"
				entry["payload"] = map[string]any{"type": "message", "role": role, "content": []any{map[string]any{"type": "output_text", "text": text()}, map[string]any{"type": "output_text", "text": ""}, map[string]any{"type": "output_text", "text": text()}}}
			}
			lines = append(lines, encode(entry))
		default: // pi
			if i == 0 || rng.Intn(40) == 0 {
				lines = append(lines, encode(map[string]any{"type": "session", "version": 1, "id": fmt.Sprintf("pi-%d", rng.Intn(2)), "timestamp": stamp(), "cwd": "/repo/pi"}))
				continue
			}
			id := fmt.Sprintf("entry-%d", i)
			entry := map[string]any{"type": "message", "id": id, "timestamp": stamp(), "message": map[string]any{"role": role, "content": content()}}
			if len(ids) > 0 {
				// Mostly the entry before, sometimes an earlier one: a branch.
				parent := ids[len(ids)-1]
				if rng.Intn(6) == 0 {
					parent = ids[rng.Intn(len(ids))]
				}
				entry["parentId"] = parent
			}
			if rng.Intn(10) == 0 {
				entry["type"] = "model_change"
				delete(entry, "message")
			}
			ids = append(ids, id)
			lines = append(lines, encode(entry))
		}
	}
	return lines
}

func followedParsers(dir string) []Parser {
	return []Parser{NewClaudeParserWithPath(dir), NewCodexParserWithPath(dir), NewPiMonoParserWithPath(dir)}
}

// A Follower must return for a file what the parser returns for it, however
// the file came to hold what it holds: by growing a few bytes at a time, with
// cuts in the middle of lines, by being cut short, replaced, or changed in
// the part that was read before.
func TestFollowerReturnsWhatTheParserReturns(t *testing.T) {
	for _, p := range followedParsers(t.TempDir()) {
		for seed := int64(1); seed <= 4; seed++ {
			t.Run(fmt.Sprintf("%s/%d", p.AgentType(), seed), func(t *testing.T) {
				rng := rand.New(rand.NewSource(seed))
				path := filepath.Join(t.TempDir(), "session.jsonl")
				content := func() []byte {
					endings := []string{"\n", "\n", "\n", "\r\n"}
					var out []byte
					for _, line := range sessionLines(rng, p.AgentType(), 60+rng.Intn(60)) {
						out = append(out, line...)
						out = append(out, endings[rng.Intn(len(endings))]...)
					}
					return out
				}
				follower := NewFollower()
				follower.block = 300 // so that these files are of many blocks
				want := content()
				written := 0
				if err := os.WriteFile(path, nil, 0o644); err != nil {
					t.Fatal(err)
				}
				appendBytes := func(data []byte) {
					t.Helper()
					file, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
					if err != nil {
						t.Fatal(err)
					}
					if _, err := file.Write(data); err != nil {
						t.Fatal(err)
					}
					if err := file.Close(); err != nil {
						t.Fatal(err)
					}
				}
				sessions := 0
				for step := 0; written < len(want); step++ {
					event := "grew"
					switch rng.Intn(25) {
					case 0: // cut short, to grow again from there
						written = rng.Intn(written + 1)
						if err := os.Truncate(path, int64(written)); err != nil {
							t.Fatal(err)
						}
						event = "was cut short"
					case 1: // replaced by another file
						want, written = content(), 0
						replacement := path + ".new"
						if err := os.WriteFile(replacement, nil, 0o644); err != nil {
							t.Fatal(err)
						}
						if err := os.Rename(replacement, path); err != nil {
							t.Fatal(err)
						}
						event = "was replaced"
					case 2: // changed where it was read before, at the same size
						if written > 0 {
							at := rng.Intn(written)
							want = append([]byte(nil), want...)
							if want[at] == 'x' {
								want[at] = 'y'
							} else {
								want[at] = 'x'
							}
							file, err := os.OpenFile(path, os.O_WRONLY, 0o644)
							if err != nil {
								t.Fatal(err)
							}
							if _, err := file.WriteAt(want[at:at+1], int64(at)); err != nil {
								t.Fatal(err)
							}
							if err := file.Close(); err != nil {
								t.Fatal(err)
							}
							event = "was changed in place"
						}
					default:
						n := 1 + rng.Intn(600)
						if rng.Intn(3) == 0 { // up to the end of a line
							for n < len(want)-written && want[written+n-1] != '\n' {
								n++
							}
						}
						n = min(n, len(want)-written)
						appendBytes(want[written : written+n])
						written += n
					}
					got, gotErr := follower.Parse(p, path)
					expected, expectedErr := p.Parse(path)
					if a, b := canonicalSessions(t, got, gotErr), canonicalSessions(t, expected, expectedErr); a != b {
						t.Fatalf("step %d, after the file %s, at %d bytes:\n  followed %s\n    parsed %s", step, event, written, a, b)
					}
					sessions += len(expected)
				}
				if sessions == 0 {
					t.Fatal("the file never held a session")
				}
			})
		}
	}
}

// A Follower decodes each line of a file that only grows once, when the line
// is complete, and the unfinished last line again each time it looks.
func TestFollowerDecodesOnlyNewLines(t *testing.T) {
	for _, p := range followedParsers(t.TempDir()) {
		t.Run(string(p.AgentType()), func(t *testing.T) {
			rng := rand.New(rand.NewSource(9))
			path := filepath.Join(t.TempDir(), "session.jsonl")
			lines := sessionLines(rng, p.AgentType(), 200)
			file, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = file.Close() }()
			follower := NewFollower()
			follower.block = 300
			parses := 0
			for i, line := range lines {
				// Half of each line, then the rest: the follower sees both.
				half := len(line) / 2
				for _, part := range []string{line[:half], line[half:] + "\n"} {
					if _, err := file.WriteString(part); err != nil {
						t.Fatal(err)
					}
					if i%3 != 0 {
						continue
					}
					got, gotErr := follower.Parse(p, path)
					expected, expectedErr := p.Parse(path)
					if a, b := canonicalSessions(t, got, gotErr), canonicalSessions(t, expected, expectedErr); a != b {
						t.Fatalf("after line %d:\n  followed %s\n    parsed %s", i, a, b)
					}
					parses++
				}
			}
			if most := len(lines) + parses; follower.decoded > most {
				t.Fatalf("decoded %d lines of a file of %d lines in %d looks, want at most %d", follower.decoded, len(lines), parses, most)
			}
			if follower.decoded < len(lines) {
				t.Fatalf("decoded %d lines of a file of %d lines", follower.decoded, len(lines))
			}
		})
	}
}

// A Follower that may keep little forgets the files it read longest ago, and
// reads a forgotten file from its start.
func TestFollowerForgetsFilesBeyondItsBudget(t *testing.T) {
	p := NewClaudeParserWithPath(t.TempDir())
	rng := rand.New(rand.NewSource(3))
	dir := t.TempDir()
	write := func(name string, lines []string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	first := write("first.jsonl", sessionLines(rng, conv.AgentClaudeCode, 80))
	second := write("second.jsonl", sessionLines(rng, conv.AgentClaudeCode, 80))

	follower := NewFollower()
	look := func(path string) int {
		t.Helper()
		before := follower.decoded
		got, gotErr := follower.Parse(p, path)
		expected, expectedErr := p.Parse(path)
		if a, b := canonicalSessions(t, got, gotErr), canonicalSessions(t, expected, expectedErr); a != b {
			t.Fatalf("%s:\n  followed %s\n    parsed %s", filepath.Base(path), a, b)
		}
		return follower.decoded - before
	}
	if look(first) == 0 || look(second) == 0 {
		t.Fatal("a file was not read")
	}
	if n := look(first) + look(second); n != 0 {
		t.Fatalf("decoded %d lines of two files that had not changed", n)
	}
	// Room for one of the two files.
	follower.budget = follower.held*3/4 - 1
	if look(second) != 0 {
		t.Fatal("the file read last was forgotten")
	}
	if look(first) == 0 {
		t.Fatal("the file read longest ago was kept beyond the budget")
	}
	if follower.held > follower.budget || len(follower.files) != 1 {
		t.Fatalf("holds %d bytes of %d files with a budget of %d", follower.held, len(follower.files), follower.budget)
	}
	// Room for none: what is held goes at the next look.
	follower.budget = 0
	look(first)
	for range 2 {
		if look(first) == 0 || len(follower.files) != 0 || follower.held != 0 {
			t.Fatalf("a file was kept without a budget (%d files, %d bytes)", len(follower.files), follower.held)
		}
	}
}

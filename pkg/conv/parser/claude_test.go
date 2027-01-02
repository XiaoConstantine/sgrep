package parser

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

func TestClaudeParser_AgentType(t *testing.T) {
	p := NewClaudeParser()
	if p.AgentType() != conv.AgentClaudeCode {
		t.Errorf("expected agent type %s, got %s", conv.AgentClaudeCode, p.AgentType())
	}
}

func TestClaudeParser_ParseEmptyFile(t *testing.T) {
	// Create temp file
	tmpDir := t.TempDir()
	testFile := filepath.Join(tmpDir, "test.jsonl")

	if err := os.WriteFile(testFile, []byte(""), 0644); err != nil {
		t.Fatalf("failed to create test file: %v", err)
	}

	p := NewClaudeParserWithPath(tmpDir)
	sessions, err := p.Parse(testFile)

	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if len(sessions) != 0 {
		t.Errorf("expected 0 sessions, got %d", len(sessions))
	}
}

func TestClaudeParser_ParseSingleTurn(t *testing.T) {
	tmpDir := t.TempDir()
	testFile := filepath.Join(tmpDir, "test.jsonl")

	// Create JSONL with user and assistant messages using the claudeMessage format
	now := time.Now().Format(time.RFC3339)
	entries := []claudeMessage{
		{
			SessionID: "session-1",
			Version:   "1.0.0",
			CWD:       "/path/to/project",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{
				Role:    "user",
				Content: "How do I use Go?",
			},
		},
		{
			SessionID: "session-1",
			Version:   "1.0.0",
			CWD:       "/path/to/project",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{
				Role:    "assistant",
				Content: "Go is a statically typed language...",
			},
		},
	}

	f, err := os.Create(testFile)
	if err != nil {
		t.Fatalf("failed to create test file: %v", err)
	}

	enc := json.NewEncoder(f)
	for _, entry := range entries {
		if err := enc.Encode(entry); err != nil {
			t.Fatalf("failed to encode entry: %v", err)
		}
	}
	_ = f.Close()

	p := NewClaudeParserWithPath(tmpDir)
	sessions, err := p.Parse(testFile)

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(sessions) != 1 {
		t.Fatalf("expected 1 session, got %d", len(sessions))
	}
	if len(sessions[0].Turns) != 1 {
		t.Errorf("expected 1 turn, got %d", len(sessions[0].Turns))
	}
	if sessions[0].Turns[0].UserContent != "How do I use Go?" {
		t.Errorf("unexpected user content: %s", sessions[0].Turns[0].UserContent)
	}
}

func TestClaudeParser_ParseMultipleSessions(t *testing.T) {
	tmpDir := t.TempDir()
	testFile := filepath.Join(tmpDir, "test.jsonl")

	now := time.Now().Format(time.RFC3339)
	entries := []claudeMessage{
		{
			SessionID: "session-1",
			Version:   "1.0.0",
			CWD:       "/path/to/project",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{Role: "user", Content: "Session 1 question"},
		},
		{
			SessionID: "session-1",
			Version:   "1.0.0",
			CWD:       "/path/to/project",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{Role: "assistant", Content: "Session 1 answer"},
		},
		{
			SessionID: "session-2",
			Version:   "1.0.0",
			CWD:       "/path/to/project2",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{Role: "user", Content: "Session 2 question"},
		},
		{
			SessionID: "session-2",
			Version:   "1.0.0",
			CWD:       "/path/to/project2",
			Timestamp: now,
			Message: struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			}{Role: "assistant", Content: "Session 2 answer"},
		},
	}

	f, err := os.Create(testFile)
	if err != nil {
		t.Fatalf("failed to create test file: %v", err)
	}

	enc := json.NewEncoder(f)
	for _, entry := range entries {
		if err := enc.Encode(entry); err != nil {
			t.Fatalf("failed to encode entry: %v", err)
		}
	}
	_ = f.Close()

	p := NewClaudeParserWithPath(tmpDir)
	sessions, err := p.Parse(testFile)

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(sessions) != 2 {
		t.Fatalf("expected 2 sessions, got %d", len(sessions))
	}
}

func TestClaudeParser_Discover(t *testing.T) {
	tmpDir := t.TempDir()

	// Create directory structure similar to Claude Code
	projectDir := filepath.Join(tmpDir, "projects", "myproject")
	if err := os.MkdirAll(projectDir, 0755); err != nil {
		t.Fatalf("failed to create project dir: %v", err)
	}

	// Create a JSONL file
	jsonlFile := filepath.Join(projectDir, "conversation.jsonl")
	if err := os.WriteFile(jsonlFile, []byte("{}"), 0644); err != nil {
		t.Fatalf("failed to create jsonl file: %v", err)
	}

	p := NewClaudeParserWithPath(tmpDir)
	paths, err := p.Discover()

	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if len(paths) != 1 {
		t.Errorf("expected 1 path, got %d", len(paths))
	}
}

func TestExtractContent(t *testing.T) {
	tests := []struct {
		name     string
		input    any
		expected string
	}{
		{
			name:     "simple string content",
			input:    "Hello world",
			expected: "Hello world",
		},
		{
			name: "array content with text",
			input: []interface{}{
				map[string]interface{}{"type": "text", "text": "Array text"},
			},
			expected: "Array text",
		},
		{
			name:     "empty string",
			input:    "",
			expected: "",
		},
		{
			name:     "nil",
			input:    nil,
			expected: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := extractContent(tt.input)
			if result != tt.expected {
				t.Errorf("expected %q, got %q", tt.expected, result)
			}
		})
	}
}

// A session file as the agent writes it holds the conversation among the
// agent's own records: its mode, what it sent to the model, what the model
// was called with. The session is the conversation's messages that have
// text, and it is described by them.
func TestClaudeParserReadsTheConversationAmongTheAgentsRecords(t *testing.T) {
	started := time.Date(2026, 5, 1, 10, 0, 0, 0, time.UTC)
	at := func(seconds int) string {
		return started.Add(time.Duration(seconds) * time.Second).Format(time.RFC3339)
	}
	event := func(role string, seconds int, content any) map[string]any {
		return map[string]any{
			"type": role, "sessionId": "s1", "uuid": at(seconds) + role, "timestamp": at(seconds),
			"cwd": "/repo/app", "version": "2.1.0", "gitBranch": "main",
			"message": map[string]any{"role": role, "content": content},
		}
	}
	text := func(value string) []any {
		return []any{map[string]any{"type": "text", "text": value}}
	}
	lines := []map[string]any{
		{"type": "mode", "sessionId": "s1", "mode": "default"},
		// A copy of what was sent to the model: a message, but not one of
		// the conversation. It has no time and no directory.
		{"type": "api-request-blob", "sessionId": "s1", "hash": "h1", "message": map[string]any{"role": "user", "content": text("what the model was sent")}},
		event("user", 1, "how do we deploy"),
		event("assistant", 2, []any{map[string]any{"type": "thinking", "thinking": "the release script"}}),
		event("assistant", 2, []any{map[string]any{"type": "tool_use", "name": "Read", "input": map[string]any{"path": "release.sh"}}}),
		event("user", 3, []any{map[string]any{"type": "tool_result", "content": "#!/bin/sh"}}),
		event("assistant", 4, text("with the release script")),
		{"type": "api-request-blob", "sessionId": "s1", "hash": "h2", "message": map[string]any{"role": "assistant", "content": text("with the release script")}},
		event("assistant", 5, text("then tag the commit")),
		event("user", 6, " \n\t"),
		{"type": "last-prompt", "sessionId": "s1", "lastPrompt": "how do we deploy"},
		{"type": "api-request", "sessionId": "s1", "timestamp": at(9), "requestId": "r1"},
	}
	path := filepath.Join(t.TempDir(), "session.jsonl")
	var data []byte
	for _, line := range lines {
		encoded, err := json.Marshal(line)
		if err != nil {
			t.Fatal(err)
		}
		data = append(append(data, encoded...), '\n')
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}

	sessions, err := NewClaudeParserWithPath(t.TempDir()).Parse(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(sessions) != 1 {
		t.Fatalf("%d sessions, want 1", len(sessions))
	}
	session := sessions[0]
	if session.ID != "s1" || session.ProjectPath != "/repo/app" || session.ProjectName != "app" || session.AgentVersion != "2.1.0" || session.GitBranch != "main" {
		t.Errorf("session is described as %+v, want what its first message says", session)
	}
	if !session.StartedAt.Equal(started.Add(time.Second)) || !session.EndedAt.Equal(started.Add(5*time.Second)) {
		t.Errorf("session runs from %v to %v, want from its first message to its last", session.StartedAt, session.EndedAt)
	}
	type turn struct {
		index           int
		user, assistant string
	}
	var got []turn
	for _, parsed := range session.Turns {
		got = append(got, turn{parsed.Index, parsed.UserContent, parsed.AssistContent})
	}
	want := []turn{
		{0, "how do we deploy", "with the release script"},
		{1, "", "then tag the commit"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("turns are %+v, want %+v", got, want)
	}
}

// A subagent's transcript is a file of its own below the session that started
// it, and each of its lines names that session.
func TestClaudeParserLeavesASubagentsTranscriptOutOfItsSession(t *testing.T) {
	base := t.TempDir()
	write := func(path string, lines ...string) string {
		t.Helper()
		path = filepath.Join(base, "projects", "p", path)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	line := func(session, kind, at, text string, sidechain bool) string {
		extra := ""
		if sidechain {
			extra = `,"isSidechain":true,"agentId":"a1"`
		}
		return `{"type":"` + kind + `","sessionId":"` + session + `","cwd":"/repo/app","version":"2.1.0","timestamp":"2026-03-01T10:00:` + at + `Z"` + extra +
			`,"message":{"role":"` + kind + `","content":"` + text + `"}}`
	}
	p := NewClaudeParserWithPath(base)
	turns := func(path string) []string {
		t.Helper()
		sessions, err := p.Parse(path)
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, session := range sessions {
			if session.ID != "s1" {
				t.Errorf("parsed session %q", session.ID)
			}
			for _, turn := range session.Turns {
				got = append(got, turn.UserContent+" / "+turn.AssistContent)
			}
		}
		return got
	}

	session := write("s1.jsonl",
		line("s1", "user", "01", "find where tokens are refreshed", false),
		line("s1", "assistant", "09", "in the session middleware", false),
	)
	subagent := write(filepath.Join("s1", "subagents", "agent-a1.jsonl"),
		line("s1", "user", "02", "search the repository for token refresh", true),
		line("s1", "assistant", "08", "middleware/session.go refreshes them", true),
	)
	if got := turns(subagent); len(got) != 0 {
		t.Errorf("the subagent's transcript was read as its session, with turns %q", got)
	}
	if got, want := turns(session), []string{"find where tokens are refreshed / in the session middleware"}; !reflect.DeepEqual(got, want) {
		t.Errorf("the session has turns %q, want %q", got, want)
	}

	// A session's own file holds the session, whatever its lines are marked
	// as: older versions wrote what subagents said among the session's lines.
	inline := write("s1.jsonl",
		line("s1", "user", "01", "find where tokens are refreshed", false),
		line("s1", "user", "02", "search the repository for token refresh", true),
		line("s1", "assistant", "08", "middleware/session.go refreshes them", true),
	)
	if got := turns(inline); len(got) != 2 {
		t.Errorf("the session has turns %q, want the subagent's among them", got)
	}
	marked := write("s1.jsonl",
		line("s1", "user", "02", "search the repository for token refresh", true),
		line("s1", "assistant", "08", "middleware/session.go refreshes them", true),
	)
	if got := turns(marked); len(got) != 1 {
		t.Errorf("the session's own file gave turns %q", got)
	}
	// So does another file that holds lines of the session that are not a
	// subagent's.
	other := write("s2.jsonl",
		line("s1", "user", "01", "find where tokens are refreshed", false),
		line("s1", "assistant", "08", "middleware/session.go refreshes them", true),
	)
	if got := turns(other); len(got) != 1 {
		t.Errorf("a file with the session's lines gave turns %q", got)
	}
}

package parser

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

// CodexParser parses OpenAI Codex CLI conversation files.
type CodexParser struct {
	basePath string
}

// codexEntry represents a single entry in Codex CLI JSONL format.
type codexEntry struct {
	Timestamp string          `json:"timestamp"`
	Type      string          `json:"type"` // session_meta, message, etc.
	Payload   json.RawMessage `json:"payload"`
}

// codexSessionMeta represents session metadata.
type codexSessionMeta struct {
	ID            string `json:"id"`
	CWD           string `json:"cwd"`
	ModelProvider string `json:"model_provider"`
	Git           struct {
		Branch     string `json:"branch"`
		CommitHash string `json:"commit_hash"`
	} `json:"git"`
}

// codexMessage represents a message payload.
type codexMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type codexMessageContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type codexResponseMessage struct {
	Type    string                `json:"type"`
	Role    string                `json:"role"`
	Content []codexMessageContent `json:"content"`
}

// NewCodexParser creates a new Codex CLI parser.
func NewCodexParser() *CodexParser {
	homeDir, _ := os.UserHomeDir()
	return &CodexParser{
		basePath: filepath.Join(homeDir, ".codex"),
	}
}

// NewCodexParserWithPath creates a parser with a custom base path.
func NewCodexParserWithPath(basePath string) *CodexParser {
	return &CodexParser{basePath: basePath}
}

// AgentType returns the agent type.
func (p *CodexParser) AgentType() conv.AgentType {
	return conv.AgentCodexCLI
}

// DefaultPath returns the default path for Codex CLI conversations.
func (p *CodexParser) DefaultPath() string {
	return filepath.Join(p.basePath, "sessions")
}

// Discover finds all Codex CLI conversation files.
func (p *CodexParser) Discover() ([]string, error) {
	var paths []string
	sessionsDir := filepath.Join(p.basePath, "sessions")

	if _, err := os.Stat(sessionsDir); os.IsNotExist(err) {
		return nil, nil
	}

	// Walk through YYYY/MM/DD directory structure
	err := filepath.Walk(sessionsDir, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if !info.IsDir() && strings.HasSuffix(path, ".jsonl") {
			paths = append(paths, path)
		}
		return nil
	})

	return paths, err
}

// Parse reads a Codex CLI JSONL file and returns sessions.
func (p *CodexParser) Parse(sourcePath string) ([]*conv.Session, error) {
	return parseLines(p, sourcePath)
}

// codexTurnMessage is a message of the conversation.
type codexTurnMessage struct {
	role      string
	content   string
	timestamp time.Time
}

// codexRecord is what the parser keeps of a line: the session's metadata or
// a message.
type codexRecord struct {
	meta      *codexSessionMeta
	message   codexTurnMessage
	timestamp time.Time
}

func (p *CodexParser) decodeLine(line []byte) (any, int) {
	var entry codexEntry
	if err := json.Unmarshal(line, &entry); err != nil {
		return nil, 0
	}
	ts, _ := time.Parse(time.RFC3339, entry.Timestamp)

	switch entry.Type {
	case "session_meta":
		var meta codexSessionMeta
		if err := json.Unmarshal(entry.Payload, &meta); err == nil {
			weight := 160 + len(meta.ID) + len(meta.CWD) + len(meta.ModelProvider) + len(meta.Git.Branch) + len(meta.Git.CommitHash)
			return &codexRecord{meta: &meta, timestamp: ts}, weight
		}

	case "message":
		var msg codexMessage
		if err := json.Unmarshal(entry.Payload, &msg); err == nil {
			return &codexRecord{message: codexTurnMessage{msg.Role, msg.Content, ts}}, 96 + len(msg.Role) + len(msg.Content)
		}
	case "response_item":
		var msg codexResponseMessage
		if err := json.Unmarshal(entry.Payload, &msg); err == nil && msg.Type == "message" {
			content := joinCodexContent(msg.Content)
			if content != "" {
				return &codexRecord{message: codexTurnMessage{msg.Role, content, ts}}, 96 + len(msg.Role) + len(content)
			}
		}
	}
	return nil, 0
}

func (p *CodexParser) assemble(records []any, sourcePath string) ([]*conv.Session, error) {
	// Convert to session
	session := p.recordsToSession(records, sourcePath)
	if session == nil || len(session.Turns) == 0 {
		return nil, nil
	}

	return []*conv.Session{session}, nil
}

// recordsToSession converts the records of a Codex file to a Session.
func (p *CodexParser) recordsToSession(records []any, sourcePath string) *conv.Session {
	session := &conv.Session{
		Agent:      conv.AgentCodexCLI,
		SourcePath: sourcePath,
	}

	var messages []codexTurnMessage

	for _, record := range records {
		entry := record.(*codexRecord)
		if meta := entry.meta; meta != nil {
			// A thread that was forked from another starts with its own
			// metadata and goes on with the history of the other, whose
			// metadata is part of it. The session is the one named first:
			// named after the other, it would take the other's place in
			// the store, and the other its place, each time either was
			// indexed.
			if session.ID != "" && meta.ID != session.ID {
				continue
			}
			session.ID = meta.ID
			session.ProjectPath = meta.CWD
			session.ProjectName = filepath.Base(meta.CWD)
			session.GitBranch = meta.Git.Branch
			session.GitCommit = meta.Git.CommitHash
			session.AgentVersion = meta.ModelProvider
			session.StartedAt = entry.timestamp
			continue
		}
		messages = append(messages, entry.message)
	}

	// Generate session ID from source path if not set
	if session.ID == "" {
		session.ID = filepath.Base(sourcePath)
		session.ID = strings.TrimSuffix(session.ID, ".jsonl")
	}

	// Sort messages by timestamp. Messages of the same time stay in the
	// order of their lines; see ClaudeParser.messagesToSession.
	slices.SortStableFunc(messages, func(a, b codexTurnMessage) int {
		return a.timestamp.Compare(b.timestamp)
	})

	// Group messages into turns
	var currentTurn *conv.Turn
	turnIndex := 0

	for _, msg := range messages {
		switch msg.role {
		case "user":
			if currentTurn != nil && currentTurn.UserContent != "" {
				session.Turns = append(session.Turns, *currentTurn)
				turnIndex++
			}
			currentTurn = &conv.Turn{
				Index:       turnIndex,
				UserContent: msg.content,
				Timestamp:   msg.timestamp,
			}

		case "assistant":
			if currentTurn == nil {
				currentTurn = &conv.Turn{
					Index:     turnIndex,
					Timestamp: msg.timestamp,
				}
			}
			currentTurn.AssistContent = msg.content
			currentTurn.HasCode = containsCode(msg.content)
			currentTurn.CodeLangs = detectCodeLanguages(msg.content)

			session.Turns = append(session.Turns, *currentTurn)
			currentTurn = nil
			turnIndex++
		}
	}

	// Save any incomplete turn
	if currentTurn != nil && currentTurn.UserContent != "" {
		session.Turns = append(session.Turns, *currentTurn)
	}

	// Set end time from last message
	if len(messages) > 0 {
		session.EndedAt = messages[len(messages)-1].timestamp
	}

	return session
}

func joinCodexContent(parts []codexMessageContent) string {
	var sb strings.Builder
	for _, part := range parts {
		if part.Text == "" {
			continue
		}
		if sb.Len() > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString(part.Text)
	}
	return sb.String()
}

// RegisterCodex registers the Codex parser in the registry.
func RegisterCodex() {
	Register(NewCodexParser())
}

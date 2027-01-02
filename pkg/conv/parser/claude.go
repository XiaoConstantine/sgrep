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

// ClaudeParser parses Claude Code conversation files.
type ClaudeParser struct {
	basePath string
}

// claudeMessage represents a single message in Claude Code JSONL format.
type claudeMessage struct {
	ParentUUID  *string `json:"parentUuid"`
	IsSidechain bool    `json:"isSidechain"`
	UserType    string  `json:"userType"`
	CWD         string  `json:"cwd"`
	SessionID   string  `json:"sessionId"`
	Version     string  `json:"version"`
	GitBranch   string  `json:"gitBranch"`
	GitCommit   string  `json:"gitCommit"`
	Type        string  `json:"type"`
	Message     struct {
		Role    string `json:"role"`
		Content any    `json:"content"` // Can be string or []interface{} (tool use)
	} `json:"message"`
	UUID      string `json:"uuid"`
	Timestamp string `json:"timestamp"`
}

// NewClaudeParser creates a new Claude Code parser.
func NewClaudeParser() *ClaudeParser {
	homeDir, _ := os.UserHomeDir()
	return &ClaudeParser{
		basePath: filepath.Join(homeDir, ".claude"),
	}
}

// NewClaudeParserWithPath creates a parser with a custom base path.
func NewClaudeParserWithPath(basePath string) *ClaudeParser {
	return &ClaudeParser{basePath: basePath}
}

// AgentType returns the agent type.
func (p *ClaudeParser) AgentType() conv.AgentType {
	return conv.AgentClaudeCode
}

// DefaultPath returns the default path for Claude Code conversations.
func (p *ClaudeParser) DefaultPath() string {
	return filepath.Join(p.basePath, "projects")
}

// Discover finds all Claude Code conversation files.
func (p *ClaudeParser) Discover() ([]string, error) {
	var paths []string
	projectsDir := filepath.Join(p.basePath, "projects")

	if _, err := os.Stat(projectsDir); os.IsNotExist(err) {
		return nil, nil
	}

	err := filepath.Walk(projectsDir, func(path string, info os.FileInfo, err error) error {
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

// Parse reads a Claude Code JSONL file and returns sessions.
func (p *ClaudeParser) Parse(sourcePath string) ([]*conv.Session, error) {
	return parseLines(p, sourcePath)
}

// claudeRecord is what the parser keeps of a line that holds a message of
// the conversation.
type claudeRecord struct {
	sessionID   string
	timestamp   string
	role        string
	content     string // the text of the message
	parentUUID  *string
	isSidechain bool
	version     string
	cwd         string
	gitBranch   string
	gitCommit   string
}

// decodeLine keeps the lines that hold a message of the conversation with
// text in it.
//
// A session's file holds far more than its conversation. Most lines are the
// agent's own records, and some of those carry a message too: the copies of
// what was sent to the model repeat the conversation's messages, without a
// time and without the session's directory. The messages of the conversation
// are the lines of type user and assistant. A line that names no type is
// read by its role.
//
// Most messages hold no text: a call of a tool, its result, the model's
// reasoning. There is nothing in them to search for, and a turn made of one
// would be empty, so they are left out, and a prompt is paired with the first
// text that answers it.
func (p *ClaudeParser) decodeLine(line []byte) (any, int) {
	var msg claudeMessage
	if err := json.Unmarshal(line, &msg); err != nil {
		// Skip malformed lines
		return nil, 0
	}
	switch msg.Type {
	case "user", "assistant", "":
	default:
		return nil, 0
	}
	if msg.Message.Role != "user" && msg.Message.Role != "assistant" {
		return nil, 0
	}
	content := extractContent(msg.Message.Content)
	if strings.TrimSpace(content) == "" {
		return nil, 0
	}
	record := &claudeRecord{
		sessionID:   msg.SessionID,
		timestamp:   msg.Timestamp,
		role:        msg.Message.Role,
		content:     content,
		parentUUID:  msg.ParentUUID,
		isSidechain: msg.IsSidechain,
		version:     msg.Version,
		cwd:         msg.CWD,
		gitBranch:   msg.GitBranch,
		gitCommit:   msg.GitCommit,
	}
	weight := 160 + len(record.sessionID) + len(record.timestamp) + len(record.role) + len(record.content) +
		len(record.version) + len(record.cwd) + len(record.gitBranch) + len(record.gitCommit)
	if record.parentUUID != nil {
		weight += len(*record.parentUUID)
	}
	return record, weight
}

func (p *ClaudeParser) assemble(records []any, sourcePath string) ([]*conv.Session, error) {
	// Group messages by session ID
	sessionMessages := make(map[string][]*claudeRecord)
	for _, record := range records {
		msg := record.(*claudeRecord)
		sessionMessages[msg.sessionID] = append(sessionMessages[msg.sessionID], msg)
	}

	// Convert to sessions
	var sessions []*conv.Session
	for sessionID, messages := range sessionMessages {
		if subagentTranscript(sessionID, messages, sourcePath) {
			continue
		}
		session := p.messagesToSession(sessionID, messages, sourcePath)
		if session != nil && len(session.Turns) > 0 {
			sessions = append(sessions, session)
		}
	}

	return sessions, nil
}

// subagentTranscript reports whether messages are what a subagent of the
// session said. Claude Code writes that to a file of the subagent's, each
// line marked as off the session's main line and naming the session. It is
// not the session: read as the session, it would take the session's place
// in the store, and the session its place, each time either file was
// indexed.
//
// Older versions wrote such lines into the session's own file, among the
// session's; those stay turns of the session.
func subagentTranscript(sessionID string, messages []*claudeRecord, sourcePath string) bool {
	if strings.TrimSuffix(filepath.Base(sourcePath), ".jsonl") == sessionID {
		return false
	}
	for _, message := range messages {
		if !message.isSidechain {
			return false
		}
	}
	return true
}

// messagesToSession converts Claude messages to a Session. It orders the
// messages, which are its own to order.
func (p *ClaudeParser) messagesToSession(sessionID string, messages []*claudeRecord, sourcePath string) *conv.Session {
	if len(messages) == 0 {
		return nil
	}

	// Sort messages by timestamp. Messages of the same time stay in the
	// order of their lines, which is the order they were written in: many
	// are of the same time, and any other order among them would depend on
	// how many messages there are, so that a session's turns would change
	// places each time its file grew.
	slices.SortStableFunc(messages, func(a, b *claudeRecord) int {
		return strings.Compare(a.timestamp, b.timestamp)
	})

	// Extract session metadata from first message
	firstMsg := messages[0]
	session := &conv.Session{
		ID:           sessionID,
		Agent:        conv.AgentClaudeCode,
		AgentVersion: firstMsg.version,
		SourcePath:   sourcePath,
		ProjectPath:  firstMsg.cwd,
		ProjectName:  filepath.Base(firstMsg.cwd),
		GitBranch:    firstMsg.gitBranch,
		GitCommit:    firstMsg.gitCommit,
	}

	// Parse timestamps
	if ts, err := time.Parse(time.RFC3339, firstMsg.timestamp); err == nil {
		session.StartedAt = ts
	}
	if len(messages) > 0 {
		lastMsg := messages[len(messages)-1]
		if ts, err := time.Parse(time.RFC3339, lastMsg.timestamp); err == nil {
			session.EndedAt = ts
		}
	}

	// Group messages into turns (user + assistant pairs)
	var currentTurn *conv.Turn
	turnIndex := 0

	for _, msg := range messages {
		content := msg.content

		switch msg.role {
		case "user":
			// Start a new turn
			if currentTurn != nil && currentTurn.UserContent != "" {
				// Previous turn had only user message, save it
				session.Turns = append(session.Turns, *currentTurn)
				turnIndex++
			}
			currentTurn = &conv.Turn{
				Index:       turnIndex,
				UserContent: content,
			}
			if msg.parentUUID != nil {
				currentTurn.ParentUUID = *msg.parentUUID
			}
			currentTurn.IsSidechain = msg.isSidechain
			if ts, err := time.Parse(time.RFC3339, msg.timestamp); err == nil {
				currentTurn.Timestamp = ts
			}

		case "assistant":
			if currentTurn == nil {
				// Assistant message without user, create empty turn
				currentTurn = &conv.Turn{
					Index: turnIndex,
				}
			}
			currentTurn.AssistContent = content
			currentTurn.HasCode = containsCode(content)
			currentTurn.CodeLangs = detectCodeLanguages(content)

			// Complete the turn
			session.Turns = append(session.Turns, *currentTurn)
			currentTurn = nil
			turnIndex++
		}
	}

	// Save any incomplete turn
	if currentTurn != nil && (currentTurn.UserContent != "" || currentTurn.AssistContent != "") {
		session.Turns = append(session.Turns, *currentTurn)
	}

	return session
}

// extractContent extracts text content from Claude's message content field.
// Claude can have complex content (tool use, etc), but we only want the text.
func extractContent(content any) string {
	switch v := content.(type) {
	case string:
		return v
	case []interface{}:
		// Content can be an array of content blocks
		var parts []string
		for _, item := range v {
			if m, ok := item.(map[string]interface{}); ok {
				if text, ok := m["text"].(string); ok {
					parts = append(parts, text)
				}
			}
		}
		return strings.Join(parts, "\n")
	default:
		return ""
	}
}

// containsCode checks if content contains code blocks.
func containsCode(content string) bool {
	return strings.Contains(content, "```")
}

// detectCodeLanguages extracts programming languages from code blocks.
func detectCodeLanguages(content string) []string {
	var langs []string
	seen := make(map[string]bool)

	lines := strings.Split(content, "\n")
	for _, line := range lines {
		if strings.HasPrefix(line, "```") && len(line) > 3 {
			lang := strings.TrimPrefix(line, "```")
			lang = strings.TrimSpace(lang)
			// Handle common variations
			if idx := strings.IndexAny(lang, " \t{"); idx > 0 {
				lang = lang[:idx]
			}
			if lang != "" && !seen[lang] {
				seen[lang] = true
				langs = append(langs, lang)
			}
		}
	}

	return langs
}

// RegisterClaude registers the Claude parser in the registry.
func RegisterClaude() {
	Register(NewClaudeParser())
}

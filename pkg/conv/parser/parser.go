// Package parser provides parsers for different coding agent conversation formats.
package parser

import (
	"bufio"
	"bytes"
	"io"
	"os"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

// Parser is the interface that all conversation parsers must implement.
type Parser interface {
	// Parse reads conversations from a source path and returns sessions.
	// The source path can be a file or directory depending on the agent format.
	Parse(sourcePath string) ([]*conv.Session, error)

	// Discover finds all conversation files for this agent type.
	// Returns a list of paths that can be passed to Parse.
	Discover() ([]string, error)

	// AgentType returns the agent type this parser handles.
	AgentType() conv.AgentType

	// DefaultPath returns the default search path for this agent's conversations.
	DefaultPath() string
}

// Registry holds all registered parsers.
var Registry = make(map[conv.AgentType]Parser)

// Register adds a parser to the registry.
func Register(p Parser) {
	Registry[p.AgentType()] = p
}

// Get returns a parser for the given agent type.
func Get(agent conv.AgentType) (Parser, bool) {
	p, ok := Registry[agent]
	return p, ok
}

// All returns all registered parsers.
func All() []Parser {
	parsers := make([]Parser, 0, len(Registry))
	for _, p := range Registry {
		parsers = append(parsers, p)
	}
	return parsers
}

// DiscoverAll discovers conversations from all registered parsers.
func DiscoverAll() (map[conv.AgentType][]string, error) {
	result := make(map[conv.AgentType][]string)
	for agent, parser := range Registry {
		paths, err := parser.Discover()
		if err != nil {
			// Continue with other parsers on error
			continue
		}
		if len(paths) > 0 {
			result[agent] = paths
		}
	}
	return result, nil
}

// ParseAll parses conversations from all discovered sources.
func ParseAll() ([]*conv.Session, error) {
	var allSessions []*conv.Session

	for _, parser := range Registry {
		paths, err := parser.Discover()
		if err != nil {
			continue
		}

		for _, path := range paths {
			sessions, err := parser.Parse(path)
			if err != nil {
				continue
			}
			allSessions = append(allSessions, sessions...)
		}
	}

	return allSessions, nil
}

// SelfContained reports whether each path that p discovers is a file that
// holds its sessions whole, so that what Parse returns for the path depends
// on that file alone and a file that has not changed need not be parsed
// again. The other formats keep a session in several files, or in a database
// that is written to beside its file.
func SelfContained(p Parser) bool {
	_, ok := p.(lineFormat)
	return ok
}

// lineFormat is a session format whose files hold one JSON value a line, as
// the files of most agents do. Such a file is read in two steps: each line
// makes a record, and the records of the file, in line order, make its
// sessions. Keeping the steps apart lets a Follower read a file that grew
// without reading again the lines it has read.
type lineFormat interface {
	// decodeLine returns the record of one line, which it must not keep, and
	// about how many bytes the record holds. The record is nil when the line
	// holds nothing the format keeps. It depends on nothing but the line.
	decodeLine(line []byte) (record any, weight int)
	// assemble returns the sessions that the records of a file's lines make.
	// It must not change the records.
	assemble(records []any, sourcePath string) ([]*conv.Session, error)
}

// parseLines reads the session file at sourcePath.
func parseLines(format lineFormat, sourcePath string) ([]*conv.Session, error) {
	file, err := os.Open(sourcePath)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()

	var records []any
	err = forEachJSONLLine(file, func(raw []byte) error {
		if record, _ := decodeRawLine(format, raw); record != nil {
			records = append(records, record)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return format.assemble(records, sourcePath)
}

// decodeRawLine returns the record of a line as it is in the file, with its
// line ending if it has one. A line that is empty holds no record.
func decodeRawLine(format lineFormat, raw []byte) (record any, weight int) {
	line := bytes.TrimRight(raw, "\r\n")
	if len(line) == 0 {
		return nil, 0
	}
	return format.decodeLine(line)
}

// forEachJSONLLine streams a JSONL file line by line without the token-size
// limit imposed by bufio.Scanner. It calls fn with each line as it is in the
// file: every line ends in a newline but, possibly, the last one of a file
// that is being written.
func forEachJSONLLine(file io.Reader, fn func(raw []byte) error) error {
	reader := bufio.NewReaderSize(file, 1<<16)
	for {
		raw, err := reader.ReadBytes('\n')
		if len(raw) > 0 {
			if err := fn(raw); err != nil {
				return err
			}
		}
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
	}
}

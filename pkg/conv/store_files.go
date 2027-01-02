package conv

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
)

// Once the store holds an agent's sessions, reading their files is nearly all
// that indexing them again costs: agents keep every session, in files of
// hundreds of megabytes, and all but the newest have not changed. So the
// store remembers, for each file whose sessions it has indexed, what the file
// was and what it holds of those sessions. A file that is as it was, whose
// sessions the store holds as it held them, need not be read.
//
// A file is as it was when its size and its time of change are, as for make
// and git. What a file's sessions are depends on the program that reads it
// as well as on the file, so what one program remembers of a file says
// nothing to another.
//
// The store holds a session as it held it while the session's content hash
// and its counts of turns and of embeddings are the same. The content hash
// changes with anything the indexer writes of a session. The counts are for
// what removes embeddings and leaves sessions alone, as a change of the
// embedding format does. They cannot show an embedding removed and another
// added to the same session by something that leaves the session alone: no
// version of sgrep does that.

// indexedFile is what the store remembers of a file whose sessions it indexed.
type indexedFile struct {
	size     int64
	modified int64  // the file's time of change, in nanoseconds
	reader   string // the program that read the file
	sessions []indexedSession
}

// indexedSession is what the store held of a session when it remembered the
// session's file.
type indexedSession struct {
	ID         string `json:"id"`
	Hash       string `json:"hash"`
	Turns      int    `json:"turns"`
	Embeddings int    `json:"embeddings"`
}

// filesTable makes the table of remembered files in a store that was made
// without one.
func (s *Store) filesTable(ctx context.Context) error {
	s.filesMu.Lock()
	defer s.filesMu.Unlock()
	if s.filesMade {
		return nil
	}
	// The program and the sessions are bytes to the store: the driver reads
	// text that looks like a time as a time.
	if _, err := s.db.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS conv_files (
			agent TEXT NOT NULL,
			path TEXT NOT NULL,
			size INTEGER NOT NULL,
			modified INTEGER NOT NULL,
			reader BLOB NOT NULL,
			sessions BLOB NOT NULL,
			PRIMARY KEY (agent, path)
		)`); err != nil {
		return err
	}
	s.filesMade = true
	return nil
}

// indexedFile returns what the store remembers of an agent's file, nil when
// it remembers nothing of it.
func (s *Store) indexedFile(ctx context.Context, agent AgentType, path string) (*indexedFile, error) {
	if err := s.filesTable(ctx); err != nil {
		return nil, err
	}
	var file indexedFile
	var reader, sessions []byte
	err := s.db.QueryRowContext(ctx, `
		SELECT size, modified, reader, sessions FROM conv_files WHERE agent = ? AND path = ?
	`, string(agent), path).Scan(&file.size, &file.modified, &reader, &sessions)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	file.reader = string(reader)
	if err := json.Unmarshal(sessions, &file.sessions); err != nil {
		return nil, nil
	}
	return &file, nil
}

// rememberFile records what an agent's file was when its sessions were
// indexed, and what the store held of them.
func (s *Store) rememberFile(ctx context.Context, agent AgentType, path string, file *indexedFile) error {
	sessions, err := json.Marshal(file.sessions)
	if err != nil {
		return err
	}
	if err := s.filesTable(ctx); err != nil {
		return err
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT OR REPLACE INTO conv_files (agent, path, size, modified, reader, sessions) VALUES (?, ?, ?, ?, ?, ?)
	`, string(agent), path, file.size, file.modified, []byte(file.reader), sessions)
	return err
}

// heldSession returns what the store holds of a session: its content hash,
// empty without one, and its counts of turns and of embeddings. With exact,
// it also counts the turns that lack an embedding, which takes a lookup for
// each turn.
func (s *Store) heldSession(ctx context.Context, sessionID string, exact bool) (held indexedSession, missing int, err error) {
	query := `
		SELECT COALESCE((SELECT CAST(metadata AS BLOB) FROM conv_sessions WHERE id = ?), x''),
		       (SELECT COUNT(*) FROM conv_turns WHERE session_id = ?),
		       (SELECT COUNT(*) FROM conv_turn_embeddings WHERE turn_id >= ? AND turn_id < ?)`
	// See stillHolds for the range.
	args := []any{sessionID, sessionID, sessionID + ":", sessionID + ";"}
	if exact {
		// One statement reads one state of the store.
		query += `,
		       (SELECT COUNT(*) FROM conv_turns t WHERE t.session_id = ?
		          AND NOT EXISTS (SELECT 1 FROM conv_turn_embeddings e WHERE e.turn_id = t.id))`
		args = append(args, sessionID)
	}
	var metadata []byte
	targets := []any{&metadata, &held.Turns, &held.Embeddings}
	if exact {
		targets = append(targets, &missing)
	}
	if err := s.db.QueryRowContext(ctx, query, args...).Scan(targets...); err != nil {
		return indexedSession{}, 0, err
	}
	held.ID = sessionID
	var values map[string]string
	if len(metadata) != 0 && json.Unmarshal(metadata, &values) == nil {
		held.Hash = values["content_hash"]
	}
	return held, missing, nil
}

// holdsAsIndexed reports whether the store holds each of the sessions as it
// held it when it remembered their file.
func (s *Store) holdsAsIndexed(ctx context.Context, sessions []indexedSession) (bool, error) {
	for _, session := range sessions {
		held, _, err := s.heldSession(ctx, session.ID, false)
		if err != nil {
			return false, err
		}
		if session.Hash == "" || held != session {
			return false, nil
		}
	}
	return true, nil
}

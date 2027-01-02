package conv

import (
	"context"
	"database/sql"
	"errors"
	"hash/maphash"
	"slices"
	"strings"
	"time"
)

// A session that is being written is indexed again each time its file grows,
// and all but its last turns are then as they are stored. To write what
// changed, the indexer has to know what is stored. Reading a long session
// back for that costs far more than the turn it gained, so a store remembers
// what it holds of the sessions it indexed last: for each turn, what its
// columns hold and a fingerprint of its text.
//
// What is remembered is used only while it is what the store holds. This
// store's own writes say which sessions they changed, so a remembered session
// that none of them names has not changed unless another store wrote. A
// write of another store shows as a generation this store did not produce.
// And for a writer that changes turns or embeddings without advancing the
// generation, as versions before the generation do, the session's content
// hash and its counts of turns and of embeddings are read and compared each
// time: they are a few index lookups, where the turns are megabytes.

// turnText is a fingerprint of a turn's prompt and assistant message. Two
// turns of the same fingerprint have the same text: the hashes are of 128
// bits and are keyed by seeds of this process, which no stored text knows.
type turnText struct {
	user, assistant           [2]uint64
	userBytes, assistantBytes int
}

var turnTextSeeds = [2]maphash.Seed{maphash.MakeSeed(), maphash.MakeSeed()}

func textHash(text []byte) [2]uint64 {
	return [2]uint64{maphash.Bytes(turnTextSeeds[0], text), maphash.Bytes(turnTextSeeds[1], text)}
}

func stringHash(text string) [2]uint64 {
	return [2]uint64{maphash.String(turnTextSeeds[0], text), maphash.String(turnTextSeeds[1], text)}
}

// turnState is what the store holds of a turn, as far as indexing a new
// snapshot of its session needs to know.
type turnState struct {
	text        turnText
	timestamp   time.Time
	codeLangs   string // the stored JSON of the turn's code languages
	parentUUID  string
	hasCode     bool
	isSidechain bool
	embedded    bool // the turn has an embedding of the store's dimensions under its own ID
}

// stateOfTurn returns what the store holds of a turn once it is stored with
// its embedding.
func stateOfTurn(turn *Turn) turnState {
	return turnState{
		text: turnText{
			user: stringHash(turn.UserContent), assistant: stringHash(turn.AssistContent),
			userBytes: len(turn.UserContent), assistantBytes: len(turn.AssistContent),
		},
		timestamp:   turn.Timestamp,
		codeLangs:   turnCodeLangs(turn),
		parentUUID:  turn.ParentUUID,
		hasCode:     turn.HasCode,
		isSidechain: turn.IsSidechain,
		embedded:    true,
	}
}

// sessionState is what the store holds of a session. It is not changed once
// it is made.
type sessionState struct {
	generation int64             // the conversation generation the state is of
	metadata   string            // the session row's metadata, which holds the content hash
	project    string            // the session row's project path
	turns      map[int]turnState // by turn index
	// clean is set when every turn has an embedding of the store's
	// dimensions under its own ID and no other embedding is stored under
	// the session's ID. Only such a state is remembered: one count of the
	// session's embeddings then tells whether it still holds.
	clean bool
}

// maxRememberedTurns bounds the turns of the sessions a store remembers. A
// turn takes about two hundred bytes.
const maxRememberedTurns = 1 << 17

// rememberedSession is a session state with when it was last used.
type rememberedSession struct {
	state *sessionState
	used  uint64
}

// storedSession returns what the store holds of a session. It reads the
// session unless it remembers it and finds that what it remembers still
// holds.
func (s *Store) storedSession(ctx context.Context, sessionID string) (*sessionState, error) {
	s.sessionMu.Lock()
	var remembered *sessionState
	if entry := s.sessions[sessionID]; entry != nil {
		remembered = entry.state
	}
	s.sessionMu.Unlock()
	if remembered != nil {
		state, err := s.stillHolds(ctx, sessionID, remembered)
		if err != nil {
			return nil, err
		}
		if state != nil {
			s.rememberSession(sessionID, state)
			return state, nil
		}
	}
	state, err := s.readSessionState(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	s.rememberSession(sessionID, state)
	return state, nil
}

// rememberSession keeps state for the session if it is clean, and forgets
// the session otherwise. Past the store's budget of turns it forgets the
// sessions that were used longest ago.
func (s *Store) rememberSession(sessionID string, state *sessionState) {
	s.sessionMu.Lock()
	defer s.sessionMu.Unlock()
	if entry := s.sessions[sessionID]; entry != nil {
		s.sessionTurns -= len(entry.state.turns)
		delete(s.sessions, sessionID)
	}
	budget := s.sessionBudget
	if budget == 0 {
		budget = maxRememberedTurns
	}
	if state == nil || !state.clean || len(state.turns) > budget {
		return
	}
	if s.sessions == nil {
		s.sessions = make(map[string]*rememberedSession)
	}
	s.sessionClock++
	s.sessions[sessionID] = &rememberedSession{state: state, used: s.sessionClock}
	s.sessionTurns += len(state.turns)
	for s.sessionTurns > budget {
		var oldest string
		var found *rememberedSession
		for id, entry := range s.sessions {
			if found == nil || entry.used < found.used {
				oldest, found = id, entry
			}
		}
		s.sessionTurns -= len(found.state.turns)
		delete(s.sessions, oldest)
	}
}

// stillHolds returns the remembered state of a session as of the current
// generation, or nil when the store may hold something else by now.
func (s *Store) stillHolds(ctx context.Context, sessionID string, remembered *sessionState) (*sessionState, error) {
	var generation int64
	var metadata, project []byte
	var turns, embeddings int
	// A semicolon is the character after a colon, so the range holds exactly
	// the embeddings whose IDs start with the session's ID and a colon: those
	// of its turns, and those that older versions stored for chunks of them.
	err := s.db.QueryRowContext(ctx, `
		SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM conv_metadata WHERE key = ?), 0),
		       COALESCE((SELECT CAST(metadata AS BLOB) FROM conv_sessions WHERE id = ?), x''),
		       COALESCE((SELECT CAST(project_path AS BLOB) FROM conv_sessions WHERE id = ?), x''),
		       (SELECT COUNT(*) FROM conv_turns WHERE session_id = ?),
		       (SELECT COUNT(*) FROM conv_turn_embeddings WHERE turn_id >= ? AND turn_id < ?)
	`, convTQVectorGenerationKey, sessionID, sessionID, sessionID, sessionID+":", sessionID+";").Scan(&generation, &metadata, &project, &turns, &embeddings)
	if err != nil {
		return nil, err
	}
	if string(metadata) != remembered.metadata || string(project) != remembered.project ||
		turns != len(remembered.turns) || embeddings != len(remembered.turns) {
		return nil, nil
	}
	writes, ok := s.writesBetween(remembered.generation, generation)
	if !ok {
		return nil, nil
	}
	prefix := sessionID + ":"
	for _, write := range writes {
		if slices.Contains(write.sessions, sessionID) {
			return nil, nil
		}
		// Embeddings are named by the session's ID, a colon and the turn.
		for _, id := range write.embeddings {
			if strings.HasPrefix(id, prefix) {
				return nil, nil
			}
		}
	}
	s.sessionMu.Lock()
	s.sessionReuses++
	s.sessionMu.Unlock()
	if generation == remembered.generation {
		return remembered, nil
	}
	state := *remembered
	state.generation = generation
	return &state, nil
}

// readSessionState reads what the store holds of a session.
func (s *Store) readSessionState(ctx context.Context, sessionID string) (*sessionState, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	state := &sessionState{turns: make(map[int]turnState)}
	if err := tx.QueryRowContext(ctx, `
		SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM conv_metadata WHERE key = ?), 0)
	`, convTQVectorGenerationKey).Scan(&state.generation); err != nil {
		return nil, err
	}
	var metadata, project []byte
	err = tx.QueryRowContext(ctx, `
		SELECT COALESCE(CAST(metadata AS BLOB), x''), COALESCE(CAST(project_path AS BLOB), x'')
		FROM conv_sessions WHERE id = ?
	`, sessionID).Scan(&metadata, &project)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, err
	}
	state.metadata, state.project = string(metadata), string(project)

	rows, err := tx.QueryContext(ctx, `
		SELECT t.turn_index, `+turnContentColumns+`, t.timestamp, t.has_code,
		       COALESCE(CAST(t.code_langs AS BLOB), x''), COALESCE(CAST(t.parent_uuid AS BLOB), x''), t.is_sidechain,
		       COALESCE((SELECT length(e.embedding) FROM conv_turn_embeddings e WHERE e.turn_id = t.id), -1)
		FROM conv_turns t WHERE t.session_id = ?
	`, sessionID)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	embedded := 0
	for rows.Next() {
		var turn turnState
		var index, embeddingBytes int
		// The text is only hashed, so it is not copied out of the row.
		var user, assistant sql.RawBytes
		var timestamp sql.NullTime
		if err := rows.Scan(&index, &user, &assistant, &timestamp, &turn.hasCode,
			&turn.codeLangs, &turn.parentUUID, &turn.isSidechain, &embeddingBytes); err != nil {
			return nil, err
		}
		turn.text = turnText{user: textHash(user), assistant: textHash(assistant), userBytes: len(user), assistantBytes: len(assistant)}
		if timestamp.Valid {
			turn.timestamp = timestamp.Time
		}
		if turn.embedded = embeddingBytes == 4*s.dims; turn.embedded {
			embedded++
		}
		state.turns[index] = turn
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	var embeddings int
	if err := tx.QueryRowContext(ctx, `
		SELECT COUNT(*) FROM conv_turn_embeddings WHERE turn_id >= ? AND turn_id < ?
	`, sessionID+":", sessionID+";").Scan(&embeddings); err != nil {
		return nil, err
	}
	state.clean = embedded == len(state.turns) && embeddings == len(state.turns)
	s.sessionMu.Lock()
	s.sessionReads++
	s.sessionMu.Unlock()
	return state, nil
}

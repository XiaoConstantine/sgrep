package conv

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// RecallIndexPath returns the path of the recall index file.
func (s *Store) RecallIndexPath() string {
	return s.recallPath
}

// RefreshRecallIndex rebuilds the recall index from the stored turns, unless
// it already matches them, and returns the number of turns it holds. It runs
// no model, and recall uses the index only while it matches the stored turns,
// so call it after storing sessions.
func (s *Store) RefreshRecallIndex(ctx context.Context) (int, error) {
	if index, release, err := s.acquireRecallIndex(ctx); err == nil {
		turns := index.documents[recallLevelTurn]
		release()
		return turns, nil
	}
	builder := newRecallBuilder()
	generation, err := s.readRecallSnapshot(ctx, builder)
	if err != nil {
		return 0, fmt.Errorf("read conversations for the recall index: %w", err)
	}
	s.recallMu.Lock()
	defer s.recallMu.Unlock()
	if s.recall != nil {
		_ = s.recall.close()
		s.recall = nil
	}
	if err := builder.write(s.recallPath, generation); err != nil {
		return 0, err
	}
	return len(builder.turnExchange), nil
}

// readRecallSnapshot feeds every stored session to builder from one read
// transaction and returns the conversation generation of that snapshot.
func (s *Store) readRecallSnapshot(ctx context.Context, builder *recallBuilder) (int64, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer func() { _ = tx.Rollback() }()

	var generation int64
	if err := tx.QueryRowContext(ctx, `
		SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM conv_metadata WHERE key = ?), 0)
	`, convTQVectorGenerationKey).Scan(&generation); err != nil {
		return 0, err
	}
	type sessionRow struct{ id, project string }
	var sessions []sessionRow
	rows, err := tx.QueryContext(ctx, `SELECT id, COALESCE(project_path, '') FROM conv_sessions`)
	if err != nil {
		return 0, err
	}
	for rows.Next() {
		var row sessionRow
		if err := rows.Scan(&row.id, &row.project); err != nil {
			_ = rows.Close()
			return 0, err
		}
		sessions = append(sessions, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return 0, err
	}
	if err := rows.Close(); err != nil {
		return 0, err
	}
	// The index finds sessions by binary search, so order them as Go
	// compares strings, whatever the database's collation.
	slices.SortFunc(sessions, func(a, b sessionRow) int { return strings.Compare(a.id, b.id) })

	statement, err := tx.PrepareContext(ctx, `
		SELECT turn_index, `+turnContentColumns+`
		FROM conv_turns WHERE session_id = ? ORDER BY turn_index
	`)
	if err != nil {
		return 0, err
	}
	defer func() { _ = statement.Close() }()
	var turns []Turn
	for _, session := range sessions {
		turns = turns[:0]
		rows, err := statement.QueryContext(ctx, session.id)
		if err != nil {
			return 0, err
		}
		for rows.Next() {
			var turn Turn
			if err := rows.Scan(&turn.Index, &turn.UserContent, &turn.AssistContent); err != nil {
				_ = rows.Close()
				return 0, err
			}
			if turn.Index < 0 {
				_ = rows.Close()
				return 0, fmt.Errorf("session %s has negative turn index %d", session.id, turn.Index)
			}
			turns = append(turns, turn)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return 0, err
		}
		if err := rows.Close(); err != nil {
			return 0, err
		}
		builder.addSession(session.id, session.project, turns)
	}
	return generation, nil
}

// acquireRecallIndex returns the recall index for the store's current
// conversation generation, mapping or remapping the file when needed. The
// caller must call release when it is done with the index, which stays mapped
// until then.
func (s *Store) acquireRecallIndex(ctx context.Context) (index *recallIndex, release func(), err error) {
	generation, err := s.ConversationGeneration(ctx)
	if err != nil {
		return nil, nil, err
	}
	s.recallMu.RLock()
	if s.recall != nil && s.recall.generation == generation {
		return s.recall, s.recallMu.RUnlock, nil
	}
	s.recallMu.RUnlock()

	s.recallMu.Lock()
	if s.recall == nil || s.recall.generation != generation {
		if s.recall != nil {
			_ = s.recall.close()
			s.recall = nil
		}
		loaded, err := openRecallIndex(s.recallPath)
		if err == nil && loaded.generation != generation {
			_ = loaded.close()
			err = ErrRecallIndexUnavailable
		}
		if err != nil {
			s.recallMu.Unlock()
			return nil, nil, fmt.Errorf("%w: %v", ErrRecallIndexUnavailable, err)
		}
		s.recall = loaded
	}
	s.recallMu.Unlock()

	s.recallMu.RLock()
	if s.recall == nil || s.recall.generation != generation {
		s.recallMu.RUnlock()
		return nil, nil, ErrRecallIndexUnavailable
	}
	return s.recall, s.recallMu.RUnlock, nil
}

// RecallSearch ranks turns for recall with the recall index and returns the
// best turn of each exchange, best exchange first, among sessions whose
// project is within projectRoots. With embedding, the query's embedding, it
// weighs each candidate's lexical score by the cosine similarity of the
// candidate's stored vector. It runs no model itself, and returns
// ErrRecallIndexUnavailable when the index does not match the stored turns.
func (s *Store) RecallSearch(ctx context.Context, query string, embedding []float32, projectRoots []string, limit int) ([]SearchResult, error) {
	terms := recallQueryTerms(query)
	index, release, err := s.acquireRecallIndex(ctx)
	if err != nil {
		return nil, err
	}
	if len(terms) == 0 || limit <= 0 {
		release()
		return nil, nil
	}
	hits, err := index.search(terms, projectRoots, max(recallCandidates, 4*limit))
	if err != nil {
		release()
		return nil, err
	}
	type candidate struct {
		result   SearchResult
		exchange uint32
	}
	candidates := make([]candidate, len(hits))
	ids := make([]string, len(hits))
	for i, hit := range hits {
		sessionID, turnIndex, id := index.turnID(hit.turn)
		candidates[i] = candidate{
			result:   SearchResult{TurnID: id, SessionID: sessionID, TurnIndex: turnIndex, Score: float64(hit.score), MatchType: "contextual"},
			exchange: index.turnExchange[hit.turn],
		}
		ids[i] = id
	}
	release()
	if len(candidates) == 0 {
		return nil, nil
	}

	if embedding != nil {
		similarities, err := s.turnSimilarities(ctx, embedding, ids)
		if err != nil {
			return nil, err
		}
		// A turn without a vector is neither preferred nor penalized: it
		// takes the mean similarity of the turns that have one.
		var mean float64
		for _, id := range ids {
			mean += similarities[id]
		}
		if len(similarities) > 0 {
			mean /= float64(len(similarities))
		}
		for i := range candidates {
			result := &candidates[i].result
			similarity, ok := similarities[result.TurnID]
			if !ok {
				similarity = mean
			}
			result.Score *= math.Exp(recallSemanticWeight * similarity)
			result.MatchType = "contextual_hybrid"
		}
		slices.SortStableFunc(candidates, func(a, b candidate) int {
			switch {
			case a.result.Score > b.result.Score:
				return -1
			case a.result.Score < b.result.Score:
				return 1
			}
			return 0
		})
	}

	// One turn per exchange: recall frames a match with its exchange's
	// prompt and closing message, so a second turn of it adds little.
	seen := make(map[uint32]struct{}, limit)
	results := make([]SearchResult, 0, limit)
	ids = ids[:0]
	for _, candidate := range candidates {
		if len(results) == limit {
			break
		}
		if _, ok := seen[candidate.exchange]; ok {
			continue
		}
		seen[candidate.exchange] = struct{}{}
		results = append(results, candidate.result)
		ids = append(ids, candidate.result.TurnID)
	}
	contents, err := s.loadSearchResultsByTurnID(ctx, ids)
	if err != nil {
		return nil, err
	}
	hydrated := results[:0]
	for _, result := range results {
		content, ok := contents[result.TurnID]
		if !ok {
			continue
		}
		result.UserContent, result.AssistContent = content.UserContent, content.AssistContent
		hydrated = append(hydrated, result)
	}
	return hydrated, nil
}

// RecallExcerpts returns the sessions of results, each with only the turns
// recall shows for them: every result's turn, the first and last turns of its
// exchange, the turn after the exchange, which holds the next prompt, and the
// session's last two turns with an assistant message. The recall index says
// which turns those are, so no other turn is read, however long the session.
// Turns keep their stored indexes and order; a turn's position in
// Session.Turns is not its index. A session is left out when the index does
// not hold it or its turns are no longer stored.
func (s *Store) RecallExcerpts(ctx context.Context, results []SearchResult) (map[string]*Session, error) {
	index, release, err := s.acquireRecallIndex(ctx)
	if err != nil {
		return nil, err
	}
	shown := make(map[uint32][]uint32) // session -> turns to read
	var order []uint32
	for _, result := range results {
		session, ok := index.sessionNumber(result.SessionID)
		if !ok {
			continue
		}
		turn, ok := index.turnNumber(session, result.TurnIndex)
		if !ok {
			continue
		}
		turns, seen := shown[session]
		if !seen {
			order = append(order, session)
			turns = index.tail(session, 2, turns)
		}
		shown[session] = index.frame(turn, turns)
	}
	type turnKey struct {
		sessionID string
		turnIndex int
	}
	sessionIDs := make([]any, 0, len(order))
	var turnIDs []any
	var turnKeys []turnKey
	for _, session := range order {
		turns := shown[session]
		slices.Sort(turns)
		id := index.sessionID(session)
		sessionIDs = append(sessionIDs, id)
		for _, turn := range slices.Compact(turns) {
			turnIndex := int(index.turnIndex[turn])
			turnIDs = append(turnIDs, id+":"+strconv.Itoa(turnIndex))
			turnKeys = append(turnKeys, turnKey{id, turnIndex})
		}
	}
	release()

	// query runs statement once for each batch of at most 500 arguments.
	query := func(statement string, args []any, scan func(scan func(dest ...any) error) error) error {
		for len(args) > 0 {
			batch := args[:min(len(args), 500)]
			args = args[len(batch):]
			rows, err := s.db.QueryContext(ctx, statement+` IN (?`+strings.Repeat(",?", len(batch)-1)+`)`, batch...)
			if err != nil {
				return err
			}
			for rows.Next() {
				if err := scan(rows.Scan); err != nil {
					_ = rows.Close()
					return err
				}
			}
			if err := rows.Err(); err != nil {
				_ = rows.Close()
				return err
			}
			if err := rows.Close(); err != nil {
				return err
			}
		}
		return nil
	}
	sessions := make(map[string]*Session, len(sessionIDs))
	err = query(`SELECT `+sessionColumns+` FROM conv_sessions WHERE id`, sessionIDs, func(scan func(dest ...any) error) error {
		session, err := scanSession(scan)
		if err != nil {
			return err
		}
		sessions[session.ID] = session
		return nil
	})
	if err != nil {
		return nil, err
	}
	contents := make(map[turnKey]Turn, len(turnKeys))
	err = query(`SELECT CAST(session_id AS BLOB), turn_index, `+turnContentColumns+` FROM conv_turns WHERE id`, turnIDs, func(scan func(dest ...any) error) error {
		var sessionID string
		var turn Turn
		if err := scan(&sessionID, &turn.Index, &turn.UserContent, &turn.AssistContent); err != nil {
			return err
		}
		contents[turnKey{sessionID, turn.Index}] = turn
		return nil
	})
	if err != nil {
		return nil, err
	}
	// turnKeys lists each session's turns in rising order.
	for _, key := range turnKeys {
		session := sessions[key.sessionID]
		if session == nil {
			continue
		}
		turn, ok := contents[key]
		if !ok {
			delete(sessions, key.sessionID)
			continue
		}
		session.Turns = append(session.Turns, turn)
	}
	return sessions, nil
}

// turnSimilarities returns the cosine similarity of embedding to the stored
// vector of each turn in ids. Turns without a vector are absent.
//
// It reads the vectors of those turns from the database, unless this process
// has already loaded the compact sidecar and it is current. Loading the
// sidecar reads and checks the vector of every stored turn, which costs a
// command that scores a few hundred turns once more than the scoring does,
// and more the longer the history.
func (s *Store) turnSimilarities(ctx context.Context, embedding []float32, ids []string) (map[string]float64, error) {
	similarities := make(map[string]float64, len(ids))
	if len(ids) == 0 {
		return similarities, nil
	}
	s.tqMu.RLock()
	tq := s.tq
	generation := s.tqGeneration
	var distances map[string]float64
	var err error
	if tq != nil {
		distances, err = tq.ScoreByID(ctx, embedding, ids)
	}
	s.tqMu.RUnlock()
	if err != nil {
		return nil, err
	}
	if tq != nil {
		current, err := s.ConversationGeneration(ctx)
		if err != nil {
			return nil, err
		}
		if current == generation {
			for id, distance := range distances {
				similarities[id] = clampSimilarity(1.0 - distance)
			}
			return similarities, nil
		}
	}
	const batchSize = 500
	for start := 0; start < len(ids); start += batchSize {
		batch := ids[start:min(start+batchSize, len(ids))]
		args := make([]interface{}, len(batch))
		for i, id := range batch {
			args[i] = id
		}
		rows, err := s.db.QueryContext(ctx, `SELECT turn_id, embedding FROM conv_turn_embeddings WHERE turn_id IN (?`+strings.Repeat(",?", len(batch)-1)+`)`, args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var id string
			var blob []byte
			if err := rows.Scan(&id, &blob); err != nil {
				_ = rows.Close()
				return nil, err
			}
			if vector := blobToFloat32(blob); len(vector) == len(embedding) {
				similarities[id] = clampSimilarity(cosineSimilarity(embedding, vector))
			}
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return nil, err
		}
		if err := rows.Close(); err != nil {
			return nil, err
		}
	}
	return similarities, nil
}

package conv

import (
	"context"
	"database/sql"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
)

// RecallIndexPath returns the path of the recall index's manifest.
func (s *Store) RecallIndexPath() string {
	return s.recallPath
}

// RefreshRecallIndex brings the recall index up to date with the stored
// turns, unless it already matches them, and returns the number of turns it
// holds. It runs no model, and recall uses the index only while it matches
// the stored turns, so call it after storing sessions.
//
// When this store made every write since the index was current, only the
// sessions it wrote are indexed again. Otherwise every stored turn is.
func (s *Store) RefreshRecallIndex(ctx context.Context) (int, error) {
	if index, release, err := s.acquireRecallIndex(ctx); err == nil {
		turns := index.documents[recallLevelTurn]
		release()
		return turns, nil
	}
	s.recallMu.Lock()
	defer s.recallMu.Unlock()
	if s.recall != nil {
		_ = s.recall.close()
		s.recall = nil
	}
	// One writer at a time reads the index, derives the next and removes the
	// files that one no longer needs.
	unlock, err := lockRecallIndex(filepath.Join(filepath.Dir(s.recallPath), convRecallLockFileName))
	if err != nil {
		return 0, fmt.Errorf("lock the recall index: %w", err)
	}
	defer unlock()

	// The index as it is, when there is one that this version reads.
	current, _ := openRecallIndex(s.recallPath)
	if current != nil {
		defer func() { _ = current.close() }()
	}
	manifest, written, err := s.buildRecallIndex(ctx, current)
	if err == nil {
		err = publishRecallIndex(s.recallPath, manifest, written)
	}
	if err != nil {
		for _, file := range written {
			_ = os.Remove(file.path)
		}
		return 0, err
	}
	return int(manifest.documents[recallLevelTurn]), nil
}

// lockRecallIndex takes the lock that writers of the recall index hold, and
// returns the function that releases it.
func lockRecallIndex(path string) (unlock func(), err error) {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	for {
		err = syscall.Flock(int(file.Fd()), syscall.LOCK_EX)
		if err != syscall.EINTR {
			break
		}
	}
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	return func() {
		_ = syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
		_ = file.Close()
	}, nil
}

// publishRecallIndex moves the segment files just written into place, makes
// manifest the index at path, and removes the segments it does not list. The
// caller holds the writers' lock.
//
// The segments reached the disk before anything written here does (see
// recallSyncSegment), so a manifest never lists one that a power failure can
// leave incomplete. The manifest is not synced: it carries a checksum, and
// one that is cut short or that lists a segment since removed is rejected
// when it is opened, after which the next refresh indexes every stored turn.
func publishRecallIndex(path string, manifest *recallManifest, written []*recallSegmentFile) error {
	dir := filepath.Dir(path)
	for _, file := range written {
		final := filepath.Join(dir, recallSegmentName(file.id))
		if err := os.Rename(file.path, final); err != nil {
			return fmt.Errorf("publish recall index segment: %w", err)
		}
		file.path = final
	}
	staging, err := os.CreateTemp(dir, ".recall_index-*.manifest.tmp")
	if err != nil {
		return fmt.Errorf("create recall index staging file: %w", err)
	}
	_, err = staging.Write(manifest.encode())
	if closeErr := staging.Close(); err == nil {
		err = closeErr
	}
	if err == nil {
		err = os.Rename(staging.Name(), path)
	}
	if err != nil {
		_ = os.Remove(staging.Name())
		return fmt.Errorf("publish recall index: %w", err)
	}

	listed := make(map[string]struct{}, len(manifest.segments))
	for i := range manifest.segments {
		listed[recallSegmentName(manifest.segments[i].id)] = struct{}{}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil // the index is published; the files left over are removed next time
	}
	for _, entry := range entries {
		name := entry.Name()
		switch {
		case strings.HasPrefix(name, "recall_index.") && strings.HasSuffix(name, ".seg"):
			if _, ok := listed[name]; !ok {
				_ = os.Remove(filepath.Join(dir, name))
			}
		case strings.HasPrefix(name, ".recall_index-") && (strings.HasSuffix(name, ".seg.tmp") || strings.HasSuffix(name, ".manifest.tmp")):
			// Left by a writer that did not finish: none is at work now.
			_ = os.Remove(filepath.Join(dir, name))
		}
	}
	return nil
}

// buildRecallIndex writes the segments that the index of the stored turns
// needs beyond those of current, and returns its manifest with the files
// written, which are still at their staging paths. current is the index as it
// is, or nil.
func (s *Store) buildRecallIndex(ctx context.Context, current *recallIndex) (*recallManifest, []*recallSegmentFile, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("read conversations for the recall index: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	var generation int64
	if err := tx.QueryRowContext(ctx, `
		SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM conv_metadata WHERE key = ?), 0)
	`, convTQVectorGenerationKey).Scan(&generation); err != nil {
		return nil, nil, fmt.Errorf("read conversations for the recall index: %w", err)
	}
	if current != nil {
		if writes, ok := s.writesBetween(current.generation, generation); ok {
			manifest, written, err := s.updateRecallIndex(ctx, tx, current, generation, writes)
			if err == nil {
				s.recallDerived++
				return manifest, written, nil
			}
			for _, file := range written {
				_ = os.Remove(file.path)
			}
			if !errors.Is(err, errRecallIndexCorrupt) {
				return nil, nil, fmt.Errorf("read conversations for the recall index: %w", err)
			}
			// A segment cannot be read back: index every stored turn again.
		}
	}
	manifest, written, err := s.rebuildRecallIndex(ctx, tx, generation)
	if err != nil {
		return nil, written, fmt.Errorf("read conversations for the recall index: %w", err)
	}
	return manifest, written, nil
}

// recallTurnsQuery reads the turns of one session in turn order.
const recallTurnsQuery = `
	SELECT turn_index, ` + turnContentColumns + `
	FROM conv_turns WHERE session_id = ? ORDER BY turn_index`

// readRecallTurns appends the turns of a session to turns.
func readRecallTurns(ctx context.Context, statement *sql.Stmt, sessionID string, turns []Turn) ([]Turn, error) {
	rows, err := statement.QueryContext(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	for rows.Next() {
		var turn Turn
		if err := rows.Scan(&turn.Index, &turn.UserContent, &turn.AssistContent); err != nil {
			return nil, err
		}
		if turn.Index < 0 {
			return nil, fmt.Errorf("session %s has negative turn index %d", sessionID, turn.Index)
		}
		turns = append(turns, turn)
	}
	return turns, rows.Err()
}

// rebuildRecallIndex indexes every stored session into one segment.
func (s *Store) rebuildRecallIndex(ctx context.Context, tx *sql.Tx, generation int64) (*recallManifest, []*recallSegmentFile, error) {
	type sessionRow struct{ id, project string }
	var sessions []sessionRow
	rows, err := tx.QueryContext(ctx, `SELECT id, COALESCE(project_path, '') FROM conv_sessions`)
	if err != nil {
		return nil, nil, err
	}
	for rows.Next() {
		var row sessionRow
		if err := rows.Scan(&row.id, &row.project); err != nil {
			_ = rows.Close()
			return nil, nil, err
		}
		sessions = append(sessions, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, nil, err
	}
	manifest := &recallManifest{generation: generation}
	if len(sessions) == 0 {
		return manifest, nil, nil
	}
	// A segment finds sessions by binary search, so order them as Go
	// compares strings, whatever the database's collation.
	slices.SortFunc(sessions, func(a, b sessionRow) int { return strings.Compare(a.id, b.id) })

	statement, err := tx.PrepareContext(ctx, recallTurnsQuery)
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = statement.Close() }()
	builder, err := newRecallSegmentBuilder(filepath.Dir(s.recallPath))
	if err != nil {
		return nil, nil, err
	}
	var turns []Turn
	for _, session := range sessions {
		if turns, err = readRecallTurns(ctx, statement, session.id, turns[:0]); err != nil {
			builder.discard()
			return nil, nil, err
		}
		builder.addSession(session.id, session.project, turns)
	}
	file, err := builder.writeSegment()
	if err != nil {
		return nil, nil, err
	}
	manifest.add(file)
	return manifest, []*recallSegmentFile{file}, nil
}

// add lists a segment just written, all of whose sessions are live.
func (m *recallManifest) add(file *recallSegmentFile) {
	m.segments = append(m.segments, recallManifestSegment{id: file.id, size: file.size, sessions: file.documents[recallLevelSession]})
	for level := range m.documents {
		m.documents[level] += uint64(file.documents[level])
		m.totals[level] += file.totals[level]
	}
}

// recallSessionInput is a session to index: one read from the database, with
// its turns, or a live session of a segment.
type recallSessionInput struct {
	id, project string
	turns       []Turn
	segment     *recallSegment
	session     uint32
}

// recallSegmentState is a segment of the index being replaced, with the
// sessions that are dead in the index being made.
type recallSegmentState struct {
	segment     *recallSegment
	dead        []byte
	deadCount   int
	corrections []uint32
	killed      []uint32 // the sessions that were live in the index being replaced
}

func (state *recallSegmentState) isDead(session uint32) bool {
	return state.dead != nil && state.dead[session>>3]&(1<<(session&7)) != 0
}

// kill marks a live session dead.
func (state *recallSegmentState) kill(session uint32) {
	if len(state.killed) == 0 {
		// The bits so far belong to the manifest being replaced.
		dead := make([]byte, (state.segment.documents[recallLevelSession]+7)/8)
		copy(dead, state.dead)
		state.dead = dead
	}
	state.dead[session>>3] |= 1 << (session & 7)
	state.deadCount++
	state.killed = append(state.killed, session)
}

// live returns how many documents of the state's live sessions there are at
// each level and how long they are together.
func (state *recallSegmentState) live() (documents [3]int, totals [3]uint64) {
	segment := state.segment
	documents, totals = segment.documents, segment.totals
	if state.deadCount == 0 {
		return documents, totals
	}
	for session := 0; session < segment.documents[recallLevelSession]; session++ {
		if !state.isDead(uint32(session)) {
			continue
		}
		deadDocuments, deadTotals := segment.sessionSize(uint32(session))
		for level := range documents {
			documents[level] -= deadDocuments[level]
			totals[level] -= deadTotals[level]
		}
	}
	return documents, totals
}

// correct adds to the state's corrections the documents of the sessions
// killed: for each of their terms, how many of their turns, exchanges and
// sessions hold it. The segment holds their text, which is analyzed again.
func (state *recallSegmentState) correct() error {
	if len(state.killed) == 0 {
		return nil
	}
	segment := state.segment
	scratch := newRecallBuilder()
	var turns []Turn
	for _, session := range state.killed {
		id, project, sessionTurns, err := segment.sessionInput(session, turns[:0])
		if err != nil {
			return err
		}
		scratch.addSession(id, project, sessionTurns)
		turns = sessionTurns
	}
	counts := make(map[uint32][3]uint32, len(scratch.terms)+len(state.corrections)/4)
	for i := 0; i < len(state.corrections); i += 4 {
		counts[state.corrections[i]] = [3]uint32{state.corrections[i+1], state.corrections[i+2], state.corrections[i+3]}
	}
	for i := range scratch.terms {
		term := &scratch.terms[i]
		if term.count == [3]uint32{} {
			continue
		}
		id, ok := segment.term(term.text)
		if !ok {
			return errRecallIndexCorrupt
		}
		count := counts[uint32(id)]
		for level := range count {
			count[level] += term.count[level]
		}
		counts[uint32(id)] = count
	}
	ids := make([]uint32, 0, len(counts))
	for id := range counts {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	corrections := make([]uint32, 0, 4*len(ids))
	for _, id := range ids {
		count := counts[id]
		// A term is in no more dead documents than documents.
		meta := segment.termMeta[int(id)*recallTermMetaBytes:]
		for level := range count {
			if count[level] > binary.LittleEndian.Uint32(meta[8+4*level:]) {
				return errRecallIndexCorrupt
			}
		}
		corrections = append(corrections, id, count[0], count[1], count[2])
	}
	state.corrections = corrections
	return nil
}

// updateRecallIndex derives the index of generation from current and from
// what writes changed: it indexes the sessions they changed into a new
// segment and marks their earlier copies dead. Segments are merged as
// described at recallMaxSmallSegments.
func (s *Store) updateRecallIndex(ctx context.Context, tx *sql.Tx, current *recallIndex, generation int64, writes []storeWrite) (_ *recallManifest, written []*recallSegmentFile, err error) {
	dirty := make(map[string]struct{})
	for _, write := range writes {
		for _, id := range write.sessions {
			dirty[id] = struct{}{}
		}
	}

	// The changed sessions as they are stored now. One that is not stored
	// any more only loses its earlier copies.
	var inputs []recallSessionInput
	changedTurns := 0
	if len(dirty) > 0 {
		statement, err := tx.PrepareContext(ctx, recallTurnsQuery)
		if err != nil {
			return nil, nil, err
		}
		defer func() { _ = statement.Close() }()
		for id := range dirty {
			input := recallSessionInput{}
			err := tx.QueryRowContext(ctx, `SELECT id, COALESCE(project_path, '') FROM conv_sessions WHERE id = ?`, id).Scan(&input.id, &input.project)
			if errors.Is(err, sql.ErrNoRows) {
				continue
			}
			if err != nil {
				return nil, nil, err
			}
			if input.turns, err = readRecallTurns(ctx, statement, id, nil); err != nil {
				return nil, nil, err
			}
			changedTurns += len(input.turns)
			inputs = append(inputs, input)
		}
	}

	states := make([]*recallSegmentState, 0, len(current.segments))
	for _, segment := range current.segments {
		state := &recallSegmentState{segment: segment, dead: segment.dead, deadCount: segment.deadCount, corrections: segment.corrections}
		for id := range dirty {
			if session, ok := segment.sessionNumber(id); ok && !state.isDead(session) {
				state.kill(session)
			}
		}
		// A segment without a live session is dropped.
		if state.deadCount < segment.documents[recallLevelSession] {
			states = append(states, state)
		}
	}

	// Which segments the new one absorbs: every other one when the small
	// segments have grown large against the first or the first is mostly
	// dead, the small ones when there are many, and none otherwise.
	var merged []*recallSegmentState
	if len(states) > 0 {
		base, small := states[0], states[1:]
		baseLive, _ := base.live()
		smallTurns := changedTurns
		for _, state := range small {
			live, _ := state.live()
			smallTurns += live[recallLevelTurn]
		}
		baseDead := base.segment.documents[recallLevelTurn] - baseLive[recallLevelTurn]
		switch {
		case smallTurns > max(recallSmallTurns, baseLive[recallLevelTurn]/4) || baseDead > baseLive[recallLevelTurn]/2:
			merged, states = states, nil
		case len(small)+1 > recallMaxSmallSegments:
			merged, states = small, states[:1]
		}
	}
	for _, state := range merged {
		segment := state.segment
		for session := 0; session < segment.documents[recallLevelSession]; session++ {
			if !state.isDead(uint32(session)) {
				inputs = append(inputs, recallSessionInput{id: segment.sessionID(uint32(session)), segment: segment, session: uint32(session)})
			}
		}
	}

	manifest := &recallManifest{generation: generation}
	for _, state := range states {
		if err := state.correct(); err != nil {
			return nil, nil, err
		}
		segment := state.segment
		listed := recallManifestSegment{
			id:          segment.id,
			size:        uint64(len(segment.data)),
			sessions:    segment.documents[recallLevelSession],
			deadCount:   state.deadCount,
			corrections: state.corrections,
		}
		if state.deadCount > 0 {
			listed.dead = state.dead
		}
		manifest.segments = append(manifest.segments, listed)
		documents, totals := state.live()
		for level := range documents {
			manifest.documents[level] += uint64(documents[level])
			manifest.totals[level] += totals[level]
		}
	}
	if len(inputs) == 0 {
		return manifest, nil, nil
	}

	// Each session is live in one place, so the IDs differ.
	slices.SortFunc(inputs, func(a, b recallSessionInput) int { return strings.Compare(a.id, b.id) })
	builder, err := newRecallSegmentBuilder(filepath.Dir(s.recallPath))
	if err != nil {
		return nil, nil, err
	}
	var turns []Turn
	for i := range inputs {
		input := &inputs[i]
		if input.segment == nil {
			builder.addSession(input.id, input.project, input.turns)
			continue
		}
		id, project, sessionTurns, err := input.segment.sessionInput(input.session, turns[:0])
		if err != nil {
			builder.discard()
			return nil, nil, err
		}
		builder.addSession(id, project, sessionTurns)
		turns = sessionTurns
	}
	file, err := builder.writeSegment()
	if err != nil {
		return nil, nil, err
	}
	manifest.add(file)
	return manifest, []*recallSegmentFile{file}, nil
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
		exchange uint64
	}
	candidates := make([]candidate, len(hits))
	ids := make([]string, len(hits))
	for i, hit := range hits {
		sessionID, turnIndex, id := index.turnID(hit)
		candidates[i] = candidate{
			result:   SearchResult{TurnID: id, SessionID: sessionID, TurnIndex: turnIndex, Score: float64(hit.score), MatchType: "contextual"},
			exchange: index.exchange(hit),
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
	seen := make(map[uint64]struct{}, limit)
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
	shown := make(map[recallSessionRef][]uint32) // session -> turns to read
	var order []recallSessionRef
	for _, result := range results {
		session, ok := index.session(result.SessionID)
		if !ok {
			continue
		}
		segment := index.segments[session.segment]
		turn, ok := segment.turnNumber(session.session, result.TurnIndex)
		if !ok {
			continue
		}
		turns, seen := shown[session]
		if !seen {
			order = append(order, session)
			turns = segment.tail(session.session, 2, turns)
		}
		shown[session] = segment.frame(turn, turns)
	}
	type turnKey struct {
		sessionID string
		turnIndex int
	}
	sessionIDs := make([]any, 0, len(order))
	var turnIDs []any
	var turnKeys []turnKey
	for _, session := range order {
		segment := index.segments[session.segment]
		turns := shown[session]
		slices.Sort(turns)
		id := segment.sessionID(session.session)
		sessionIDs = append(sessionIDs, id)
		for _, turn := range slices.Compact(turns) {
			turnIndex := int(segment.turnIndex[turn])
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

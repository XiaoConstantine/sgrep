package conv

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"
)

// rankedTurn is a search hit in terms that do not depend on how the index is
// split into segments.
type rankedTurn struct {
	Session string
	Turn    int
	Score   uint32 // the bits of the score
	Frame   []int  // stored indexes of the turns that frame the hit
	Tail    []int  // stored indexes of the session's last turns with an assistant message
}

func describeRecallHits(index *recallIndex, hits []recallHit) []rankedTurn {
	described := make([]rankedTurn, len(hits))
	for i, hit := range hits {
		segment := index.segments[hit.segment]
		session := segment.exchangeSession[segment.turnExchange[hit.turn]]
		described[i] = rankedTurn{
			Session: segment.sessionID(session),
			Turn:    int(segment.turnIndex[hit.turn]),
			Score:   math.Float32bits(hit.score),
		}
		for _, turn := range segment.frame(hit.turn, nil) {
			described[i].Frame = append(described[i].Frame, int(segment.turnIndex[turn]))
		}
		for _, turn := range segment.tail(session, 2, nil) {
			described[i].Tail = append(described[i].Tail, int(segment.turnIndex[turn]))
		}
	}
	return described
}

// fullRecallIndex indexes every stored turn of store into one segment, as a
// refresh does when it cannot derive the index, and opens the result without
// making it the store's index.
func fullRecallIndex(t *testing.T, store *Store, generation int64) *recallIndex {
	t.Helper()
	ctx := context.Background()
	tx, err := store.db.BeginTx(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback() }()
	manifest, written, err := store.rebuildRecallIndex(ctx, tx, generation)
	if err != nil {
		t.Fatal(err)
	}
	// Its segment goes to a directory of its own: the store's directory
	// holds what the store published.
	dir := filepath.Join(filepath.Dir(store.recallPath), "full")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, file := range written {
		final := filepath.Join(dir, recallSegmentName(file.id))
		if err := os.Rename(file.path, final); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Remove(final) })
	}
	// The manifest's encoding is part of what readers see.
	manifest, err = decodeRecallManifest(manifest.encode())
	if err != nil {
		t.Fatal(err)
	}
	index, err := openRecallManifest(dir, manifest)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = index.close() })
	return index
}

// An index that a store brings up to date from its own writes must rank as
// an index built from every stored turn does: the same turns in the same
// order with the same scores to the bit, framed by the same turns.
func TestRecallIndexDerivedFromOwnWritesRanksAsAFullRebuild(t *testing.T) {
	defer func(segments, turns int) { recallMaxSmallSegments, recallSmallTurns = segments, turns }(recallMaxSmallSegments, recallSmallTurns)
	for _, limits := range []struct{ segments, turns int }{{3, 60}, {8, 4096}, {1, 10}} {
		t.Run(fmt.Sprintf("segments=%d,turns=%d", limits.segments, limits.turns), func(t *testing.T) {
			recallMaxSmallSegments, recallSmallTurns = limits.segments, limits.turns
			testRecallIndexDerivation(t, int64(limits.segments*1000+limits.turns))
		})
	}
}

func testRecallIndexDerivation(t *testing.T, seed int64) {
	ctx := context.Background()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	rng := rand.New(rand.NewSource(seed))

	// Few words and few sentences, so that turns share terms, several turns
	// have the same text and scores tie.
	words := strings.Fields("deploy release rollback migration schema index cache token budget parser 东京 数据库 迁移 zebra quartz")
	sentence := func() string {
		n := 1 + rng.Intn(6)
		parts := make([]string, n)
		for i := range parts {
			parts[i] = words[rng.Intn(len(words))]
		}
		return strings.Join(parts, " ")
	}
	long := strings.Repeat("the release notes mention the parser and the cache. ", 20) // past the session level's cut
	text := func() string {
		switch rng.Intn(12) {
		case 0:
			return long + sentence()
		case 1:
			return "deploy release" // a common exact text
		}
		return sentence()
	}
	projects := []string{"/repo/a", "/repo/a/sub", "/repo/b", "", "relative"}
	ids := []string{"a", "a:b", "a0", "B", "b", "session-10", "session-9", "ß", "z"}
	sessions := map[string]*Session{}
	started := time.Date(2026, 3, 1, 8, 0, 0, 0, time.UTC)
	newTurn := func(index int) Turn {
		turn := Turn{Index: index, AssistContent: text()}
		if rng.Intn(3) != 0 { // a turn without a prompt continues the exchange
			turn.UserContent = text()
		}
		if rng.Intn(8) == 0 {
			turn.AssistContent = ""
		}
		return turn
	}
	storeSession := func(session *Session) {
		t.Helper()
		if err := store.StoreSession(ctx, session); err != nil {
			t.Fatal(err)
		}
	}
	pick := func() *Session {
		known := make([]string, 0, len(sessions))
		for id := range sessions {
			known = append(known, id)
		}
		sort.Strings(known)
		return sessions[known[rng.Intn(len(known))]]
	}

	queries := [][]string{}
	for i := 0; i < 12; i++ {
		queries = append(queries, recallQueryTerms(sentence()))
	}
	queries = append(queries, recallQueryTerms("deploy release"), recallQueryTerms("absent"), recallQueryTerms("the release notes mention the parser"))
	roots := [][]string{nil, {"/repo/a"}, {"/repo/b", "/repo/a/sub"}}

	// What the rounds exercised: merges of segments, indexes of several
	// segments, segments that keep dead sessions, hits, and hits of equal
	// score that are in different segments.
	most, merges, split, corrected, hits, ties := 0, 0, 0, 0, 0, 0
	for round := 0; round < 150; round++ {
		before, err := store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		for operations := 1 + rng.Intn(3); operations > 0; operations-- {
			switch op := rng.Intn(12); {
			case len(sessions) == 0 || (op == 0 && len(sessions) < len(ids)):
				id := ids[len(sessions)]
				session := &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: projects[rng.Intn(len(projects))], StartedAt: started}
				for i := rng.Intn(5); i > 0; i-- { // some sessions start without turns
					session.Turns = append(session.Turns, newTurn(len(session.Turns)*2))
				}
				sessions[id] = session
				storeSession(session)
			case op <= 5: // a session gains turns
				session := pick()
				next := 0
				if n := len(session.Turns); n > 0 {
					next = session.Turns[n-1].Index + 1 + rng.Intn(2)
				}
				for i := 1 + rng.Intn(3); i > 0; i-- {
					session.Turns = append(session.Turns, newTurn(next))
					next += 1 + rng.Intn(2)
				}
				storeSession(session)
			case op <= 7: // a turn is rewritten
				if session := pick(); len(session.Turns) > 0 {
					at := rng.Intn(len(session.Turns))
					session.Turns[at] = newTurn(session.Turns[at].Index)
					storeSession(session)
				}
			case op == 8: // a turn goes
				if session := pick(); len(session.Turns) > 0 {
					at := rng.Intn(len(session.Turns))
					session.Turns = append(session.Turns[:at:at], session.Turns[at+1:]...)
					storeSession(session)
				}
			case op == 9: // a session moves to another project
				session := pick()
				session.ProjectPath = projects[rng.Intn(len(projects))]
				storeSession(session)
			case op == 10: // a session is stored again as it is
				storeSession(pick())
			default: // an embedding alone changes: no session does
				if session := pick(); len(session.Turns) > 0 {
					if err := store.StoreTurnEmbedding(ctx, fmt.Sprintf("%s:%d", session.ID, session.Turns[0].Index), make([]float32, defaultDims)); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
		turns := 0
		for _, session := range sessions {
			turns += len(session.Turns)
		}
		after, err := store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		derivedBefore := store.recallDerived
		count, err := store.RefreshRecallIndex(ctx)
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		if count != turns {
			t.Fatalf("round %d: the index holds %d turns, the store %d", round, count, turns)
		}
		// The first index is built from every turn; each later one is
		// derived, unless the round wrote nothing and the index stands.
		wantDerived := derivedBefore
		if round > 0 && after != before {
			wantDerived++
		}
		if store.recallDerived != wantDerived {
			t.Fatalf("round %d: %d indexes derived from the previous one, want %d (generation %d -> %d)", round, store.recallDerived, wantDerived, before, after)
		}

		derived, err := openRecallIndex(store.recallPath)
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		full := fullRecallIndex(t, store, after)
		if derived.documents != full.documents || derived.averages != full.averages {
			t.Fatalf("round %d: documents %v and averages %v, a full rebuild has %v and %v", round, derived.documents, derived.averages, full.documents, full.averages)
		}
		segments := len(derived.segments)
		if segments > most {
			most = segments
		} else if segments < most {
			merges++
			most = segments
		}
		if segments > 1 {
			split++
		}
		for _, segment := range derived.segments {
			if segment.deadCount > 0 && len(segment.corrections) > 0 {
				corrected++
				break
			}
		}
		for _, terms := range queries {
			for _, within := range roots {
				for _, limit := range []int{3, 200} {
					got, err := derived.search(terms, within, limit)
					if err != nil {
						t.Fatalf("round %d: search %v: %v", round, terms, err)
					}
					want, err := full.search(terms, within, limit)
					if err != nil {
						t.Fatal(err)
					}
					if a, b := describeRecallHits(derived, got), describeRecallHits(full, want); !reflect.DeepEqual(a, b) {
						t.Fatalf("round %d: %v within %v, best %d, over %d segments:\n got %+v\nwant %+v", round, terms, within, limit, len(derived.segments), a, b)
					}
					hits += len(got)
					for i := 1; i < len(got); i++ {
						if got[i].score == got[i-1].score && got[i].segment != got[i-1].segment {
							ties++
						}
					}
				}
			}
		}
		// What recall reads through the store is the same with either index.
		type answer struct {
			Results  []SearchResult
			Sessions map[string]*Session
		}
		ask := func(query string, within []string) answer {
			t.Helper()
			results, err := store.RecallSearch(ctx, query, nil, within, 5)
			if err != nil {
				t.Fatalf("round %d: recall %q: %v", round, query, err)
			}
			sessions, err := store.RecallExcerpts(ctx, results)
			if err != nil {
				t.Fatalf("round %d: excerpts of %q: %v", round, query, err)
			}
			return answer{results, sessions}
		}
		asked := []string{"deploy release", "cache parser schema", "数据库 迁移", "zebra"}
		var answers []answer
		for _, query := range asked {
			for _, within := range roots {
				answers = append(answers, ask(query, within))
			}
		}
		store.recallMu.Lock()
		own := store.recall
		store.recall = full
		store.recallMu.Unlock()
		for i, query := range asked {
			for j, within := range roots {
				if got, want := answers[i*len(roots)+j], ask(query, within); !reflect.DeepEqual(got, want) {
					t.Fatalf("round %d: recall of %q within %v:\n got %+v\nwant %+v", round, query, within, got, want)
				}
			}
		}
		store.recallMu.Lock()
		store.recall = own
		store.recallMu.Unlock()
		// Every live session is found, with its turns.
		for id, session := range sessions {
			ref, ok := derived.session(id)
			if !ok {
				t.Fatalf("round %d: session %q is not in the index", round, id)
			}
			segment := derived.segments[ref.segment]
			first, end := segment.sessionTurns(ref.session)
			if int(end-first) != len(session.Turns) {
				t.Fatalf("round %d: session %q has %d turns in the index, %d stored", round, id, end-first, len(session.Turns))
			}
			for i, turn := range session.Turns {
				user, assistant, err := segment.turnText(first + uint32(i))
				if err != nil || string(user) != turn.UserContent || string(assistant) != turn.AssistContent || int(segment.turnIndex[first+uint32(i)]) != turn.Index {
					t.Fatalf("round %d: turn %d of session %q differs in the index (err %v)", round, turn.Index, id, err)
				}
			}
		}
		if err := derived.close(); err != nil {
			t.Fatal(err)
		}
		if err := full.close(); err != nil {
			t.Fatal(err)
		}
		// Only the listed segments stay in the directory.
		entries, err := os.ReadDir(filepath.Dir(store.recallPath))
		if err != nil {
			t.Fatal(err)
		}
		files := 0
		for _, entry := range entries {
			if strings.HasSuffix(entry.Name(), ".seg") || strings.HasSuffix(entry.Name(), ".tmp") {
				files++
			}
		}
		if files != segments {
			t.Fatalf("round %d: the index lists %d segments and %d segment and staging files are there", round, segments, files)
		}
	}
	if merges == 0 || split == 0 || corrected == 0 || hits == 0 || ties == 0 {
		t.Fatalf("the rounds did not exercise the index: %d merges, %d indexes of several segments, %d with dead sessions in a segment, %d hits, %d ties across segments", merges, split, corrected, hits, ties)
	}
	t.Logf("%d merges, %d indexes of several segments, %d with dead sessions in a segment, %d hits, %d ties across segments", merges, split, corrected, hits, ties)
}

// A session that is not stored any more is not in the index either: its
// copies are dead, and neither a search nor a lookup nor an excerpt finds it.
// No write of sgrep's removes a session; something else may.
func TestRecallIndexLosesASessionThatIsNotStoredAnyMore(t *testing.T) {
	ctx := context.Background()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	started := time.Date(2026, 3, 1, 8, 0, 0, 0, time.UTC)
	session := func(id string, answers ...string) *Session {
		session := &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: "/repo", StartedAt: started}
		for i, answer := range answers {
			session.Turns = append(session.Turns, Turn{Index: i, UserContent: "how do we deploy", AssistContent: answer})
		}
		return session
	}
	// The session that stays is much the longer one, so that the index
	// keeps its segment when the other goes, and marks the other dead in it.
	kept := session("kept", strings.Split(strings.Repeat("with the release script,", 12), ",")[:12]...)
	for _, stored := range []*Session{kept, session("gone", "with the release script", "and a rollback")} {
		if err := store.StoreSession(ctx, stored); err != nil {
			t.Fatal(err)
		}
	}
	if turns, err := store.RefreshRecallIndex(ctx); err != nil || turns != 14 {
		t.Fatalf("the index holds %d turns, %v", turns, err)
	}
	found, err := store.RecallSearch(ctx, "deploy release rollback", nil, nil, 8)
	if err != nil {
		t.Fatal(err)
	}
	named := func(results []SearchResult) map[string]bool {
		sessions := map[string]bool{}
		for _, result := range results {
			sessions[result.SessionID] = true
		}
		return sessions
	}
	if sessions := named(found); !sessions["kept"] || !sessions["gone"] {
		t.Fatalf("the search found %+v", found)
	}

	// The session is written once more, and then it goes.
	if err := store.StoreSession(ctx, session("gone", "with the release script", "and a rollback", "or not at all")); err != nil {
		t.Fatal(err)
	}
	for _, statement := range []string{`DELETE FROM conv_turns WHERE session_id = 'gone'`, `DELETE FROM conv_sessions WHERE id = 'gone'`} {
		if _, err := store.db.ExecContext(ctx, statement); err != nil {
			t.Fatal(err)
		}
	}
	derived := store.recallDerived
	if turns, err := store.RefreshRecallIndex(ctx); err != nil || turns != 12 {
		t.Fatalf("the index holds %d turns, %v", turns, err)
	}
	index, err := openRecallIndex(store.recallPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = index.close() }()
	// The index was derived from the one before, which held the session:
	// its copy is there, and dead.
	dead := 0
	for _, segment := range index.segments {
		dead += segment.deadCount
	}
	if store.recallDerived != derived+1 || dead != 1 {
		t.Fatalf("%d indexes were derived and %d sessions are dead in this one, want one of each", store.recallDerived-derived, dead)
	}
	if _, ok := index.session("gone"); ok {
		t.Error("the index finds the session that is not stored any more")
	}
	if _, ok := index.session("kept"); !ok {
		t.Error("the index does not find the session that is stored")
	}
	now, err := store.RecallSearch(ctx, "deploy release rollback", nil, nil, 8)
	if err != nil {
		t.Fatal(err)
	}
	if sessions := named(now); !sessions["kept"] || sessions["gone"] {
		t.Errorf("the search found %+v", now)
	}
	// What an earlier search found of it has no excerpt.
	excerpts, err := store.RecallExcerpts(ctx, found)
	if err != nil {
		t.Fatal(err)
	}
	if excerpts["kept"] == nil || excerpts["gone"] != nil || len(excerpts) != 1 {
		t.Errorf("the excerpts are of %d sessions: %+v", len(excerpts), excerpts)
	}
}

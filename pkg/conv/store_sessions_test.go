package conv

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"
)

// sessionIndexing is a store with its indexers, and a second store on the
// same database, as another process has.
type sessionIndexing struct {
	store, other             *Store
	indexer, forced, foreign *Indexer
}

func newSessionIndexing(t *testing.T, embedder DocumentEmbedder, budget int) *sessionIndexing {
	t.Helper()
	path := filepath.Join(t.TempDir(), "conv.db")
	open := func() *Store {
		store, err := NewStore(StoreConfig{DBPath: path, Dims: defaultDims})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = store.Close() })
		store.sessionBudget = budget
		return store
	}
	store, other := open(), open()
	return &sessionIndexing{
		store:   store,
		other:   other,
		indexer: NewIndexer(IndexerConfig{Store: store, Embedder: embedder}),
		forced:  NewIndexer(IndexerConfig{Store: store, Embedder: embedder, Force: true}),
		foreign: NewIndexer(IndexerConfig{Store: other, Embedder: embedder}),
	}
}

func indexSession(t *testing.T, indexer *Indexer, session *Session) *IndexResult {
	t.Helper()
	result, err := indexer.IndexSessions(context.Background(), []*Session{session})
	if err != nil || len(result.Errors) != 0 {
		t.Fatalf("index %s: result=%+v err=%v", session.ID, result, err)
	}
	return result
}

// A store that indexes sessions from what it remembers of them must end up
// holding what a store holds that reads every session back, whatever is done
// to the sessions and to the store in between: by this store, by another
// store on the same database, and by a writer that changes embeddings without
// advancing the generation. The files derived from it must be those a rebuild
// from every row gives.
func TestIndexingFromRememberedSessionsStoresWhatReadingThemBackStores(t *testing.T) {
	ctx := context.Background()
	embedder := &contentEmbedder{}
	remembering := newSessionIndexing(t, embedder, 0)
	reading := newSessionIndexing(t, embedder, -1)
	sides := []*sessionIndexing{remembering, reading}
	rng := rand.New(rand.NewSource(23))
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)

	words := strings.Fields("deploy release rollback migration schema index cache token budget parser")
	sentence := func() string {
		n := 1 + rng.Intn(5)
		parts := make([]string, n)
		for i := range parts {
			parts[i] = words[rng.Intn(len(words))]
		}
		return strings.Join(parts, " ")
	}
	sessions := map[string]*Session{}
	newTurn := func(index int) Turn {
		turn := Turn{Index: index, AssistContent: sentence(), Timestamp: started.Add(time.Duration(index) * time.Minute)}
		if rng.Intn(3) != 0 {
			turn.UserContent = sentence()
		}
		return turn
	}
	pick := func() *Session {
		ids := make([]string, 0, len(sessions))
		for id := range sessions {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		return sessions[ids[rng.Intn(len(ids))]]
	}
	grow := func(session *Session) {
		last := session.Turns[len(session.Turns)-1].Index
		for i := 1 + rng.Intn(2); i > 0; i-- {
			last++
			session.Turns = append(session.Turns, newTurn(last))
		}
	}
	each := func(do func(side *sessionIndexing)) {
		for _, side := range sides {
			do(side)
		}
	}
	index := func(session *Session) {
		each(func(side *sessionIndexing) { indexSession(t, side.indexer, session) })
	}
	vector := func(text string) []float32 {
		vectors, err := embedder.EmbedDocuments(ctx, []string{text})
		if err != nil {
			t.Fatal(err)
		}
		return vectors[0]
	}
	exec := func(side *sessionIndexing, statement string, args ...any) {
		t.Helper()
		if _, err := side.other.db.ExecContext(ctx, statement, args...); err != nil {
			t.Fatal(err)
		}
	}

	queries := [][]string{recallQueryTerms("deploy release"), recallQueryTerms("cache parser schema"), recallQueryTerms("budget")}
	roots := [][]string{nil, {"/repo/a"}, {"/repo/b"}}
	// checkDerived compares the sidecar and the recall index of a store
	// with those a rebuild from every row gives.
	checkDerived := func(round int, store *Store) {
		t.Helper()
		if _, err := store.RebuildTQVectorStore(ctx); err != nil && !strings.Contains(err.Error(), "have no embedding") {
			t.Fatalf("round %d: %v", round, err)
		}
		if want := fullSidecar(t, store); want != nil {
			got, err := os.ReadFile(store.TQVectorPath())
			if err != nil {
				t.Fatalf("round %d: %v", round, err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("round %d: the sidecar differs from a rebuild from every embedding", round)
			}
		}
		if _, err := store.RefreshRecallIndex(ctx); err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		generation, err := store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		derived, err := openRecallIndex(store.recallPath)
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		defer func() { _ = derived.close() }()
		if derived.generation != generation {
			t.Fatalf("round %d: the recall index is of generation %d, the store of %d", round, derived.generation, generation)
		}
		full := fullRecallIndex(t, store, generation)
		for _, terms := range queries {
			for _, within := range roots {
				got, err := derived.search(terms, within, 50)
				if err != nil {
					t.Fatal(err)
				}
				want, err := full.search(terms, within, 50)
				if err != nil {
					t.Fatal(err)
				}
				if a, b := describeRecallHits(derived, got), describeRecallHits(full, want); !reflect.DeepEqual(a, b) {
					t.Fatalf("round %d: %v within %v:\n got %+v\nwant %+v", round, terms, within, a, b)
				}
			}
		}
	}

	kinds := map[string]int{}
	for round := 0; round < 160; round++ {
		// A change that leaves the generation where it is shows in the
		// count of embeddings alone, so two of them between two looks at
		// the store could cancel out. No version of sgrep makes such
		// changes one embedding at a time; the rounds make one at most.
		unrecorded := false
		for operations := 1 + rng.Intn(3); operations > 0; operations-- {
			op := rng.Intn(20)
			if op >= 18 && unrecorded {
				op = 12
			}
			if len(sessions) == 0 || (op == 0 && len(sessions) < 6) {
				id := fmt.Sprintf("s%02d", len(sessions))
				session := &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: "/repo/a", GitBranch: "main", StartedAt: started, EndedAt: started}
				for i := 0; i < 1+rng.Intn(4); i++ {
					session.Turns = append(session.Turns, newTurn(i))
				}
				sessions[id] = session
				index(session)
				kinds["new"]++
				continue
			}
			session := pick()
			turn := &session.Turns[rng.Intn(len(session.Turns))]
			turnID := fmt.Sprintf("%s:%d", session.ID, turn.Index)
			switch {
			case op <= 5: // the session gains turns
				grow(session)
				index(session)
				kinds["grown"]++
			case op == 6: // a turn is rewritten
				turn.AssistContent += " " + sentence()
				index(session)
				kinds["rewritten"]++
			case op == 7 && len(session.Turns) > 1: // a turn goes
				at := rng.Intn(len(session.Turns))
				session.Turns = append(session.Turns[:at:at], session.Turns[at+1:]...)
				index(session)
				kinds["removed"]++
			case op == 8: // a turn changes in a column that is not its text
				turn.Timestamp = turn.Timestamp.Add(time.Hour)
				index(session)
				kinds["retouched"]++
			case op <= 10: // the session's row alone changes
				session.EndedAt = session.EndedAt.Add(time.Minute)
				session.GitBranch = fmt.Sprintf("branch-%d", rng.Intn(3))
				index(session)
				kinds["row"]++
			case op == 11: // the session moves to another project
				session.ProjectPath = []string{"/repo/a", "/repo/b"}[rng.Intn(2)]
				index(session)
				kinds["project"]++
			case op == 12: // nothing changed
				index(session)
				kinds["same"]++
			case op == 13: // every turn is embedded and stored again
				each(func(side *sessionIndexing) { indexSession(t, side.forced, session) })
				kinds["forced"]++
			case op == 14: // one embedding is stored by itself
				separate := vector(fmt.Sprintf("separate %d", round))
				each(func(side *sessionIndexing) {
					if err := side.store.StoreTurnEmbedding(ctx, turnID, separate); err != nil {
						t.Fatal(err)
					}
				})
				kinds["embedding"]++
			case op == 15: // the session is stored as text, which drops its embeddings
				each(func(side *sessionIndexing) {
					if err := side.store.StoreSession(ctx, session); err != nil {
						t.Fatal(err)
					}
				})
				kinds["text"]++
			case op == 16: // another store indexes the session after it grew
				grow(session)
				each(func(side *sessionIndexing) { indexSession(t, side.foreign, session) })
				kinds["foreign"]++
			case op == 17: // another store replaces one embedding
				separate := vector(fmt.Sprintf("foreign %d", round))
				each(func(side *sessionIndexing) {
					if err := side.other.StoreTurnEmbedding(ctx, turnID, separate); err != nil {
						t.Fatal(err)
					}
				})
				kinds["foreign embedding"]++
			case op == 18: // an embedding goes, and the generation stays
				var stored int
				if err := remembering.store.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM conv_turn_embeddings WHERE turn_id = ?`, turnID).Scan(&stored); err != nil {
					t.Fatal(err)
				}
				if stored == 0 {
					continue
				}
				each(func(side *sessionIndexing) { exec(side, `DELETE FROM conv_turn_embeddings WHERE turn_id = ?`, turnID) })
				unrecorded = true
				kinds["unrecorded removal"]++
			default: // an embedding of an older layout appears, and the generation stays
				var stored int
				if err := remembering.store.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM conv_turn_embeddings WHERE turn_id = ?`, turnID+":0").Scan(&stored); err != nil {
					t.Fatal(err)
				}
				if stored != 0 {
					continue
				}
				chunk := vector(fmt.Sprintf("chunk %d", round))
				each(func(side *sessionIndexing) { exec(side, turnEmbeddingInsertSQL(), turnID+":0", float32ToBlob(chunk)) })
				unrecorded = true
				kinds["unrecorded chunk"]++
			}
		}

		ids := make([]string, 0, len(sessions))
		for id := range sessions {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		got, want := readStoredState(t, remembering.store, ids...), readStoredState(t, reading.store, ids...)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("round %d: the store that remembers sessions holds\n%+v\nand the store that reads them back\n%+v", round, got, want)
		}
		a, err := remembering.store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		b, err := reading.store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if a != b {
			t.Fatalf("round %d: the store that remembers sessions is at generation %d, the other at %d", round, a, b)
		}
		checkDerived(round, remembering.store)
	}

	for _, kind := range []string{"new", "grown", "rewritten", "removed", "retouched", "row", "project", "same", "forced", "embedding", "text", "foreign", "foreign embedding", "unrecorded removal", "unrecorded chunk"} {
		if kinds[kind] < 3 {
			t.Errorf("%d operations of the kind %q: too few to tell", kinds[kind], kind)
		}
	}
	if reuses, reads := remembering.store.sessionReuses, remembering.store.sessionReads; reuses < 40 || reads < 20 {
		t.Errorf("the store that remembers sessions indexed %d from what it remembered and read %d back: too few of either to tell", reuses, reads)
	}
	if reuses := reading.store.sessionReuses + reading.other.sessionReuses; reuses != 0 {
		t.Errorf("the store that remembers nothing indexed %d sessions from what it remembered", reuses)
	}
}

// What is derived from the store reads the turns, their embeddings and each
// session's project. A snapshot that changes none of them is stored without
// advancing the generation, so that nothing is derived again.
func TestSnapshotThatChangesNoTurnLeavesTheGeneration(t *testing.T) {
	ctx := context.Background()
	side := newSessionIndexing(t, &contentEmbedder{}, 0)
	store := side.store
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)
	session := &Session{ID: "s", Agent: AgentClaudeCode, SourcePath: "/tmp/s", ProjectPath: "/repo/a", GitBranch: "main", StartedAt: started, EndedAt: started, Turns: []Turn{
		{Index: 0, UserContent: "how do we deploy", AssistContent: "with the release script", Timestamp: started},
		{Index: 1, AssistContent: "then tag the commit", Timestamp: started.Add(time.Minute)},
	}}
	generation := func() int64 {
		t.Helper()
		generation, err := store.ConversationGeneration(ctx)
		if err != nil {
			t.Fatal(err)
		}
		return generation
	}
	derive := func() (sidecar, manifest []byte) {
		t.Helper()
		if _, err := store.RebuildTQVectorStore(ctx); err != nil {
			t.Fatal(err)
		}
		if _, err := store.RefreshRecallIndex(ctx); err != nil {
			t.Fatal(err)
		}
		sidecar, err := os.ReadFile(store.TQVectorPath())
		if err != nil {
			t.Fatal(err)
		}
		manifest, err = os.ReadFile(store.recallPath)
		if err != nil {
			t.Fatal(err)
		}
		return sidecar, manifest
	}
	found := func(root string) int {
		t.Helper()
		results, err := store.RecallSearch(ctx, "release script", nil, []string{root}, 5)
		if err != nil {
			t.Fatal(err)
		}
		return len(results)
	}

	indexSession(t, side.indexer, session)
	first := generation()
	sidecar, manifest := derive()

	// The session's file gained lines that are not messages: it ends later.
	session.EndedAt = started.Add(time.Hour)
	session.GitBranch = "feature"
	if result := indexSession(t, side.indexer, session); result.SessionsIndexed != 1 {
		t.Fatalf("a session that ends later was not stored: %+v", result)
	}
	stored, err := store.GetSession(ctx, "s")
	if err != nil {
		t.Fatal(err)
	}
	if !stored.EndedAt.Equal(session.EndedAt) || stored.GitBranch != "feature" {
		t.Fatalf("the session's row was not stored: it ends at %v on branch %q", stored.EndedAt, stored.GitBranch)
	}
	if got := generation(); got != first {
		t.Fatalf("storing a session's row advanced the generation from %d to %d", first, got)
	}
	if again, index := derive(); !bytes.Equal(again, sidecar) || !bytes.Equal(index, manifest) {
		t.Fatal("storing a session's row changed what is derived from the store")
	}
	if result := indexSession(t, side.indexer, session); result.SessionsIndexed != 0 {
		t.Fatalf("an unchanged session was stored again: %+v", result)
	}
	if found("/repo/a") != 1 || found("/repo/b") != 0 {
		t.Fatalf("recall finds the session %d times in its project and %d times in another", found("/repo/a"), found("/repo/b"))
	}

	// The session's project is read by recall, so moving the session is a
	// change that what is derived has to follow.
	session.ProjectPath = "/repo/b"
	indexSession(t, side.indexer, session)
	if got := generation(); got != first+1 {
		t.Fatalf("moving a session to another project took the generation from %d to %d, want one more", first, got)
	}
	derive()
	if found("/repo/a") != 0 || found("/repo/b") != 1 {
		t.Fatalf("after the move recall finds the session %d times in its old project and %d times in its new one", found("/repo/a"), found("/repo/b"))
	}

	// So is a change of a turn, even in a column nothing derived reads.
	session.Turns[1].Timestamp = started.Add(2 * time.Minute)
	indexSession(t, side.indexer, session)
	if got := generation(); got != first+2 {
		t.Fatalf("changing a turn took the generation to %d, want %d", got, first+2)
	}

	// And so is an embedding that is written for a turn that had lost its
	// own, though no turn changes.
	if _, err := side.other.db.ExecContext(ctx, `DELETE FROM conv_turn_embeddings WHERE turn_id = 's:0'`); err != nil {
		t.Fatal(err)
	}
	session.EndedAt = started.Add(2 * time.Hour)
	indexSession(t, side.indexer, session)
	if missing, err := store.MissingEmbeddingsCountForSession(ctx, "s"); err != nil || missing != 0 {
		t.Fatalf("%d turns are without an embedding after indexing, err=%v", missing, err)
	}
	if got := generation(); got != first+3 {
		t.Fatalf("writing a turn's embedding took the generation to %d, want %d", got, first+3)
	}
}

// What a store remembers of a session is used only while it is what the
// store holds. Each way the store may have come to hold something else makes
// the store read the session back.
func TestRememberedSessionIsReadBackWhenTheStoreMayHoldSomethingElse(t *testing.T) {
	ctx := context.Background()
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)
	turn := func(index int) Turn {
		return Turn{Index: index, UserContent: fmt.Sprintf("request %d", index), AssistContent: fmt.Sprintf("answer %d", index), Timestamp: started.Add(time.Duration(index) * time.Minute)}
	}
	snapshot := func(id string, turns int) *Session {
		session := &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: "/repo/a", StartedAt: started, EndedAt: started}
		for i := 0; i < turns; i++ {
			session.Turns = append(session.Turns, turn(i))
		}
		return session
	}
	for _, test := range []struct {
		name   string
		tamper func(t *testing.T, side *sessionIndexing)
		reads  bool // the session is read back
		// heals is set when indexing the session afterwards leaves the
		// store as indexing it into an empty store does.
		heals bool
	}{
		{name: "nothing happened", tamper: func(*testing.T, *sessionIndexing) {}, reads: false, heals: true},
		{name: "this store indexed another session", reads: false, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			indexSession(t, side.indexer, snapshot("else", 2))
		}},
		{name: "another store indexed another session", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			indexSession(t, side.foreign, snapshot("else", 2))
		}},
		{name: "this store stored an embedding of the session", reads: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if err := side.store.StoreTurnEmbedding(ctx, "s:1", make([]float32, defaultDims)); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "this store stored the session as text", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if err := side.store.StoreSession(ctx, snapshot("s", 4)); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "this store stored the session again", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			indexSession(t, side.forced, snapshot("s", 4))
		}},
		{name: "an embedding went and the generation stayed", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if _, err := side.other.db.ExecContext(ctx, `DELETE FROM conv_turn_embeddings WHERE turn_id = 's:1'`); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "a chunk's embedding appeared and the generation stayed", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if _, err := side.other.db.ExecContext(ctx, turnEmbeddingInsertSQL(), "s:1:0", float32ToBlob(make([]float32, defaultDims))); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "a turn went and the generation stayed", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			// Its embedding stays, so the count of embeddings tells nothing.
			if _, err := side.other.db.ExecContext(ctx, `DELETE FROM conv_turns WHERE id = 's:1'`); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "an embedding went, a chunk's appeared, and another store wrote", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			// The session has as many embeddings as turns, and is not as
			// it was: what is read back has to say so.
			if _, err := side.other.db.ExecContext(ctx, `DELETE FROM conv_turn_embeddings WHERE turn_id = 's:1'`); err != nil {
				t.Fatal(err)
			}
			if _, err := side.other.db.ExecContext(ctx, turnEmbeddingInsertSQL(), "s:2:0", float32ToBlob(make([]float32, defaultDims))); err != nil {
				t.Fatal(err)
			}
			indexSession(t, side.foreign, snapshot("else", 2))
		}},
		{name: "the content hash changed and the generation stayed", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if _, err := side.other.db.ExecContext(ctx, `UPDATE conv_sessions SET metadata = '{"content_hash":"another"}' WHERE id = 's'`); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "the project changed and the generation stayed", reads: true, heals: true, tamper: func(t *testing.T, side *sessionIndexing) {
			if _, err := side.other.db.ExecContext(ctx, `UPDATE conv_sessions SET project_path = '/repo/b' WHERE id = 's'`); err != nil {
				t.Fatal(err)
			}
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			embedder := &contentEmbedder{}
			side := newSessionIndexing(t, embedder, 0)
			store := side.store
			// Stored whole, then read back to index its third turn, and from
			// then on remembered.
			indexSession(t, side.indexer, snapshot("s", 2))
			indexSession(t, side.indexer, snapshot("s", 3))
			reads, reuses := store.sessionReads, store.sessionReuses
			indexSession(t, side.indexer, snapshot("s", 4))
			if store.sessionReads != reads || store.sessionReuses != reuses+1 {
				t.Fatalf("a session that was just indexed was read back: %d reads, %d uses of what was remembered", store.sessionReads-reads, store.sessionReuses-reuses)
			}

			test.tamper(t, side)
			reads = store.sessionReads
			embedder.documents = nil
			indexSession(t, side.indexer, snapshot("s", 5))
			if read := store.sessionReads != reads; read != test.reads {
				t.Fatalf("the session was read back: %v, want %v", read, test.reads)
			}
			if !test.heals {
				return
			}
			fresh := newSessionIndexing(t, embedder, 0)
			indexSession(t, fresh.indexer, snapshot("s", 5))
			got, want := readStoredState(t, store, "s"), readStoredState(t, fresh.store, "s")
			if !reflect.DeepEqual(got.Sessions, want.Sessions) || !reflect.DeepEqual(got.Hashes, want.Hashes) {
				t.Fatalf("the store holds\n%+v\nand indexing the session into an empty store gives\n%+v", got, want)
			}
			// The session's embeddings are its turns' own, each of its text.
			embeddings := func(state storedState) map[string][]float32 {
				out := map[string][]float32{}
				for i, id := range state.IDs {
					if strings.HasPrefix(id, "s:") {
						out[id] = state.Embeddings[i]
					}
				}
				return out
			}
			if !reflect.DeepEqual(embeddings(got), embeddings(want)) {
				t.Fatal("the session's embeddings differ from those of indexing it into an empty store")
			}
		})
	}
}

// A store remembers sessions up to a number of turns, and past it forgets
// those it used longest ago.
func TestStoreForgetsTheSessionsItUsedLongestAgo(t *testing.T) {
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)
	snapshot := func(id string, turns int) *Session {
		session := &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: "/repo/a", StartedAt: started, EndedAt: started}
		for i := 0; i < turns; i++ {
			session.Turns = append(session.Turns, Turn{Index: i, UserContent: fmt.Sprintf("%s request %d", id, i), AssistContent: "answer", Timestamp: started})
		}
		return session
	}
	side := newSessionIndexing(t, &contentEmbedder{}, 10)
	store := side.store
	// readBack indexes a snapshot and reports whether the session was read back.
	readBack := func(session *Session) bool {
		t.Helper()
		reads := store.sessionReads
		indexSession(t, side.indexer, session)
		return store.sessionReads != reads
	}
	for _, id := range []string{"a", "b"} {
		indexSession(t, side.indexer, snapshot(id, 2))
		if !readBack(snapshot(id, 3)) {
			t.Fatalf("session %s was indexed without reading it back, before the store read it once", id)
		}
	}
	// Both fit, with three turns each.
	if readBack(snapshot("a", 4)) || readBack(snapshot("b", 4)) {
		t.Fatal("a remembered session was read back")
	}
	// A third session makes twelve turns: the one used longest ago goes.
	indexSession(t, side.indexer, snapshot("c", 3))
	readBack(snapshot("c", 4))
	if store.sessionTurns > 10 {
		t.Fatalf("the store remembers %d turns, past its budget of 10", store.sessionTurns)
	}
	if !readBack(snapshot("a", 5)) {
		t.Fatal("the session used longest ago was still remembered past the budget")
	}
	// A session that is larger than the budget by itself is not remembered.
	indexSession(t, side.indexer, snapshot("large", 11))
	if !readBack(snapshot("large", 12)) || !readBack(snapshot("large", 13)) {
		t.Fatal("a session of more turns than the budget was remembered")
	}
}

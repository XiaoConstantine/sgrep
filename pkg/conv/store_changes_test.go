package conv

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/modelcfg"
	storepkg "github.com/XiaoConstantine/sgrep/pkg/store"
)

// fullSidecar returns the sidecar a rebuild from every stored embedding
// writes, or nil when the store holds no embedding.
func fullSidecar(t *testing.T, store *Store) []byte {
	t.Helper()
	ctx := context.Background()
	ids, embeddings, err := store.ExportTurnEmbeddings(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) == 0 {
		return nil
	}
	path := filepath.Join(t.TempDir(), "full.tqmse")
	if _, err := storepkg.BuildTQVectorStoreAtPath(ctx, path, ids, embeddings, storepkg.TQVectorBuildOptions{Dims: defaultDims, Bits: 4, Seed: 42}); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// The sidecar a store derives from its previous one and its own writes must
// be the file a rebuild from every embedding writes, and must be certified
// for readers, whatever the writes were.
func TestSidecarDerivedFromOwnWritesIsTheFullRebuild(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "conv.db")
	store, err := NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	embedder := &contentEmbedder{}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: embedder})
	forced := NewIndexer(IndexerConfig{Store: store, Embedder: embedder, Force: true})
	rng := rand.New(rand.NewSource(11))
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)

	sessions := map[string]*Session{}
	serial := 0
	newTurn := func(index int) Turn {
		serial++
		return Turn{Index: index, UserContent: fmt.Sprintf("request %d", serial), AssistContent: fmt.Sprintf("answer %d", serial), Timestamp: started}
	}
	pick := func() *Session {
		if len(sessions) == 0 {
			return nil
		}
		ids := make([]string, 0, len(sessions))
		for id := range sessions {
			ids = append(ids, id)
		}
		sort.Strings(ids) // map order is random; the generator chooses
		return sessions[ids[rng.Intn(len(ids))]]
	}
	// missing counts the stored turns that have no embedding.
	missing := func() int {
		t.Helper()
		total := 0
		for id := range sessions {
			count, err := store.MissingEmbeddingsCountForSession(ctx, id)
			if err != nil {
				t.Fatal(err)
			}
			total += count
		}
		return total
	}
	index := func(indexer *Indexer, session *Session) {
		t.Helper()
		result, err := indexer.IndexSessions(ctx, []*Session{session})
		if err != nil || len(result.Errors) != 0 {
			t.Fatalf("index %s: result=%+v err=%v", session.ID, result, err)
		}
	}

	incomplete := 0
	for round := 0; round < 80; round++ {
		for operations := 1 + rng.Intn(3); operations > 0; operations-- {
			session := pick()
			switch op := rng.Intn(10); {
			case session == nil || op == 0:
				id := fmt.Sprintf("s%02d", len(sessions))
				session = &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id, ProjectPath: "/repo", StartedAt: started, EndedAt: started}
				for i := 0; i < 1+rng.Intn(4); i++ {
					session.Turns = append(session.Turns, newTurn(i))
				}
				sessions[id] = session
				index(indexer, session)
			case op <= 3: // the session gains turns
				last := session.Turns[len(session.Turns)-1].Index
				for i := 0; i < 1+rng.Intn(2); i++ {
					last++
					session.Turns = append(session.Turns, newTurn(last))
				}
				index(indexer, session)
			case op == 4: // a turn is rewritten
				session.Turns[rng.Intn(len(session.Turns))].AssistContent += " and more"
				index(indexer, session)
			case op == 5 && len(session.Turns) > 1: // a turn goes
				at := rng.Intn(len(session.Turns))
				session.Turns = append(session.Turns[:at:at], session.Turns[at+1:]...)
				index(indexer, session)
			case op == 6: // every turn is embedded again
				index(forced, session)
			case op == 7: // one embedding is stored by itself
				turn := session.Turns[rng.Intn(len(session.Turns))]
				vectors, err := embedder.EmbedDocuments(ctx, []string{fmt.Sprintf("separate %d", round)})
				if err != nil {
					t.Fatal(err)
				}
				if err := store.StoreTurnEmbedding(ctx, fmt.Sprintf("%s:%d", session.ID, turn.Index), vectors[0]); err != nil {
					t.Fatal(err)
				}
			case op == 8: // the session is stored as text, which drops its embeddings
				if err := store.StoreSession(ctx, session); err != nil {
					t.Fatal(err)
				}
			default: // an embedding of an older layout, under a chunk's ID
				turn := session.Turns[rng.Intn(len(session.Turns))]
				vectors, err := embedder.EmbedDocuments(ctx, []string{fmt.Sprintf("chunk %d", round)})
				if err != nil {
					t.Fatal(err)
				}
				if err := store.StoreTurnEmbedding(ctx, fmt.Sprintf("%s:%d:0", session.ID, turn.Index), vectors[0]); err != nil {
					t.Fatal(err)
				}
			}
		}

		// A session stored as text leaves turns without an embedding until
		// it is indexed again, which the rebuild reports after publishing
		// the sidecar.
		without := missing()
		_, err := store.RebuildTQVectorStore(ctx)
		switch {
		case err == nil && without != 0:
			t.Fatalf("round %d: a rebuild with %d turns that have no embedding reported no error", round, without)
		case err != nil && (without == 0 || !strings.Contains(err.Error(), fmt.Sprintf("%d turns have no embedding", without))):
			t.Fatalf("round %d: %d turns have no embedding, and the rebuild reported: %v", round, without, err)
		case err != nil:
			incomplete++
		}
		want := fullSidecar(t, store)
		got, err := os.ReadFile(store.TQVectorPath())
		if want == nil {
			if !os.IsNotExist(err) {
				t.Fatalf("round %d: a sidecar exists without embeddings: %v", round, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("round %d: the sidecar differs from a rebuild from every embedding (%d and %d bytes)", round, len(got), len(want))
		}
		// A reader that accepts only a certified, current sidecar opens it.
		t.Setenv("SGREP_CONV_VECTOR_BACKEND", "tqmse")
		reader, err := OpenStoreReadOnly(dbPath)
		t.Setenv("SGREP_CONV_VECTOR_BACKEND", "")
		if err != nil {
			t.Fatalf("round %d: a strict reader rejected the sidecar: %v", round, err)
		}
		if err := reader.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if store.tqDerived < 40 {
		t.Fatalf("only %d of 80 sidecars were derived from the previous one", store.tqDerived)
	}
	if incomplete == 0 {
		t.Fatal("no round left a turn without an embedding; the test does not cover that")
	}
}

// A write by another store breaks the record of this store's writes, and the
// sidecar is then rebuilt from every embedding.
func TestSidecarIsRebuiltInFullAfterAnotherStoreWrote(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "conv.db")
	store, err := NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	embedder := &contentEmbedder{}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: embedder})
	session := func(id string, turns int) *Session {
		s := &Session{ID: id, Agent: AgentClaudeCode, StartedAt: time.Now().UTC()}
		for i := 0; i < turns; i++ {
			s.Turns = append(s.Turns, Turn{Index: i, UserContent: fmt.Sprintf("%s request %d", id, i), AssistContent: "answer"})
		}
		return s
	}
	index := func(indexer *Indexer, session *Session) {
		t.Helper()
		if result, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil || len(result.Errors) != 0 {
			t.Fatalf("index %s: result=%+v err=%v", session.ID, result, err)
		}
	}
	rebuild := func() {
		t.Helper()
		if _, err := store.RebuildTQVectorStore(ctx); err != nil {
			t.Fatal(err)
		}
		got, err := os.ReadFile(store.TQVectorPath())
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, fullSidecar(t, store)) {
			t.Fatal("the sidecar differs from a rebuild from every embedding")
		}
	}
	index(indexer, session("mine", 2))
	rebuild()
	index(indexer, session("mine", 3))
	rebuild()
	if store.tqDerived != 1 {
		t.Fatalf("derived %d sidecars from this store's own write, want 1", store.tqDerived)
	}

	other, err := OpenStore(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	index(NewIndexer(IndexerConfig{Store: other, Embedder: embedder}), session("theirs", 2))
	if err := other.Close(); err != nil {
		t.Fatal(err)
	}
	index(indexer, session("mine", 4))
	rebuild()
	if store.tqDerived != 1 {
		t.Fatalf("a sidecar was derived across another store's write (%d derived)", store.tqDerived)
	}
	// From the full rebuild on, this store's writes are all there is again.
	index(indexer, session("mine", 5))
	rebuild()
	if store.tqDerived != 2 {
		t.Fatalf("derived %d sidecars, want 2", store.tqDerived)
	}
}

// A writer that removes embeddings without advancing the generation, as
// versions before this one did when they found another embedding format,
// leaves this store's record of its own writes incomplete. The count of
// stored embeddings tells, and the sidecar is then made from every embedding.
func TestSidecarIsRebuiltInFullWhenEmbeddingsWentUnrecorded(t *testing.T) {
	ctx := context.Background()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: &contentEmbedder{}})
	session := func(turns int) *Session {
		s := &Session{ID: "mine", Agent: AgentClaudeCode, StartedAt: time.Now().UTC()}
		for i := 0; i < turns; i++ {
			s.Turns = append(s.Turns, Turn{Index: i, UserContent: fmt.Sprintf("request %d", i), AssistContent: "answer"})
		}
		return s
	}
	index := func(session *Session) {
		t.Helper()
		if result, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil || len(result.Errors) != 0 {
			t.Fatalf("index: result=%+v err=%v", result, err)
		}
	}
	index(session(3))
	if _, err := store.RebuildTQVectorStore(ctx); err != nil {
		t.Fatal(err)
	}
	index(session(4))
	if _, err := store.RebuildTQVectorStore(ctx); err != nil {
		t.Fatal(err)
	}
	if store.tqDerived != 1 {
		t.Fatalf("derived %d sidecars from this store's own write, want 1", store.tqDerived)
	}

	turns := 4
	for _, test := range []struct {
		name  string
		write bool // this store writes as well before it rebuilds
	}{
		{"with a write of this store since", true},
		{"with no write of this store since", false},
	} {
		if _, err := store.db.ExecContext(ctx, `DELETE FROM conv_turn_embeddings WHERE turn_id = 'mine:1'`); err != nil {
			t.Fatal(err)
		}
		if test.write {
			// A session update from a stale read of the stored turns would
			// restore the vector; a single embedding leaves the gap.
			if err := store.StoreTurnEmbedding(ctx, "mine:0", make([]float32, defaultDims)); err != nil {
				t.Fatal(err)
			}
		}
		_, err := store.RebuildTQVectorStore(ctx)
		if err == nil || !strings.Contains(err.Error(), "1 turns have no embedding") {
			t.Fatalf("%s: the rebuild reported %v, want the turn without an embedding", test.name, err)
		}
		got, err := os.ReadFile(store.TQVectorPath())
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, fullSidecar(t, store)) {
			t.Fatalf("%s: the sidecar holds a vector that is not stored", test.name)
		}
		if store.tqDerived != 1 {
			t.Fatalf("%s: a sidecar was derived from one that no longer matched the stored embeddings", test.name)
		}
		// The indexer gives the turn its vector back, and the sidecar
		// follows from this store's writes again.
		turns++
		index(session(turns))
		if _, err := store.RebuildTQVectorStore(ctx); err != nil {
			t.Fatalf("%s: %v", test.name, err)
		}
		store.tqDerived = 1
	}
}

// Opening a store whose embeddings were made in another format removes them.
// That is a write, which stores that are open learn of by the generation.
func TestClearingEmbeddingsOfAnotherFormatAdvancesTheGeneration(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "conv.db")
	store, err := NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := store.ConversationGeneration(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if fresh != 0 {
		t.Fatalf("a new store is at generation %d", fresh)
	}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: &contentEmbedder{}})
	session := &Session{ID: "mine", Agent: AgentClaudeCode, StartedAt: time.Now().UTC(), Turns: []Turn{{Index: 0, UserContent: "request", AssistContent: "answer"}}}
	if result, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil || len(result.Errors) != 0 {
		t.Fatalf("index: result=%+v err=%v", result, err)
	}
	if _, err := store.RebuildTQVectorStore(ctx); err != nil {
		t.Fatal(err)
	}
	before, err := store.ConversationGeneration(ctx)
	if err != nil {
		t.Fatal(err)
	}
	// Reopening in the same format changes nothing.
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	if store, err = NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims}); err != nil {
		t.Fatal(err)
	}
	if same, err := store.ConversationGeneration(ctx); err != nil || same != before {
		t.Fatalf("reopening moved the generation from %d to %d (err %v)", before, same, err)
	}
	if _, err := store.db.ExecContext(ctx, `UPDATE conv_metadata SET value = '-1' WHERE key = ?`, convEmbeddingFormatVersionKey); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	if store, err = NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	var embeddings int
	if err := store.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM conv_turn_embeddings`).Scan(&embeddings); err != nil {
		t.Fatal(err)
	}
	if embeddings != 0 {
		t.Fatalf("%d embeddings of the other format are left", embeddings)
	}
	after, err := store.ConversationGeneration(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if after != before+1 {
		t.Fatalf("clearing the embeddings moved the generation from %d to %d, want one step", before, after)
	}

	// Until every turn has an embedding of this format again, the store
	// says that its format is not this one, and searches refuse it.
	format := func() int {
		t.Helper()
		var version int
		if err := store.db.QueryRowContext(ctx, `SELECT CAST(value AS INTEGER) FROM conv_metadata WHERE key = ?`, convEmbeddingFormatVersionKey).Scan(&version); err != nil {
			t.Fatal(err)
		}
		return version
	}
	if _, err := store.RebuildTQVectorStore(ctx); err == nil || format() != 0 {
		t.Fatalf("a rebuild without the embeddings gave %v and left format %d", err, format())
	}
	if reader, err := OpenStoreReadOnly(dbPath); err == nil {
		_ = reader.Close()
		t.Fatal("a store without its embeddings opened for search")
	}
	indexer = NewIndexer(IndexerConfig{Store: store, Embedder: &contentEmbedder{}})
	if result, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil || len(result.Errors) != 0 || result.SessionsIndexed != 1 {
		t.Fatalf("index again: result=%+v err=%v", result, err)
	}
	if _, err := store.RebuildTQVectorStore(ctx); err != nil || format() != modelcfg.EmbeddingFormatVersion {
		t.Fatalf("a rebuild with every embedding gave %v and left format %d, want %d", err, format(), modelcfg.EmbeddingFormatVersion)
	}
	reader, err := OpenStoreReadOnly(dbPath)
	if err != nil {
		t.Fatalf("the store does not open for search: %v", err)
	}
	_ = reader.Close()
}

// The store counts its embeddings and its turns without one through indexes.
// The counts must be those of the statements that read every vector, whatever
// the store holds: embeddings without a vector, embeddings of no turn, turns
// without an embedding.
func TestEmbeddingCountsReadFromIndexesAreThoseOfReadingEveryVector(t *testing.T) {
	ctx := context.Background()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: &contentEmbedder{}})
	started := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)
	for s := 0; s < 4; s++ {
		session := &Session{ID: fmt.Sprintf("s%d", s), Agent: AgentClaudeCode, ProjectPath: "/repo", StartedAt: started}
		for i := 0; i < 5; i++ {
			session.Turns = append(session.Turns, Turn{Index: i, UserContent: fmt.Sprintf("question %d of %d", i, s), AssistContent: "an answer", Timestamp: started})
		}
		indexSession(t, indexer, session)
	}
	exec := func(statement string, args ...any) {
		t.Helper()
		if _, err := store.db.ExecContext(ctx, statement, args...); err != nil {
			t.Fatal(err)
		}
	}
	count := func(statement string) int {
		t.Helper()
		var n int
		if err := store.db.QueryRowContext(ctx, statement).Scan(&n); err != nil {
			t.Fatal(err)
		}
		return n
	}
	compare := func(name string, wantEmbeddings, wantUncovered int) {
		t.Helper()
		embeddings := count(`SELECT COUNT(*) FROM conv_turn_embeddings WHERE embedding IS NOT NULL`)
		uncovered := count(`
			SELECT COUNT(*) FROM conv_turns t LEFT JOIN conv_turn_embeddings e ON e.turn_id = t.id
			WHERE e.turn_id IS NULL OR e.embedding IS NULL`)
		if embeddings != wantEmbeddings || uncovered != wantUncovered {
			t.Fatalf("%s: reading every vector counts %d embeddings and %d turns without one, the test expects %d and %d", name, embeddings, uncovered, wantEmbeddings, wantUncovered)
		}
		if got := count(embeddingCountQuery); got != embeddings {
			t.Errorf("%s: counted %d embeddings with a vector, reading every vector counts %d", name, got, embeddings)
		}
		if got := count(uncoveredTurnsQuery); got != uncovered {
			t.Errorf("%s: counted %d turns without an embedding, reading every vector counts %d", name, got, uncovered)
		}
		if got, err := store.turnEmbeddingCount(ctx); err != nil || got != embeddings {
			t.Errorf("%s: the store counts %d embeddings, %v", name, got, err)
		}
	}
	compare("as indexed", 20, 0)
	exec(`DELETE FROM conv_turn_embeddings WHERE turn_id = 's0:1'`)
	compare("an embedding removed", 19, 1)
	exec(`UPDATE conv_turn_embeddings SET embedding = NULL WHERE turn_id = 's1:2'`)
	compare("an embedding without a vector", 18, 2)
	exec(`INSERT INTO conv_turn_embeddings (turn_id, embedding) VALUES ('of-no-turn', NULL)`)
	compare("an embedding of no turn, without a vector", 18, 2)
	exec(`INSERT INTO conv_turn_embeddings (turn_id, embedding) SELECT 'stray', embedding FROM conv_turn_embeddings WHERE turn_id = 's2:0'`)
	compare("an embedding of no turn", 19, 2)
	exec(`DELETE FROM conv_turns WHERE id = 's1:2'`)
	compare("the turn of the embedding without a vector removed", 19, 1)
	exec(`DELETE FROM conv_turns WHERE id = 's3:4'`)
	compare("a turn removed", 19, 1)
	exec(`UPDATE conv_turn_embeddings SET embedding = NULL WHERE turn_id IN ('s2:1', 's2:3')`)
	compare("two more embeddings without a vector", 17, 3)
	exec(`DELETE FROM conv_turn_embeddings`)
	compare("no embedding", 0, 18)

	// Counting must not read the vectors: it is asked before every search
	// that uses them.
	for _, statement := range []string{embeddingCountQuery, uncoveredTurnsQuery} {
		rows, err := store.db.QueryContext(ctx, "EXPLAIN QUERY PLAN "+statement)
		if err != nil {
			t.Fatal(err)
		}
		var plan []string
		for rows.Next() {
			var id, parent, unused int
			var detail string
			if err := rows.Scan(&id, &parent, &unused, &detail); err != nil {
				t.Fatal(err)
			}
			plan = append(plan, detail)
		}
		_ = rows.Close()
		for _, step := range plan {
			if strings.Contains(step, "conv_turn_embeddings") && !strings.Contains(step, "INDEX") {
				t.Errorf("a count reads the embeddings themselves: %q in the plan %q", step, plan)
			}
		}
		if !strings.Contains(strings.Join(plan, "\n"), "idx_turn_embeddings_unset") {
			t.Errorf("the embeddings without a vector are not found by their index: plan %q", plan)
		}
	}
}

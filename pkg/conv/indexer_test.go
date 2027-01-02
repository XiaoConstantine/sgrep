package conv

import (
	"context"
	"crypto/sha256"
	"errors"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

type stubDocumentEmbedder struct {
	fail  bool
	calls int
}

func (s *stubDocumentEmbedder) EmbedDocuments(_ context.Context, documents []string) ([][]float32, error) {
	s.calls++
	if s.fail {
		return nil, errors.New("embedding failed")
	}
	embeddings := make([][]float32, len(documents))
	for i := range embeddings {
		embeddings[i] = make([]float32, defaultDims)
		embeddings[i][i%defaultDims] = 1
	}
	return embeddings, nil
}

func TestIndexerPublishesContentAddressedSessionSnapshotsAtomically(t *testing.T) {
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	ctx := context.Background()
	now := time.Now().UTC()
	original := &Session{
		ID: "snapshot", Agent: AgentCodexCLI, SourcePath: "/tmp/session.jsonl", StartedAt: now, EndedAt: now,
		Turns: []Turn{
			{Index: 0, UserContent: "old request", AssistContent: "old answer"},
			{Index: 1, UserContent: "removed request", AssistContent: "removed answer"},
		},
	}
	embedder := &stubDocumentEmbedder{}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: embedder})
	result, err := indexer.IndexSessions(ctx, []*Session{original})
	if err != nil || len(result.Errors) != 0 || result.SessionsIndexed != 1 {
		t.Fatalf("initial index failed: result=%+v err=%v", result, err)
	}

	updated := &Session{
		ID: "snapshot", Agent: AgentCodexCLI, SourcePath: "/tmp/session.jsonl", StartedAt: now, EndedAt: now,
		Turns: []Turn{{Index: 0, UserContent: "new request", AssistContent: "new answer"}},
	}
	failing := NewIndexer(IndexerConfig{Store: store, Embedder: &stubDocumentEmbedder{fail: true}})
	failedResult, err := failing.IndexSessions(ctx, []*Session{updated})
	if err != nil {
		t.Fatal(err)
	}
	if len(failedResult.Errors) != 1 {
		t.Fatalf("embedding failure was not reported: %+v", failedResult)
	}
	stored, err := store.GetSession(ctx, "snapshot")
	if err != nil {
		t.Fatal(err)
	}
	if len(stored.Turns) != 2 || stored.Turns[0].UserContent != "old request" {
		t.Fatalf("failed refresh changed published snapshot: %+v", stored.Turns)
	}

	result, err = indexer.IndexSessions(ctx, []*Session{updated})
	if err != nil || len(result.Errors) != 0 || result.SessionsIndexed != 1 {
		t.Fatalf("updated index failed: result=%+v err=%v", result, err)
	}
	stored, err = store.GetSession(ctx, "snapshot")
	if err != nil {
		t.Fatal(err)
	}
	if len(stored.Turns) != 1 || stored.Turns[0].UserContent != "new request" {
		t.Fatalf("snapshot was not replaced: %+v", stored.Turns)
	}
	ids, _, err := store.ExportTurnEmbeddings(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 1 || ids[0] != "snapshot:0" {
		t.Fatalf("stale embeddings survived replacement: %v", ids)
	}
	meta, ok, err := store.GetSessionMeta(ctx, "snapshot")
	if err != nil || !ok || meta.ContentHash == "" {
		t.Fatalf("content hash was not persisted: meta=%+v ok=%v err=%v", meta, ok, err)
	}

	calls := embedder.calls
	result, err = indexer.IndexSessions(ctx, []*Session{updated})
	if err != nil || len(result.Errors) != 0 || result.SessionsIndexed != 0 {
		t.Fatalf("unchanged snapshot was not skipped: result=%+v err=%v", result, err)
	}
	if embedder.calls != calls {
		t.Fatalf("unchanged snapshot was embedded again: calls %d -> %d", calls, embedder.calls)
	}
}

func TestIndexerRejectsPublicationWithoutEmbedder(t *testing.T) {
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	session := &Session{ID: "no-embedder", Agent: AgentClaudeCode, StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "request", AssistContent: "answer"}}}
	indexer := NewIndexer(IndexerConfig{Store: store})
	result, err := indexer.IndexSessions(context.Background(), []*Session{session})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Errors) != 1 {
		t.Fatalf("nil embedder publication errors = %v, want one", result.Errors)
	}
	exists, err := store.SessionExists(context.Background(), session.ID)
	if err != nil {
		t.Fatal(err)
	}
	if exists {
		t.Fatal("nil embedder published a text-only conversation snapshot")
	}
}

func TestMissingEmbeddingsRequiresCanonicalTurnID(t *testing.T) {
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	ctx := context.Background()
	session := &Session{ID: "legacy", Agent: AgentClaudeCode, StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "request", AssistContent: "answer"}}}
	if err := store.StoreSession(ctx, session); err != nil {
		t.Fatal(err)
	}
	if err := store.StoreTurnEmbedding(ctx, "legacy:0:0", make([]float32, defaultDims)); err != nil {
		t.Fatal(err)
	}
	missing, err := store.MissingEmbeddingsCountForSession(ctx, "legacy")
	if err != nil {
		t.Fatal(err)
	}
	if missing != 1 {
		t.Fatalf("legacy suffixed embedding satisfied canonical coverage: missing=%d", missing)
	}
}

// contentEmbedder gives each document a vector made from its text alone and
// records the documents it was given.
type contentEmbedder struct {
	documents []string
}

func (e *contentEmbedder) EmbedDocuments(_ context.Context, documents []string) ([][]float32, error) {
	embeddings := make([][]float32, len(documents))
	for i, document := range documents {
		e.documents = append(e.documents, document)
		sum := sha256.Sum256([]byte(document))
		embeddings[i] = make([]float32, defaultDims)
		for dim := range embeddings[i] {
			embeddings[i][dim] = float32(sum[dim%len(sum)]) + float32(dim)
		}
	}
	return embeddings, nil
}

// storedState is everything the store holds for its sessions that indexing writes.
type storedState struct {
	Sessions   []*Session
	Hashes     []string
	IDs        []string
	Embeddings [][]float32
}

func readStoredState(t *testing.T, store *Store, ids ...string) storedState {
	t.Helper()
	ctx := context.Background()
	var state storedState
	for _, id := range ids {
		session, err := store.GetSession(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		state.Sessions = append(state.Sessions, session)
		meta, _, err := store.GetSessionMeta(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		state.Hashes = append(state.Hashes, meta.ContentHash)
	}
	var err error
	if state.IDs, state.Embeddings, err = store.ExportTurnEmbeddings(ctx); err != nil {
		t.Fatal(err)
	}
	return state
}

func TestIndexerEmbedsAndWritesOnlyTheTurnsThatChanged(t *testing.T) {
	ctx := context.Background()
	newStore := func() *Store {
		store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = store.Close() })
		return store
	}
	store := newStore()
	embedder := &contentEmbedder{}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: embedder})
	started := time.Date(2026, 5, 1, 10, 0, 0, 0, time.UTC)
	turn := func(index int, user, assistant string) Turn {
		return Turn{Index: index, UserContent: user, AssistContent: assistant, Timestamp: started.Add(time.Duration(index) * time.Minute)}
	}
	session := func(id string, turns ...Turn) *Session {
		return &Session{ID: id, Agent: AgentClaudeCode, SourcePath: "/tmp/" + id + ".jsonl", ProjectPath: "/repo", StartedAt: started, EndedAt: started, Turns: turns}
	}
	// index indexes a session and returns the documents that were embedded for it.
	index := func(indexer *Indexer, session *Session) []string {
		t.Helper()
		embedder.documents = nil
		result, err := indexer.IndexSessions(ctx, []*Session{session})
		if err != nil || len(result.Errors) != 0 {
			t.Fatalf("index %s: result=%+v err=%v", session.ID, result, err)
		}
		return embedder.documents
	}
	rowID := func(turnID string) int64 {
		t.Helper()
		var id int64
		if err := store.db.QueryRowContext(ctx, `SELECT rowid FROM conv_turns WHERE id = ?`, turnID).Scan(&id); err != nil {
			t.Fatal(err)
		}
		return id
	}
	keyword := func(term string) int {
		t.Helper()
		opts := DefaultSearchOptions()
		opts.Limit = 10
		hits, err := store.KeywordSearch(ctx, term, opts)
		if err != nil {
			t.Fatal(err)
		}
		return len(hits)
	}

	deploy := turn(0, "how do we deploy", "with the release script")
	tagging := turn(1, "", "the script stamps the commit")
	rollback := turn(2, "and rollback?", "revert the tag")
	if documents := index(indexer, session("grow", deploy, tagging, rollback)); len(documents) != 3 {
		t.Fatalf("a new session embedded %d documents, want its 3 turns", len(documents))
	}
	// A later session, so that a turn stored again would get a new row.
	index(indexer, session("other", turn(0, "unrelated", "text")))
	firstRow := rowID("grow:0")

	// The session gains a turn: that turn is embedded and the others are kept.
	approval := turn(3, "who approves", "the on-call engineer")
	documents := index(indexer, session("grow", deploy, tagging, rollback, approval))
	if len(documents) != 1 || !strings.Contains(documents[0], "who approves") {
		t.Fatalf("a session that gained a turn embedded %q, want only the new turn", documents)
	}
	if rowID("grow:0") != firstRow {
		t.Fatal("an unchanged turn was stored again")
	}
	if keyword("stamps") != 1 {
		t.Fatal("a kept turn is missing from the full-text index")
	}

	// The last turn's assistant message grows, as it does while an agent works.
	approval.AssistContent += ", after the checks pass"
	documents = index(indexer, session("grow", deploy, tagging, rollback, approval))
	if len(documents) != 1 || !strings.Contains(documents[0], "after the checks pass") {
		t.Fatalf("a rewritten turn embedded %q, want only that turn", documents)
	}
	if keyword("checks") != 1 {
		t.Fatal("the rewritten turn is not in the full-text index")
	}

	// A turn goes, and another changes only in a column that is not embedded.
	rollback.Timestamp = rollback.Timestamp.Add(time.Hour)
	final := session("grow", deploy, rollback, approval)
	if documents = index(indexer, final); len(documents) != 0 {
		t.Fatalf("removing a turn and changing a timestamp embedded %q, want nothing", documents)
	}
	if keyword("stamps") != 0 {
		t.Fatal("the removed turn is still in the full-text index")
	}
	if rowID("grow:0") != firstRow {
		t.Fatal("an unchanged turn was stored again")
	}

	// The store now holds what indexing the final session into an empty store gives.
	fresh := newStore()
	freshIndexer := NewIndexer(IndexerConfig{Store: fresh, Embedder: embedder})
	index(freshIndexer, final)
	index(freshIndexer, session("other", turn(0, "unrelated", "text")))
	got, want := readStoredState(t, store, "grow", "other"), readStoredState(t, fresh, "grow", "other")
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("stored state after updates differs from a fresh index:\n got %+v\nwant %+v", got, want)
	}

	// An unchanged session is skipped, and force embeds all of it again.
	if documents = index(indexer, final); len(documents) != 0 {
		t.Fatalf("an unchanged session embedded %q", documents)
	}
	forced := NewIndexer(IndexerConfig{Store: store, Embedder: embedder, Force: true})
	if documents = index(forced, final); len(documents) != 3 {
		t.Fatalf("force embedded %d documents, want all 3 turns", len(documents))
	}
	if got = readStoredState(t, store, "grow", "other"); !reflect.DeepEqual(got, want) {
		t.Fatalf("stored state after force differs from a fresh index:\n got %+v\nwant %+v", got, want)
	}
}

func TestIndexerEmbedsStoredTurnsThatHaveNoVector(t *testing.T) {
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	ctx := context.Background()
	session := &Session{ID: "text-only", Agent: AgentClaudeCode, StartedAt: time.Now().UTC(), Turns: []Turn{
		{Index: 0, UserContent: "first request", AssistContent: "first answer"},
		{Index: 1, UserContent: "second request", AssistContent: "second answer"},
	}}
	if err := store.StoreSession(ctx, session); err != nil {
		t.Fatal(err)
	}
	// One turn has a vector already, under its own ID.
	if err := store.StoreTurnEmbedding(ctx, "text-only:0", make([]float32, defaultDims)); err != nil {
		t.Fatal(err)
	}
	embedder := &contentEmbedder{}
	result, err := NewIndexer(IndexerConfig{Store: store, Embedder: embedder}).IndexSessions(ctx, []*Session{session})
	if err != nil || len(result.Errors) != 0 {
		t.Fatalf("index: result=%+v err=%v", result, err)
	}
	if len(embedder.documents) != 1 || !strings.Contains(embedder.documents[0], "second request") {
		t.Fatalf("embedded %q, want only the turn without a vector", embedder.documents)
	}
	missing, err := store.MissingEmbeddingsCountForSession(ctx, "text-only")
	if err != nil || missing != 0 {
		t.Fatalf("turns without a vector after indexing: %d, err=%v", missing, err)
	}
	if meta, ok, err := store.GetSessionMeta(ctx, "text-only"); err != nil || !ok || meta.ContentHash == "" {
		t.Fatalf("content hash was not stored: meta=%+v ok=%v err=%v", meta, ok, err)
	}
}

func TestSessionUpdateFromAStaleReadWritesNothing(t *testing.T) {
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()
	ctx := context.Background()
	embedder := &contentEmbedder{}
	indexer := NewIndexer(IndexerConfig{Store: store, Embedder: embedder})
	session := &Session{ID: "raced", Agent: AgentClaudeCode, StartedAt: time.Now().UTC(), Turns: []Turn{{Index: 0, UserContent: "request", AssistContent: "answer"}}}
	if _, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil {
		t.Fatal(err)
	}
	read, err := store.storedSession(ctx, "raced")
	if err != nil {
		t.Fatal(err)
	}
	generation := read.generation
	// Another writer stores a session after the stored turns were read.
	other := &Session{ID: "other", Agent: AgentClaudeCode, StartedAt: time.Now().UTC(), Turns: []Turn{{Index: 0, UserContent: "else", AssistContent: "where"}}}
	if _, err := indexer.IndexSessions(ctx, []*Session{other}); err != nil {
		t.Fatal(err)
	}
	before := readStoredState(t, store, "raced", "other")

	session.Turns = append(session.Turns, Turn{Index: 1, UserContent: "late", AssistContent: "turn"})
	vectors, err := embedder.EmbedDocuments(ctx, []string{"late turn"})
	if err != nil {
		t.Fatal(err)
	}
	err = store.UpdateSessionWithEmbeddings(ctx, session, sessionChange{generation: generation, added: []int{1}}, []string{"raced:1"}, vectors, "hash")
	if !errors.Is(err, errSessionChangedWhileIndexing) {
		t.Fatalf("update from a stale read returned %v, want errSessionChangedWhileIndexing", err)
	}
	if after := readStoredState(t, store, "raced", "other"); !reflect.DeepEqual(before, after) {
		t.Fatalf("a refused update changed the store:\nbefore %+v\n after %+v", before, after)
	}
	// Indexing takes the difference again and publishes the session.
	if result, err := indexer.IndexSessions(ctx, []*Session{session}); err != nil || len(result.Errors) != 0 {
		t.Fatalf("index after the race: result=%+v err=%v", result, err)
	}
	stored, err := store.GetSession(ctx, "raced")
	if err != nil || len(stored.Turns) != 2 {
		t.Fatalf("session after the race: %+v, err=%v", stored, err)
	}
}

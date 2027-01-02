package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
	"github.com/XiaoConstantine/sgrep/pkg/conv/parser"
)

// sameVectorEmbedder gives every document the same vector.
type sameVectorEmbedder struct{ dims int }

func (e sameVectorEmbedder) EmbedDocuments(_ context.Context, documents []string) ([][]float32, error) {
	vectors := make([][]float32, len(documents))
	for i := range vectors {
		vectors[i] = make([]float32, e.dims)
		vectors[i][0] = 1
	}
	return vectors, nil
}

// watchedSession is a Claude Code session file in a watcher's reach, with
// the store its changes are indexed into.
type watchedSession struct {
	t        *testing.T
	store    *conv.Store
	indexer  *conv.Indexer
	parser   parser.Parser
	follower *parser.Follower
	path     string
	messages int
}

func newWatchedSession(t *testing.T) *watchedSession {
	t.Helper()
	dir := t.TempDir()
	const dims = 768
	store, err := conv.NewStore(conv.StoreConfig{DBPath: filepath.Join(dir, "store", "conv.db"), Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	path := filepath.Join(dir, "claude", "projects", "repo", "session.jsonl")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	return &watchedSession{
		t:        t,
		store:    store,
		indexer:  conv.NewIndexer(conv.IndexerConfig{Store: store, Embedder: sameVectorEmbedder{dims: dims}}),
		parser:   parser.NewClaudeParserWithPath(filepath.Join(dir, "claude")),
		follower: parser.NewFollower(),
		path:     path,
	}
}

// say appends a message to the session file.
func (w *watchedSession) say(role, text string) {
	w.t.Helper()
	line, err := json.Marshal(map[string]any{
		"sessionId": "watched",
		"type":      role,
		"uuid":      fmt.Sprintf("message-%d", w.messages),
		"timestamp": time.Date(2026, 4, 1, 9, 0, w.messages, 0, time.UTC).Format(time.RFC3339),
		"cwd":       "/repo",
		"message":   map[string]any{"role": role, "content": text},
	})
	if err != nil {
		w.t.Fatal(err)
	}
	w.messages++
	file, err := os.OpenFile(w.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		w.t.Fatal(err)
	}
	if _, err := file.Write(append(line, '\n')); err != nil {
		w.t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		w.t.Fatal(err)
	}
}

// changed does what the watcher does once the file has changed.
func (w *watchedSession) changed() {
	var mu sync.Mutex
	pending := map[string]watchJob{"watched": {parser: w.parser, path: w.path}}
	processConvJobs(context.Background(), w.indexer, w.follower, pending, &mu, false)
	if len(pending) != 0 {
		w.t.Fatalf("%d jobs are left", len(pending))
	}
}

// recalled returns the turns of the watched session that recall finds for
// query.
func (w *watchedSession) recalled(query string) []int {
	w.t.Helper()
	results, err := w.store.RecallSearch(context.Background(), query, nil, nil, 5)
	if err != nil {
		w.t.Fatalf("recall %q: %v", query, err)
	}
	var turns []int
	for _, result := range results {
		if result.SessionID == "watched" {
			turns = append(turns, result.TurnIndex)
		}
	}
	return turns
}

func TestWatcherIndexesASessionFileAsItGrows(t *testing.T) {
	w := newWatchedSession(t)
	w.say("user", "how do we rotate the signing key")
	w.say("assistant", "run the rotation script from the release checklist")
	w.changed()
	if turns := w.recalled("rotate signing key"); len(turns) != 1 || turns[0] != 0 {
		t.Fatalf("recall found turns %v of the first exchange, want turn 0", turns)
	}
	if turns := w.recalled("certbot"); len(turns) != 0 {
		t.Fatalf("recall found turns %v for what was not said yet", turns)
	}

	w.say("user", "and the staging certificate")
	w.say("assistant", "renew it with certbot before the freeze")
	w.changed()
	if turns := w.recalled("certbot"); len(turns) != 1 || turns[0] != 1 {
		t.Fatalf("recall found turns %v of the second exchange, want turn 1", turns)
	}
	if turns := w.recalled("rotate signing key"); len(turns) != 1 || turns[0] != 0 {
		t.Fatalf("recall found turns %v of the first exchange after the file grew, want turn 0", turns)
	}
	// The vectors followed as well: every turn is in the sidecar.
	results, err := w.store.VectorSearch(context.Background(), append([]float32{1}, make([]float32, 767)...), 5, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 2 {
		t.Fatalf("vector search found %d turns, want 2", len(results))
	}
	if _, err := os.Stat(w.store.TQVectorPath()); err != nil {
		t.Fatalf("the compact vectors were not written: %v", err)
	}

	// A file that did not change leaves the store as it is.
	before, err := w.store.ConversationGeneration(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	w.changed()
	if after, err := w.store.ConversationGeneration(context.Background()); err != nil || after != before {
		t.Fatalf("an unchanged file moved the store from generation %d to %d (err %v)", before, after, err)
	}
	// The watcher read each line once: what it had read of the file it did
	// not read again when the file grew, nor when it had not changed.
	if decoded := w.follower.Decoded(); decoded != w.messages {
		t.Fatalf("the watcher decoded %d lines of a file of %d", decoded, w.messages)
	}
}

// Recall reads the stored text alone. It must follow a session that grew
// even while some stored turn has no vector, which makes the refresh of the
// compact vectors report an error.
func TestWatcherRefreshesRecallWhileVectorsAreIncomplete(t *testing.T) {
	w := newWatchedSession(t)
	ctx := context.Background()
	unembedded := &conv.Session{
		ID: "text-only", Agent: conv.AgentClaudeCode, SourcePath: "/tmp/text-only.jsonl", StartedAt: time.Date(2026, 4, 1, 8, 0, 0, 0, time.UTC),
		Turns: []conv.Turn{{Index: 0, UserContent: "an older question", AssistContent: "an older answer"}},
	}
	if err := w.store.StoreSession(ctx, unembedded); err != nil {
		t.Fatal(err)
	}
	if _, err := w.indexer.RebuildTQVectorStore(ctx); err == nil {
		t.Fatal("the vector refresh reported no error for a turn without a vector")
	}

	w.say("user", "how do we rotate the signing key")
	w.say("assistant", "run the rotation script from the release checklist")
	w.changed()
	if _, err := w.store.RecallSearch(ctx, "rotate signing key", nil, nil, 5); errors.Is(err, conv.ErrRecallIndexUnavailable) {
		t.Fatal("the recall index was not refreshed")
	}
	if turns := w.recalled("rotate signing key"); len(turns) != 1 || turns[0] != 0 {
		t.Fatalf("recall found turns %v, want turn 0", turns)
	}
}

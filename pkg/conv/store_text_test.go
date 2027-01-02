package conv

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"
	"time"
)

// A message can be nothing but a date. The database driver reads a text
// value that looks like a time as a time, which then prints in another
// layout, so every query that returns a message must read it as bytes.
func TestMessagesThatReadAsTimesAreReturnedAsWritten(t *testing.T) {
	ctx := context.Background()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()

	const prompt, answer = "2023-03-14T17:10:00", "2023-03-14 17:10:00"
	session := &Session{
		ID: "dated", Agent: AgentClaudeCode, SourcePath: "/tmp/dated.jsonl", ProjectPath: "/repo", StartedAt: time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		Turns: []Turn{
			{Index: 0, UserContent: prompt, AssistContent: "the meeting moved to the afternoon"},
			{Index: 1, UserContent: "when is the meeting", AssistContent: answer},
		},
	}
	if err := store.StoreSession(ctx, session); err != nil {
		t.Fatal(err)
	}
	embedding := make([]float32, defaultDims)
	embedding[0] = 1
	if err := store.StoreTurnEmbeddingBatch(ctx, []string{"dated:0", "dated:1"}, [][]float32{embedding, embedding}); err != nil {
		t.Fatal(err)
	}

	want := map[string][2]string{
		"dated:0": {prompt, "the meeting moved to the afternoon"},
		"dated:1": {"when is the meeting", answer},
	}
	check := func(reader string, results []SearchResult, err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", reader, err)
		}
		if len(results) != len(want) {
			t.Fatalf("%s returned %d turns, want %d", reader, len(results), len(want))
		}
		for _, result := range results {
			if got := [2]string{result.UserContent, result.AssistContent}; got != want[result.TurnID] {
				t.Errorf("%s returned turn %s as %q, stored %q", reader, result.TurnID, got, want[result.TurnID])
			}
		}
	}

	stored, err := store.GetSession(ctx, "dated")
	if err != nil {
		t.Fatal(err)
	}
	for _, turn := range stored.Turns {
		id := fmt.Sprintf("dated:%d", turn.Index)
		if got := [2]string{turn.UserContent, turn.AssistContent}; got != want[id] {
			t.Errorf("GetSession returned turn %d as %q, stored %q", turn.Index, got, want[id])
		}
	}
	opts := SearchOptions{Limit: 5, Agent: AgentAll}
	results, err := store.KeywordSearch(ctx, "meeting", opts)
	check("KeywordSearch", results, err)
	results, err = store.VectorSearch(ctx, embedding, 5, 0)
	check("VectorSearch", results, err)
	results, err = store.HybridSearch(ctx, embedding, "meeting", 5, 0, 0.5, 0.5)
	check("HybridSearch", results, err)
	results, err = store.FilteredSearch(ctx, embedding, opts)
	check("FilteredSearch", results, err)
	results, err = store.FilteredHybridSearch(ctx, embedding, "meeting", opts)
	check("FilteredHybridSearch", results, err)

	// The same readers, once the vectors are in the compact sidecar.
	if _, err := store.RebuildTQVectorStore(ctx); err != nil {
		t.Fatal(err)
	}
	results, err = store.VectorSearch(ctx, embedding, 5, 0)
	check("VectorSearch over the sidecar", results, err)
	results, err = store.HybridSearch(ctx, embedding, "meeting", 5, 0, 0.5, 0.5)
	check("HybridSearch over the sidecar", results, err)
	results, err = store.FilteredSearch(ctx, embedding, opts)
	check("FilteredSearch over the sidecar", results, err)
	results, err = store.FilteredHybridSearch(ctx, embedding, "meeting", opts)
	check("FilteredHybridSearch over the sidecar", results, err)

	if _, err := store.RefreshRecallIndex(ctx); err != nil {
		t.Fatal(err)
	}
	results, err = store.RecallSearch(ctx, "meeting", nil, nil, 5)
	check("RecallSearch", results, err)
}

package conv

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"time"
)

// DocumentEmbedder generates embeddings for conversation turns.
type DocumentEmbedder interface {
	EmbedDocuments(context.Context, []string) ([][]float32, error)
}

// Indexer handles indexing conversations.
type Indexer struct {
	store    *Store
	embedder DocumentEmbedder
	chunker  *Chunker
	force    bool
	reader   string // this program, to the files it reads; see IndexFile

	afterFileIndexed func() // test hook after a file's sessions are indexed and before the file is remembered
}

// IndexerConfig configures the indexer.
type IndexerConfig struct {
	Store    *Store
	Embedder DocumentEmbedder
	Chunker  *Chunker
	Force    bool // Re-index even if session exists
}

// NewIndexer creates a new conversation indexer.
func NewIndexer(cfg IndexerConfig) *Indexer {
	chunker := cfg.Chunker
	if chunker == nil {
		chunker = NewChunker()
	}

	return &Indexer{
		store:    cfg.Store,
		embedder: cfg.Embedder,
		chunker:  chunker,
		force:    cfg.Force,
		reader:   thisProgram(),
	}
}

// IndexResult contains the results of an indexing operation.
type IndexResult struct {
	Agent           AgentType
	SessionsFound   int
	SessionsIndexed int
	TurnsIndexed    int
	Errors          []error
	Duration        time.Duration
}

// IndexSessions indexes a batch of parsed sessions.
func (idx *Indexer) IndexSessions(ctx context.Context, sessions []*Session) (*IndexResult, error) {
	result, _ := idx.indexSessions(ctx, sessions)
	return result, nil
}

// indexSessions indexes sessions, and returns the content hash of each that
// it indexed or found indexed.
func (idx *Indexer) indexSessions(ctx context.Context, sessions []*Session) (*IndexResult, map[string]string) {
	startTime := time.Now()
	result := &IndexResult{}
	hashes := make(map[string]string, len(sessions))

	if len(sessions) > 0 {
		result.Agent = sessions[0].Agent
	}

	for _, session := range sessions {
		result.SessionsFound++
		session.TotalTokens = EstimateSessionTokens(session)
		contentHash, err := sessionContentHash(session)
		if err != nil {
			result.Errors = append(result.Errors, fmt.Errorf("hash session %s failed: %w", session.ID, err))
			continue
		}

		if !idx.force {
			meta, exists, err := idx.store.GetSessionMeta(ctx, session.ID)
			if err != nil {
				result.Errors = append(result.Errors, fmt.Errorf("check session meta for %s failed: %w", session.ID, err))
				continue
			}
			if exists && meta.ContentHash == contentHash {
				missing, err := idx.store.MissingEmbeddingsCountForSession(ctx, session.ID)
				if err != nil {
					result.Errors = append(result.Errors, fmt.Errorf("check missing embeddings for %s failed: %w", session.ID, err))
					continue
				}
				if missing == 0 {
					hashes[session.ID] = contentHash
					continue
				}
			}
		}

		if err := idx.indexSessionWithHash(ctx, session, contentHash); err != nil {
			result.Errors = append(result.Errors, fmt.Errorf("index session %s failed: %w", session.ID, err))
			continue
		}

		hashes[session.ID] = contentHash
		result.SessionsIndexed++
		result.TurnsIndexed += len(session.Turns)
	}

	result.Duration = time.Since(startTime)
	return result, hashes
}

// IndexSession indexes a single session unless its content-addressed snapshot is current.
func (idx *Indexer) IndexSession(ctx context.Context, session *Session) error {
	session.TotalTokens = EstimateSessionTokens(session)
	contentHash, err := sessionContentHash(session)
	if err != nil {
		return err
	}
	if !idx.force {
		meta, exists, err := idx.store.GetSessionMeta(ctx, session.ID)
		if err != nil {
			return err
		}
		if exists && meta.ContentHash == contentHash {
			missing, err := idx.store.MissingEmbeddingsCountForSession(ctx, session.ID)
			if err != nil {
				return err
			}
			if missing == 0 {
				return nil
			}
		}
	}
	return idx.indexSessionWithHash(ctx, session, contentHash)
}

// RebuildTQVectorStore refreshes the compact TQ-MSE sidecar for conversation search.
func (idx *Indexer) RebuildTQVectorStore(ctx context.Context) (int, error) {
	return idx.store.RebuildTQVectorStore(ctx)
}

// RefreshRecallIndex brings the recall index up to date with the stored turns.
// Recall uses it only while it matches them, so call it after indexing.
func (idx *Indexer) RefreshRecallIndex(ctx context.Context) (int, error) {
	return idx.store.RefreshRecallIndex(ctx)
}

func sessionContentHash(session *Session) (string, error) {
	data, err := json.Marshal(session)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// indexSessionWithHash embeds what changed in the parsed snapshot and publishes it.
//
// A turn's vector depends on its prompt and assistant message alone, and a
// session mostly changes by growing. So the turns that are stored with the
// same text keep their rows and vectors, and only the others are embedded and
// written: indexing a session that gained a turn costs one turn, not the
// session. With force, every turn is embedded and written again.
func (idx *Indexer) indexSessionWithHash(ctx context.Context, session *Session, contentHash string) error {
	if idx.embedder == nil {
		return fmt.Errorf("conversation indexing requires an embedder")
	}
	if !idx.force {
		// Another writer may change the store between reading the stored turns
		// and writing the difference; then the difference is taken again.
		for attempt := 0; attempt < 3; attempt++ {
			err := idx.updateSession(ctx, session, contentHash)
			if !errors.Is(err, errSessionChangedWhileIndexing) {
				return err
			}
		}
	}
	return idx.replaceSession(ctx, session, contentHash)
}

// replaceSession embeds every turn of the session and stores it whole.
func (idx *Indexer) replaceSession(ctx context.Context, session *Session, contentHash string) error {
	positions := make([]int, len(session.Turns))
	for i := range positions {
		positions[i] = i
	}
	turnIDs, embeddings, err := idx.embedTurns(ctx, session, positions)
	if err != nil {
		return err
	}
	if err := idx.store.ReplaceSessionWithEmbeddings(ctx, session, turnIDs, embeddings, contentHash); err != nil {
		return fmt.Errorf("failed to publish session snapshot: %w", err)
	}
	return nil
}

// updateSession embeds and stores the turns of the session that differ from
// its stored turns.
func (idx *Indexer) updateSession(ctx context.Context, session *Session, contentHash string) error {
	stored, err := idx.store.storedSession(ctx, session.ID)
	if err != nil {
		return fmt.Errorf("read stored session turns: %w", err)
	}
	if len(stored.turns) == 0 {
		return idx.replaceSession(ctx, session, contentHash)
	}
	change := sessionChange{generation: stored.generation, stored: stored, turns: make(map[int]turnState, len(session.Turns))}
	var embed []int // positions of the turns that need a vector
	for position := range session.Turns {
		turn := &session.Turns[position]
		if _, twice := change.turns[turn.Index]; twice {
			return fmt.Errorf("session %s has two turns with index %d", session.ID, turn.Index)
		}
		now := stateOfTurn(turn)
		change.turns[turn.Index] = now
		old, ok := stored.turns[turn.Index]
		switch {
		case !ok:
			change.added = append(change.added, position)
			embed = append(embed, position)
		case old.text != now.text:
			change.rewritten = append(change.rewritten, position)
			embed = append(embed, position)
		default:
			if !old.timestamp.Equal(now.timestamp) || old.hasCode != now.hasCode || old.codeLangs != now.codeLangs ||
				old.parentUUID != now.parentUUID || old.isSidechain != now.isSidechain {
				change.retouched = append(change.retouched, position)
			}
			if !old.embedded {
				embed = append(embed, position)
			}
		}
	}
	for index := range stored.turns {
		if _, ok := change.turns[index]; !ok {
			change.removed = append(change.removed, index)
		}
	}
	sort.Ints(change.removed)
	turnIDs, embeddings, err := idx.embedTurns(ctx, session, embed)
	if err != nil {
		return err
	}
	if err := idx.store.UpdateSessionWithEmbeddings(ctx, session, change, turnIDs, embeddings, contentHash); err != nil {
		if errors.Is(err, errSessionChangedWhileIndexing) {
			return err
		}
		return fmt.Errorf("failed to publish session snapshot: %w", err)
	}
	return nil
}

// embedTurns returns the vector of each turn of the session at positions,
// with the turn IDs in sorted order. A turn longer than the model's context
// is embedded in chunks, and its vector is their mean.
func (idx *Indexer) embedTurns(ctx context.Context, session *Session, positions []int) ([]string, [][]float32, error) {
	var chunks []TurnChunk
	for _, position := range positions {
		chunks = append(chunks, idx.chunker.ChunkTurn(session.ID, &session.Turns[position])...)
	}
	type turnEmbedding struct {
		sum   []float32
		count int
	}
	pooled := make(map[string]*turnEmbedding)
	const batchSize = 10
	for i := 0; i < len(chunks); i += batchSize {
		end := i + batchSize
		if end > len(chunks) {
			end = len(chunks)
		}
		batch := chunks[i:end]
		contents := make([]string, len(batch))
		for j := range batch {
			contents[j] = batch[j].Content
		}

		embeddings, err := idx.embedder.EmbedDocuments(ctx, contents)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to generate embeddings: %w", err)
		}
		if len(embeddings) != len(batch) {
			return nil, nil, fmt.Errorf("embedding backend returned %d vectors for %d documents", len(embeddings), len(batch))
		}
		for j, embedding := range embeddings {
			turnID := fmt.Sprintf("%s:%d", batch[j].SessionID, batch[j].TurnIndex)
			entry := pooled[turnID]
			if entry == nil {
				entry = &turnEmbedding{sum: make([]float32, len(embedding))}
				pooled[turnID] = entry
			}
			if len(entry.sum) != len(embedding) {
				return nil, nil, fmt.Errorf("inconsistent embedding dimensions for %s", turnID)
			}
			for dim, value := range embedding {
				entry.sum[dim] += value
			}
			entry.count++
		}
	}

	turnIDs := make([]string, 0, len(pooled))
	for turnID := range pooled {
		turnIDs = append(turnIDs, turnID)
	}
	sort.Strings(turnIDs)
	embeddings := make([][]float32, 0, len(turnIDs))
	for _, turnID := range turnIDs {
		entry := pooled[turnID]
		if entry.count == 0 {
			continue
		}
		for dim := range entry.sum {
			entry.sum[dim] /= float32(entry.count)
		}
		embeddings = append(embeddings, entry.sum)
	}
	if len(turnIDs) != len(positions) {
		return nil, nil, fmt.Errorf("generated embeddings for %d of %d turns", len(turnIDs), len(positions))
	}
	return turnIDs, embeddings, nil
}

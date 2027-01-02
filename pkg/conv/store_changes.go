package conv

import (
	"context"
	"database/sql"
	"strings"
)

// The files derived from the stored conversations, the compact vector sidecar
// and the recall index, each record the conversation generation they were
// made from. Every write advances the generation by one. So when a store has
// made every write between the generation of such a file and the current one,
// it knows exactly what changed since the file was made, and can bring the
// file up to date from that alone instead of reading every stored turn again.
// The store keeps its own writes for this. A generation it did not produce
// means that another store wrote, and then the file is rebuilt in full.

// storeWrite is what one committed write of a store changed.
type storeWrite struct {
	generation int64 // the conversation generation the write produced
	// sessions are the sessions whose row or turns the write changed.
	sessions []string
	// embeddings are the IDs of the embeddings the write stored or removed.
	// An entry that ends in a colon stands for every ID that starts with it.
	embeddings []string
	// uncovered is set when the write may have left a turn without an
	// embedding.
	uncovered bool
}

// maxStoreWriteEntries bounds the sessions and embeddings the store remembers
// across its writes. Past it the oldest writes are forgotten, and a file made
// before them is rebuilt in full.
const maxStoreWriteEntries = 1 << 16

// recordWrite remembers a committed write. Writes whose generations do not
// follow each other cannot vouch for what happened between them, so a gap
// starts the record anew.
func (s *Store) recordWrite(write storeWrite) {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if n := len(s.writes); n > 0 && s.writes[n-1].generation+1 != write.generation {
		s.writes, s.writeEntries = nil, 0
	}
	s.writes = append(s.writes, write)
	s.writeEntries += len(write.sessions) + len(write.embeddings)
	for len(s.writes) > 1 && s.writeEntries > maxStoreWriteEntries {
		s.writeEntries -= len(s.writes[0].sessions) + len(s.writes[0].embeddings)
		s.writes = s.writes[1:]
	}
}

// writesBetween returns the writes that took the store from generation from
// to generation to, oldest first. It reports false when this store did not
// make all of them.
func (s *Store) writesBetween(from, to int64) ([]storeWrite, bool) {
	if from == to {
		return nil, true
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if from > to || len(s.writes) == 0 {
		return nil, false
	}
	// The recorded generations are consecutive.
	first, last := s.writes[0].generation, s.writes[len(s.writes)-1].generation
	if from+1 < first || to > last {
		return nil, false
	}
	return s.writes[from+1-first : to+1-first : to+1-first], true
}

// embeddingChanges collects the embeddings that writes stored or removed.
type embeddingChanges struct {
	ids      map[string]struct{}
	prefixes []string // each ends in a colon
}

func newEmbeddingChanges(writes []storeWrite) *embeddingChanges {
	changes := &embeddingChanges{ids: make(map[string]struct{})}
	seen := make(map[string]struct{})
	for _, write := range writes {
		for _, id := range write.embeddings {
			if !strings.HasSuffix(id, ":") {
				changes.ids[id] = struct{}{}
				continue
			}
			if _, ok := seen[id]; !ok {
				seen[id] = struct{}{}
				changes.prefixes = append(changes.prefixes, id)
			}
		}
	}
	// An ID under a prefix is covered by it.
	for id := range changes.ids {
		if changes.underPrefix(id) {
			delete(changes.ids, id)
		}
	}
	return changes
}

func (c *embeddingChanges) underPrefix(id string) bool {
	for _, prefix := range c.prefixes {
		if strings.HasPrefix(id, prefix) {
			return true
		}
	}
	return false
}

// changed reports whether the embedding of id may have changed.
func (c *embeddingChanges) changed(id string) bool {
	if _, ok := c.ids[id]; ok {
		return true
	}
	return c.underPrefix(id)
}

// read returns the stored embeddings that may have changed, as
// exportTurnEmbeddingsFrom returns all of them: those of the store's
// dimensions.
func (c *embeddingChanges) read(ctx context.Context, q sqlQuerier, dims int) ([]string, [][]float32, error) {
	var ids []string
	var embeddings [][]float32
	scan := func(rows *sql.Rows) error {
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var id string
			var blob []byte
			if err := rows.Scan(&id, &blob); err != nil {
				return err
			}
			embedding := blobToFloat32(blob)
			if len(embedding) != dims {
				continue
			}
			ids = append(ids, id)
			embeddings = append(embeddings, embedding)
		}
		return rows.Err()
	}
	exact := make([]any, 0, len(c.ids))
	for id := range c.ids {
		exact = append(exact, id)
	}
	const batchSize = 500
	for len(exact) > 0 {
		batch := exact[:min(len(exact), batchSize)]
		exact = exact[len(batch):]
		rows, err := q.QueryContext(ctx, `
			SELECT turn_id, embedding FROM conv_turn_embeddings
			WHERE embedding IS NOT NULL AND turn_id IN (?`+strings.Repeat(",?", len(batch)-1)+`)`, batch...)
		if err != nil {
			return nil, nil, err
		}
		if err := scan(rows); err != nil {
			return nil, nil, err
		}
	}
	for i, prefix := range c.prefixes {
		// A prefix within another is read with that one.
		nested := false
		for j, other := range c.prefixes {
			if i != j && strings.HasPrefix(prefix, other) {
				nested = true
				break
			}
		}
		if nested {
			continue
		}
		// A semicolon follows a colon, so the range holds exactly the IDs
		// that start with the prefix.
		rows, err := q.QueryContext(ctx, `
			SELECT turn_id, embedding FROM conv_turn_embeddings
			WHERE embedding IS NOT NULL AND turn_id >= ? AND turn_id < ?`, prefix, prefix[:len(prefix)-1]+";")
		if err != nil {
			return nil, nil, err
		}
		if err := scan(rows); err != nil {
			return nil, nil, err
		}
	}
	return ids, embeddings, nil
}

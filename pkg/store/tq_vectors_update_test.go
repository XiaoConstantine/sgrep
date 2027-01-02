package store

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// An artifact updated from an existing one must be the file a build from all
// the vectors writes, whatever was added, replaced and dropped.
func TestUpdateTQVectorStoreWritesTheFileOfAFullBuild(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	const dims = 64
	opts := TQVectorBuildOptions{Dims: dims, Bits: 4, Seed: 42}
	rng := rand.New(rand.NewSource(7))

	// The vectors the artifact should hold, by ID.
	vectors := map[string][]float32{}
	for i := 0; i < 300; i++ {
		vectors[fmt.Sprintf("session-%02d:%d", i%20, i/20)] = randomTQVector(rng, dims)
	}
	full := func(name string) []byte {
		t.Helper()
		ids := make([]string, 0, len(vectors))
		for id := range vectors {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		// A full build takes the vectors in any order.
		rng.Shuffle(len(ids), func(i, j int) { ids[i], ids[j] = ids[j], ids[i] })
		embeddings := make([][]float32, len(ids))
		for i, id := range ids {
			embeddings[i] = vectors[id]
		}
		path := filepath.Join(dir, name)
		if _, err := BuildTQVectorStoreAtPath(ctx, path, ids, embeddings, opts); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}

	current := filepath.Join(dir, "current.tqmse")
	if err := os.WriteFile(current, full("first.tqmse"), 0o644); err != nil {
		t.Fatal(err)
	}
	for round := 0; round < 40; round++ {
		base, err := OpenTQVectorStoreAtPath(current)
		if err != nil {
			t.Fatal(err)
		}
		// Drop the vectors of one session, or some single vectors, and give
		// some new and some replaced ones.
		dropped := map[string]bool{}
		prefix := ""
		if round%3 == 0 {
			prefix = fmt.Sprintf("session-%02d:", rng.Intn(25))
		}
		var ids []string
		var embeddings [][]float32
		for id := range vectors {
			switch {
			case prefix != "" && strings.HasPrefix(id, prefix), rng.Intn(40) == 0:
				dropped[id] = true
			case rng.Intn(30) == 0:
				ids = append(ids, id)
				embeddings = append(embeddings, randomTQVector(rng, dims))
			}
		}
		for i := rng.Intn(6); i > 0; i-- {
			id := fmt.Sprintf("session-%02d:%d", rng.Intn(25), 100+rng.Intn(1000))
			if _, ok := vectors[id]; ok || dropped[id] {
				continue
			}
			vectors[id] = nil // filled below
			ids = append(ids, id)
			embeddings = append(embeddings, randomTQVector(rng, dims))
		}
		for id := range dropped {
			delete(vectors, id)
		}
		for i, id := range ids {
			vectors[id] = embeddings[i]
		}
		drop := func(id string) bool {
			return dropped[id] || (prefix != "" && strings.HasPrefix(id, prefix))
		}
		next := filepath.Join(dir, "next.tqmse")
		count, sum, err := UpdateTQVectorStoreAtPath(ctx, next, base, drop, ids, embeddings, opts)
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		if err := base.Close(); err != nil {
			t.Fatal(err)
		}
		got, err := os.ReadFile(next)
		if err != nil {
			t.Fatal(err)
		}
		want := full("full.tqmse")
		if !bytes.Equal(got, want) {
			t.Fatalf("round %d: updated artifact differs from a full build (%d and %d bytes)", round, len(got), len(want))
		}
		if count != len(vectors) {
			t.Fatalf("round %d: count = %d, want %d", round, count, len(vectors))
		}
		if digest := sha256.Sum256(got); sum != hex.EncodeToString(digest[:]) {
			t.Fatalf("round %d: reported SHA-256 %s is not the file's", round, sum)
		}
		if err := os.Rename(next, current); err != nil {
			t.Fatal(err)
		}
	}
}

func TestUpdateTQVectorStoreRefusesAnArtifactOfOtherParameters(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	const dims = 64
	rng := rand.New(rand.NewSource(3))
	ids := []string{"a", "b"}
	embeddings := [][]float32{randomTQVector(rng, dims), randomTQVector(rng, dims)}
	path := filepath.Join(dir, "base.tqmse")
	if _, err := BuildTQVectorStoreAtPath(ctx, path, ids, embeddings, TQVectorBuildOptions{Dims: dims, Bits: 4, Seed: 42}); err != nil {
		t.Fatal(err)
	}
	base, err := OpenTQVectorStoreAtPath(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = base.Close() }()
	next := filepath.Join(dir, "next.tqmse")
	for name, opts := range map[string]TQVectorBuildOptions{
		"seed": {Dims: dims, Bits: 4, Seed: 43},
		"bits": {Dims: dims, Bits: 2, Seed: 42},
	} {
		if _, _, err := UpdateTQVectorStoreAtPath(ctx, next, base, nil, nil, nil, opts); !errors.Is(err, ErrTQVectorUpdateUnfit) {
			t.Fatalf("other %s: err = %v, want ErrTQVectorUpdateUnfit", name, err)
		}
		if _, err := os.Stat(next); !os.IsNotExist(err) {
			t.Fatalf("other %s: a file was written: %v", name, err)
		}
	}
	// Dropping every vector leaves nothing to write.
	count, _, err := UpdateTQVectorStoreAtPath(ctx, next, base, func(string) bool { return true }, nil, nil, TQVectorBuildOptions{Dims: dims, Bits: 4, Seed: 42})
	if err != nil || count != 0 {
		t.Fatalf("dropping everything: count = %d, err = %v", count, err)
	}
	if _, err := os.Stat(next); !os.IsNotExist(err) {
		t.Fatalf("dropping everything wrote a file: %v", err)
	}
	if _, _, err := UpdateTQVectorStoreAtPath(ctx, next, base, nil, []string{"c", "c"}, [][]float32{embeddings[0], embeddings[1]}, TQVectorBuildOptions{Dims: dims, Bits: 4, Seed: 42}); err == nil {
		t.Fatal("a vector given twice was accepted")
	}
}

package store

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/XiaoConstantine/sgrep/pkg/util"
)

// ErrTQVectorUpdateUnfit reports that a compact vector artifact cannot be
// derived from the one given: that one was written with other parameters, or
// is not laid out as this version lays one out. Build the artifact from all
// the vectors instead.
var ErrTQVectorUpdateUnfit = errors.New("compact vector artifact cannot be updated from the existing one")

// tqBuildQuantizer is the quantizer a build configuration gives, with its
// serialized form. Making one takes longer than encoding a few vectors, and it
// depends on the configuration alone, so a process makes each once.
type tqBuildQuantizer struct {
	once      sync.Once
	quantizer *util.TQMSEQuantizer
	metadata  []byte
	err       error
}

var tqBuildQuantizers sync.Map // util.TQMSEConfig -> *tqBuildQuantizer

func tqQuantizerFor(cfg util.TQMSEConfig) (*util.TQMSEQuantizer, []byte, error) {
	value, _ := tqBuildQuantizers.LoadOrStore(cfg, &tqBuildQuantizer{})
	entry := value.(*tqBuildQuantizer)
	entry.once.Do(func() {
		entry.quantizer, entry.err = util.NewTQMSEQuantizer(cfg)
		if entry.err == nil {
			entry.metadata, entry.err = entry.quantizer.Serialize()
		}
	})
	return entry.quantizer, entry.metadata, entry.err
}

// UpdateTQVectorStoreAtPath writes to path the artifact that
// BuildTQVectorStoreAtPath writes for the vectors of base after a change:
// without the vectors whose ID drop reports, and with the vectors of ids,
// each of which replaces the vector base has under that ID. The file is the
// same, byte for byte, as one built from all the vectors, but only the given
// vectors are encoded: the codes of the others are copied from base. It
// returns the number of vectors written and the SHA-256 of the file in hex.
//
// When no vector is left it writes nothing and returns zero. It returns
// ErrTQVectorUpdateUnfit when base cannot serve, and base must stay open
// until it returns.
//
// The file is not synced to the disk, which takes longer than writing it. A
// power failure may so leave it incomplete: a caller that keeps the file must
// check it against the returned SHA-256 when it opens it, as the conversation
// store does with the hash it records for its sidecar.
func UpdateTQVectorStoreAtPath(ctx context.Context, path string, base *TQVectorStore, drop func(id string) bool, ids []string, embeddings [][]float32, opts TQVectorBuildOptions) (int, string, error) {
	if len(ids) != len(embeddings) {
		return 0, "", fmt.Errorf("id/vector count mismatch: %d ids, %d vectors", len(ids), len(embeddings))
	}
	if base == nil {
		return 0, "", ErrTQVectorUpdateUnfit
	}
	dims := opts.Dims
	if dims <= 0 {
		dims = getDims()
	}
	bits := opts.Bits
	if bits <= 0 {
		bits = tqVectorDefaultBit
	}
	seed := opts.Seed
	if seed == 0 {
		seed = tqVectorDefaultSeed
	}
	q, metadata, err := tqQuantizerFor(util.TQMSEConfig{Dims: dims, Bits: bits, Seed: seed})
	if err != nil {
		return 0, "", err
	}
	codeSize := q.CodeSize()

	base.mu.RLock()
	defer base.mu.RUnlock()
	// base's codes are reused as they are, so they must be what this build
	// would compute: the same quantizer, which its serialized form identifies.
	if base.data == nil || base.dims != dims || base.bits != bits || base.codeSize != codeSize || !bytes.Equal(base.metadata, metadata) {
		return 0, "", ErrTQVectorUpdateUnfit
	}

	// The given vectors in the order of their IDs, which is the file's order.
	order := make([]int, len(ids))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int { return strings.Compare(ids[a], ids[b]) })
	for i := 1; i < len(order); i++ {
		if ids[order[i-1]] == ids[order[i]] {
			return 0, "", fmt.Errorf("vector %s given twice", ids[order[i]])
		}
	}

	// sources lists the vectors of the new file in order: a vector of base by
	// its position, or a given vector as the complement of its position.
	sources := make([]int, 0, base.vectorCount+len(ids))
	indexSize := 0
	add := func(id string, source int) error {
		if len(id) > int(^uint16(0)) {
			return fmt.Errorf("vector id too long: %s", id)
		}
		sources = append(sources, source)
		indexSize += 2 + len(id)
		return nil
	}
	next := 0
	for i, id := range base.ids {
		if i > 0 && base.ids[i-1] >= id {
			return 0, "", ErrTQVectorUpdateUnfit
		}
		for next < len(order) && ids[order[next]] < id {
			if err := add(ids[order[next]], ^order[next]); err != nil {
				return 0, "", err
			}
			next++
		}
		if next < len(order) && ids[order[next]] == id {
			// The given vector replaces base's.
			if err := add(id, ^order[next]); err != nil {
				return 0, "", err
			}
			next++
			continue
		}
		if drop != nil && drop(id) {
			continue
		}
		if err := add(id, i); err != nil {
			return 0, "", err
		}
	}
	for ; next < len(order); next++ {
		if err := add(ids[order[next]], ^order[next]); err != nil {
			return 0, "", err
		}
	}
	if len(sources) == 0 {
		return 0, "", nil
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return 0, "", err
	}
	f, err := os.CreateTemp(dir, filepath.Base(path)+".*.tmp")
	if err != nil {
		return 0, "", err
	}
	tmpPath := f.Name()
	defer func() {
		_ = f.Close()
		_ = os.Remove(tmpPath)
	}()

	hash := sha256.New()
	w := bufio.NewWriterSize(io.MultiWriter(f, hash), 1<<20)
	header := tqVectorHeader(dims, bits, len(sources), codeSize, len(metadata), indexSize)
	if _, err := w.Write(header); err != nil {
		return 0, "", err
	}
	if _, err := w.Write(metadata); err != nil {
		return 0, "", err
	}
	var length [2]byte
	for _, source := range sources {
		id := ""
		if source >= 0 {
			id = base.ids[source]
		} else {
			id = ids[^source]
		}
		binary.LittleEndian.PutUint16(length[:], uint16(len(id)))
		if _, err := w.Write(length[:]); err != nil {
			return 0, "", err
		}
		if _, err := w.WriteString(id); err != nil {
			return 0, "", err
		}
	}

	encoder := q.NewEncoder()
	code := util.TQMSECode{Codes: make([]byte, codeSize)}
	norm := make([]float32, dims)
	for i := 0; i < len(sources); {
		if err := ctx.Err(); err != nil {
			return 0, "", err
		}
		source := sources[i]
		if source >= 0 {
			// Vectors that follow one another in base do so in the file:
			// their codes are written as one piece, which is most of the
			// file after a small change.
			end := i + 1
			for end < len(sources) && sources[end] == sources[end-1]+1 {
				end++
			}
			start := base.codesOffset + source*codeSize
			if _, err := w.Write(base.data[start : start+(end-i)*codeSize]); err != nil {
				return 0, "", err
			}
			i = end
			continue
		}
		encoded, err := tqEncodeVector(encoder, code, norm, ids[^source], embeddings[^source], dims)
		if err != nil {
			return 0, "", err
		}
		if _, err := w.Write(encoded.Codes); err != nil {
			return 0, "", err
		}
		i++
	}
	if err := w.Flush(); err != nil {
		return 0, "", err
	}
	if err := f.Close(); err != nil {
		return 0, "", err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return 0, "", err
	}
	return len(sources), hex.EncodeToString(hash.Sum(nil)), nil
}

// tqEncodeVector encodes one vector as the artifact stores it: normalized,
// then quantized. code and norm are scratch space of the code size and of
// dims values.
func tqEncodeVector(encoder *util.TQMSEEncoder, code util.TQMSECode, norm []float32, id string, vec []float32, dims int) (util.TQMSECode, error) {
	if len(vec) != dims {
		return code, fmt.Errorf("vector %s has %d dims, expected %d", id, len(vec), dims)
	}
	copy(norm, vec)
	norm = util.NormalizeVector(norm)
	encoded, err := encoder.EncodeInto(code, norm)
	if err != nil {
		return code, fmt.Errorf("encode vector %s: %w", id, err)
	}
	return encoded, nil
}

// tqVectorHeader returns the header of an artifact whose quantizer metadata,
// ID index and codes follow it in that order.
func tqVectorHeader(dims, bits, count, codeSize, metadataSize, indexSize int) []byte {
	metadataOffset := tqVectorHeaderSize
	indexOffset := metadataOffset + metadataSize
	codesOffset := indexOffset + indexSize
	header := make([]byte, tqVectorHeaderSize)
	copy(header[0:4], tqVectorMagic)
	binary.LittleEndian.PutUint32(header[4:8], tqVectorVersion)
	binary.LittleEndian.PutUint32(header[8:12], uint32(dims))
	binary.LittleEndian.PutUint32(header[12:16], uint32(bits))
	binary.LittleEndian.PutUint32(header[16:20], uint32(count))
	binary.LittleEndian.PutUint32(header[20:24], uint32(codeSize))
	binary.LittleEndian.PutUint32(header[24:28], uint32(metadataOffset))
	binary.LittleEndian.PutUint32(header[28:32], uint32(metadataSize))
	binary.LittleEndian.PutUint32(header[32:36], uint32(indexOffset))
	binary.LittleEndian.PutUint32(header[36:40], uint32(indexSize))
	binary.LittleEndian.PutUint32(header[40:44], uint32(codesOffset))
	return header
}

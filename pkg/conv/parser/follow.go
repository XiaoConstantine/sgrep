package parser

import (
	"hash/crc32"
	"io"
	"math"
	"os"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/XiaoConstantine/sgrep/pkg/conv"
)

const (
	// followerBudget is about how many bytes of records a Follower keeps.
	followerBudget = 256 << 20

	// followBlock is how many bytes of a file one checksum covers. Blocks
	// are checked side by side: reading the file back is most of the cost,
	// and a long session's file holds a gigabyte.
	followBlock = 1 << 20

	// followCheckers is the most blocks checked at a time. More readers
	// than this share the memory's bandwidth and gain nothing.
	followCheckers = 8
)

// Follower reads session files that grow while they are watched. Agents
// append to a session's file as the session goes on, and a long session's
// file holds hundreds of megabytes, nearly all of it tool output that no
// session keeps. A Follower remembers the records of the lines it has read
// of a file, so that reading the file again costs its new lines and a
// checksum of the old ones.
//
// What it returns is what the parser's Parse returns for the file as it is:
// it reads again from the start whenever the part it has read is no longer
// what the file starts with.
type Follower struct {
	mu      sync.Mutex
	budget  int64
	files   map[followKey]*followed
	held    int64    // the weight of files
	clock   uint64   // counts uses, for followed.used
	block   int64    // the bytes of a file that one checksum covers
	buffers [][]byte // one of block bytes for each checker

	decoded int // counts the lines decoded
}

type followKey struct {
	agent conv.AgentType
	path  string
}

// followed is what a Follower remembers of one file.
type followed struct {
	records []any    // of the lines before offset
	offset  int64    // the end of the last whole line read
	sums    []uint32 // CRC-32C of each block of the file before offset; the last block may be short
	weight  int64    // about how many bytes the records hold
	used    uint64
}

var followTable = crc32.MakeTable(crc32.Castagnoli)

// read adds a line that follows the bytes before offset, to checksums of
// blocks of block bytes.
func (s *followed) read(raw []byte, block int64) {
	for len(raw) > 0 {
		at := s.offset % block
		if at == 0 {
			s.sums = append(s.sums, 0)
		}
		n := int(min(int64(len(raw)), block-at))
		last := len(s.sums) - 1
		s.sums[last] = crc32.Update(s.sums[last], followTable, raw[:n])
		s.offset += int64(n)
		raw = raw[n:]
	}
}

// NewFollower returns a Follower that has read nothing.
func NewFollower() *Follower {
	return &Follower{budget: followerBudget, block: followBlock, files: make(map[followKey]*followed)}
}

// Decoded returns how many lines the follower has decoded. It decodes a line
// of a file once, however often the file is parsed, unless it has to read the
// file again from its start.
func (f *Follower) Decoded() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.decoded
}

// Parse returns the sessions of the file at sourcePath, as p.Parse does.
func (f *Follower) Parse(p Parser, sourcePath string) ([]*conv.Session, error) {
	format, ok := p.(lineFormat)
	if !ok {
		return p.Parse(sourcePath)
	}
	file, err := os.Open(sourcePath)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()

	f.mu.Lock()
	defer f.mu.Unlock()
	key := followKey{agent: p.AgentType(), path: sourcePath}
	state := f.files[key]
	if state != nil {
		// It is kept again once the file is read.
		delete(f.files, key)
		f.held -= state.weight
		if !f.startsWith(file, state) {
			state = nil
		}
	}
	if state == nil {
		state = &followed{}
	}

	// A file that is being written may end in a line without a newline.
	// Parse reads such a line as any other, and so is it read here. It is
	// not kept: it may be the beginning of a longer line.
	var last any
	reader := io.NewSectionReader(file, state.offset, math.MaxInt64-state.offset)
	err = forEachJSONLLine(reader, func(raw []byte) error {
		record, weight := decodeRawLine(format, raw)
		f.decoded++
		if raw[len(raw)-1] != '\n' {
			last = record
			return nil
		}
		state.read(raw, f.block)
		if record != nil {
			state.records = append(state.records, record)
			state.weight += int64(weight)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	records := state.records
	if last != nil {
		records = append(records[:len(records):len(records)], last)
	}
	sessions, err := format.assemble(records, sourcePath)

	f.clock++
	state.used = f.clock
	f.files[key] = state
	f.held += state.weight
	for f.held > f.budget {
		var oldest followKey
		var found *followed
		for key, state := range f.files {
			if found == nil || state.used < found.used {
				oldest, found = key, state
			}
		}
		delete(f.files, oldest)
		f.held -= found.weight
	}
	return sessions, err
}

// startsWith reports whether file still starts with the bytes that state
// holds the records of.
func (f *Follower) startsWith(file *os.File, state *followed) bool {
	stat, err := file.Stat()
	if err != nil || stat.Size() < state.offset {
		return false
	}
	checkers := min(len(state.sums), followCheckers, runtime.GOMAXPROCS(0))
	for len(f.buffers) < checkers {
		f.buffers = append(f.buffers, make([]byte, f.block))
	}
	var next atomic.Int64
	var differs atomic.Bool
	check := func(buffer []byte) {
		for !differs.Load() {
			block := next.Add(1) - 1
			if block >= int64(len(state.sums)) {
				return
			}
			start := block * f.block
			size := min(f.block, state.offset-start)
			// ReadAt returns an error when it reads fewer bytes.
			if _, err := file.ReadAt(buffer[:size], start); err != nil || crc32.Checksum(buffer[:size], followTable) != state.sums[block] {
				differs.Store(true)
			}
		}
	}
	if checkers <= 1 {
		if checkers == 1 {
			check(f.buffers[0])
		}
		return !differs.Load()
	}
	var wait sync.WaitGroup
	for _, buffer := range f.buffers[:checkers] {
		wait.Add(1)
		go func() {
			defer wait.Done()
			check(buffer)
		}()
	}
	wait.Wait()
	return !differs.Load()
}

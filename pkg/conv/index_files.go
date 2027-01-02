package conv

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"sync"
	"time"
)

// fileSettled is how long a file must have been left alone for the store to
// remember how it was. A file that changed later than this may change again
// before its clock moves on, and would then look as it was.
const fileSettled = 2 * time.Second

// thisProgram names the program that is running, to tell what it read of a
// file from what another build would read. It is empty when the program
// cannot tell which it is.
var thisProgram = sync.OnceValue(func() string {
	path, err := os.Executable()
	if err != nil {
		return ""
	}
	stat, err := os.Stat(path)
	if err != nil {
		return ""
	}
	sum := sha256.New()
	_, _ = fmt.Fprintf(sum, "%s\x00%d\x00%d\x00", path, stat.Size(), stat.ModTime().UnixNano())
	if info, ok := debug.ReadBuildInfo(); ok {
		_, _ = io.WriteString(sum, info.String())
	}
	return hex.EncodeToString(sum.Sum(nil)[:16])
})

// IndexFile indexes the sessions that an agent's file holds. parse reads
// them, and what it returns must depend on the file alone.
//
// parse is not called, and nothing is indexed, when the file is as it was
// when its sessions were last indexed from it and the store holds them as it
// held them then; see store_files.go. The result then counts the sessions
// as found.
//
// Remembering files is a saving and no part of indexing them: when the store
// cannot say what it remembers, the file is read, and when it cannot record
// what was read, the file is read again next time.
func (idx *Indexer) IndexFile(ctx context.Context, agent AgentType, path string, parse func() ([]*Session, error)) (*IndexResult, error) {
	start := time.Now()
	before, statErr := os.Stat(path)
	known := statErr == nil && idx.reader != ""
	if known && !idx.force {
		file, err := idx.store.indexedFile(ctx, agent, path)
		if err == nil && file != nil && file.size == before.Size() && file.modified == before.ModTime().UnixNano() && file.reader == idx.reader {
			if held, err := idx.store.holdsAsIndexed(ctx, file.sessions); err == nil && held {
				return &IndexResult{Agent: agent, SessionsFound: len(file.sessions), Duration: time.Since(start)}, nil
			}
		}
	}

	sessions, err := parse()
	if err != nil {
		return nil, err
	}
	result, hashes := idx.indexSessions(ctx, sessions)
	if idx.afterFileIndexed != nil {
		idx.afterFileIndexed()
	}
	if !known || len(result.Errors) != 0 {
		return result, nil
	}
	// What was read is the file as it was before only if the file did not
	// change meanwhile.
	after, err := os.Stat(path)
	if err != nil || after.Size() != before.Size() || !after.ModTime().Equal(before.ModTime()) || time.Since(after.ModTime()) < fileSettled {
		return result, nil
	}
	file := &indexedFile{size: before.Size(), modified: before.ModTime().UnixNano(), reader: idx.reader, sessions: make([]indexedSession, 0, len(sessions))}
	for _, session := range sessions {
		// The store holds the session as it was indexed unless another
		// writer changed it since: a watcher and a pass may index the
		// same session at the same time.
		held, missing, err := idx.store.heldSession(ctx, session.ID, true)
		if hash, ok := hashes[session.ID]; err != nil || !ok || held.Hash != hash || missing != 0 {
			return result, nil
		}
		file.sessions = append(file.sessions, held)
	}
	_ = idx.store.rememberFile(ctx, agent, path, file)
	return result, nil
}

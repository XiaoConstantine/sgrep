package conv

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

// A test's session file holds a turn a line: session, prompt, answer.
func readSessionFile(path string) ([]*Session, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	started := time.Date(2026, 7, 1, 9, 0, 0, 0, time.UTC)
	byID := map[string]*Session{}
	var sessions []*Session
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		fields := strings.Split(line, "|")
		if len(fields) != 3 {
			continue
		}
		session := byID[fields[0]]
		if session == nil {
			session = &Session{ID: fields[0], Agent: AgentClaudeCode, SourcePath: path, ProjectPath: "/repo", ProjectName: "repo", StartedAt: started}
			byID[session.ID] = session
			sessions = append(sessions, session)
		}
		index := len(session.Turns)
		session.Turns = append(session.Turns, Turn{Index: index, UserContent: fields[1], AssistContent: fields[2], Timestamp: started.Add(time.Duration(index) * time.Minute)})
		session.EndedAt = started.Add(time.Duration(index) * time.Minute)
	}
	return sessions, nil
}

// fileIndexing indexes session files into a store and counts how often it
// reads them.
type fileIndexing struct {
	t       *testing.T
	store   *Store
	indexer *Indexer
	plain   bool // read every file and index its sessions, as before files were remembered
	reads   int
	clock   time.Time
}

func newFileIndexing(t *testing.T, embedder DocumentEmbedder, plain bool) *fileIndexing {
	t.Helper()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return &fileIndexing{
		t:       t,
		store:   store,
		indexer: NewIndexer(IndexerConfig{Store: store, Embedder: embedder}),
		plain:   plain,
		clock:   time.Date(2026, 7, 2, 0, 0, 0, 0, time.UTC),
	}
}

// write gives the file its content and a time of change long past, later than
// any before.
func (f *fileIndexing) write(path, content string) {
	f.t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		f.t.Fatal(err)
	}
	f.touch(path)
}

func (f *fileIndexing) touch(path string) {
	f.t.Helper()
	f.clock = f.clock.Add(time.Second)
	if err := os.Chtimes(path, f.clock, f.clock); err != nil {
		f.t.Fatal(err)
	}
}

// pass indexes the file as an indexing pass does and reports whether it
// read the file.
func (f *fileIndexing) pass(indexer *Indexer, path string) (*IndexResult, bool) {
	f.t.Helper()
	before := f.reads
	parse := func() ([]*Session, error) {
		f.reads++
		return readSessionFile(path)
	}
	var result *IndexResult
	var err error
	if f.plain {
		var sessions []*Session
		if sessions, err = parse(); err == nil {
			result, err = indexer.IndexSessions(context.Background(), sessions)
		}
	} else {
		result, err = indexer.IndexFile(context.Background(), AgentClaudeCode, path, parse)
	}
	if err != nil || len(result.Errors) != 0 {
		f.t.Fatalf("index %s: %+v, %v", filepath.Base(path), result, err)
	}
	return result, f.reads != before
}

func (f *fileIndexing) exec(statement string, args ...any) {
	f.t.Helper()
	if _, err := f.store.db.ExecContext(context.Background(), statement, args...); err != nil {
		f.t.Fatal(err)
	}
}

// drop removes a session and all that is stored of it.
func (f *fileIndexing) drop(sessionID string) {
	f.t.Helper()
	f.exec(`DELETE FROM conv_turn_embeddings WHERE turn_id >= ? AND turn_id < ?`, sessionID+":", sessionID+";")
	f.exec(`DELETE FROM conv_turns WHERE session_id = ?`, sessionID)
	f.exec(`DELETE FROM conv_sessions WHERE id = ?`, sessionID)
}

func TestIndexerReadsAFileAgainOnlyWhenItChanged(t *testing.T) {
	f := newFileIndexing(t, &contentEmbedder{}, false)
	path := filepath.Join(t.TempDir(), "sessions.txt")
	content := "a|how do we deploy|with the release script\nb|where is the cache|in the store package\n"
	f.write(path, content)

	step := func(name string, wantRead bool, found, indexed int) {
		t.Helper()
		result, read := f.pass(f.indexer, path)
		if read != wantRead || result.SessionsFound != found || result.SessionsIndexed != indexed || result.Agent != AgentClaudeCode {
			t.Fatalf("%s: read=%v, found %d and indexed %d sessions of %s; want read=%v, %d and %d",
				name, read, result.SessionsFound, result.SessionsIndexed, result.Agent, wantRead, found, indexed)
		}
	}
	step("a new file", true, 2, 2)
	step("the file as it was", false, 2, 0)
	step("the file as it was, again", false, 2, 0)

	content += "a|and rollback|with the same script\n"
	f.write(path, content)
	step("a file that grew", true, 2, 1)
	step("the grown file as it was", false, 2, 0)

	f.touch(path)
	step("a file of the same size changed at another time", true, 2, 0)
	step("that file as it was", false, 2, 0)

	stat, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	content += "b|and who fills it|the indexer\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, stat.ModTime(), stat.ModTime()); err != nil {
		t.Fatal(err)
	}
	step("a file of another size changed at the same time", true, 2, 1)
	step("that file as it was", false, 2, 0)

	// What the store holds is what reading the file each time leaves.
	session, err := f.store.GetSession(context.Background(), "b")
	if err != nil || len(session.Turns) != 2 || session.Turns[1].AssistContent != "the indexer" {
		t.Fatalf("session b is stored as %+v, %v", session, err)
	}

	// A file that holds no session is a file that need not be read again.
	empty := filepath.Join(t.TempDir(), "empty.txt")
	f.write(empty, "nothing that is a turn\n")
	for i, wantRead := range []bool{true, false} {
		if result, read := f.pass(f.indexer, empty); read != wantRead || result.SessionsFound != 0 {
			t.Fatalf("pass %d over a file without sessions: read=%v, found %d", i, read, result.SessionsFound)
		}
	}
	// A file of another agent at the same path is another file.
	read := false
	if _, err := f.indexer.IndexFile(context.Background(), AgentCodexCLI, empty, func() ([]*Session, error) {
		read = true
		return nil, nil
	}); err != nil || !read {
		t.Fatalf("the file was not read for another agent: %v", err)
	}
}

// A file is remembered as it was only when it is sure to be found changed
// once it changes, and only when all of it was indexed.
func TestIndexerRemembersNoFileItCannotVouchFor(t *testing.T) {
	ctx := context.Background()
	embedder := &contentEmbedder{}
	f := newFileIndexing(t, embedder, false)
	dir := t.TempDir()
	content := "a|how do we deploy|with the release script\n"
	expectRead := func(name, path string, indexer *Indexer, want bool) {
		t.Helper()
		if _, read := f.pass(indexer, path); read != want {
			t.Fatalf("%s: read=%v, want %v", name, read, want)
		}
	}

	// A file that changed a moment ago may change again within the same
	// tick of its clock.
	young := filepath.Join(dir, "young.txt")
	if err := os.WriteFile(young, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	expectRead("a file just written", young, f.indexer, true)
	expectRead("a file just written, again", young, f.indexer, true)
	long := time.Now().Add(-time.Hour)
	if err := os.Chtimes(young, long, long); err != nil {
		t.Fatal(err)
	}
	expectRead("the file, left alone since", young, f.indexer, true)
	expectRead("the file as it was", young, f.indexer, false)
	barely := time.Now().Add(-fileSettled / 2)
	if err := os.Chtimes(young, barely, barely); err != nil {
		t.Fatal(err)
	}
	expectRead("a file changed less than the settling time ago", young, f.indexer, true)
	expectRead("that file again", young, f.indexer, true)

	// A file that changed while it was read is not the file that was read.
	moving := filepath.Join(dir, "moving.txt")
	f.write(moving, content)
	if _, err := f.indexer.IndexFile(ctx, AgentClaudeCode, moving, func() ([]*Session, error) {
		sessions, err := readSessionFile(moving)
		f.write(moving, content+"a|and rollback|with the same script\n")
		return sessions, err
	}); err != nil {
		t.Fatal(err)
	}
	expectRead("a file that changed while it was read", moving, f.indexer, true)
	if session, err := f.store.GetSession(ctx, "a"); err != nil || len(session.Turns) != 2 {
		t.Fatalf("the session is stored as %+v, %v", session, err)
	}
	expectRead("that file as it was", moving, f.indexer, false)

	// Nor is it when it looks afterwards as it looked before.
	for _, test := range []struct {
		name   string
		during func(path string, was os.FileInfo) // changes the file while it is read
	}{
		{name: "a file that was of another size while it was read", during: func(path string, was os.FileInfo) {
			if err := os.WriteFile(path, []byte(content+"a|and rollback|with the same script\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.Chtimes(path, was.ModTime(), was.ModTime()); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "a file that was of another time while it was read", during: func(path string, _ os.FileInfo) {
			f.touch(path)
		}},
	} {
		path := filepath.Join(dir, "as-before.txt")
		f.write(path, content)
		was, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.indexer.IndexFile(ctx, AgentClaudeCode, path, func() ([]*Session, error) {
			sessions, err := readSessionFile(path)
			test.during(path, was)
			return sessions, err
		}); err != nil {
			t.Fatal(err)
		}
		// As long and as old as it was, and saying something else.
		other := strings.Replace(content, "release", "publish", 1)
		if err := os.WriteFile(path, []byte(other), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(path, was.ModTime(), was.ModTime()); err != nil {
			t.Fatal(err)
		}
		if now, err := os.Stat(path); err != nil || now.Size() != was.Size() || !now.ModTime().Equal(was.ModTime()) {
			t.Fatalf("%s: the file is not as it was: %v", test.name, err)
		}
		expectRead(test.name, path, f.indexer, true)
		if session, err := f.store.GetSession(ctx, "a"); err != nil || session.Turns[0].AssistContent != "with the publish script" {
			t.Fatalf("%s: the session is stored as %+v, %v", test.name, session, err)
		}
	}

	// Nor a file that went while it was read.
	gone := filepath.Join(dir, "gone.txt")
	f.write(gone, content)
	if result, err := f.indexer.IndexFile(ctx, AgentClaudeCode, gone, func() ([]*Session, error) {
		sessions, err := readSessionFile(gone)
		if err := os.Remove(gone); err != nil {
			t.Fatal(err)
		}
		return sessions, err
	}); err != nil || result.SessionsFound != 1 {
		t.Fatalf("a file that went while it was read gave %+v, %v", result, err)
	}

	// Nor a file that gave a session twice, of which one was indexed and the
	// other was not: the store holds the one that was.
	twice := filepath.Join(dir, "twice.txt")
	f.write(twice, "d|what came first|this did\n")
	picky := NewIndexer(IndexerConfig{Store: f.store, Embedder: pickyEmbedder{inner: embedder, refused: "unspeakable"}})
	result, err := picky.IndexFile(ctx, AgentClaudeCode, twice, func() ([]*Session, error) {
		sessions, err := readSessionFile(twice)
		if err != nil || len(sessions) != 1 {
			return nil, fmt.Errorf("%d sessions, %v", len(sessions), err)
		}
		later := *sessions[0]
		later.Turns = append(later.Turns[:len(later.Turns):len(later.Turns)], Turn{Index: len(later.Turns), UserContent: "and then", AssistContent: "the unspeakable"})
		return append(sessions, &later), nil
	})
	if err != nil || len(result.Errors) != 1 || result.SessionsIndexed != 1 {
		t.Fatalf("a file that gave a session twice gave %+v, %v", result, err)
	}
	expectRead("a file of which a session was indexed once and once not", twice, f.indexer, true)

	// A writer that leaves the file's sessions alone takes nothing from
	// what the store remembers of the file.
	quiet := filepath.Join(dir, "quiet.txt")
	f.write(quiet, "quiet|who wrote this|the pass\n")
	beside := NewIndexer(IndexerConfig{Store: f.store, Embedder: embedder})
	beside.afterFileIndexed = func() {
		indexSession(t, f.indexer, &Session{ID: "beside", Agent: AgentClaudeCode, ProjectPath: "/repo", StartedAt: time.Date(2026, 7, 1, 9, 0, 0, 0, time.UTC),
			Turns: []Turn{{Index: 0, UserContent: "something else", AssistContent: "entirely"}}})
	}
	expectRead("a file beside whose session another was indexed", quiet, beside, true)
	expectRead("that file at the next pass", quiet, f.indexer, false)

	// Nor a file whose sessions another writer changed before it could be
	// remembered: the store then holds what that writer stored.
	for _, test := range []struct {
		name    string
		between func()
	}{
		{name: "a session that another writer indexed meanwhile", between: func() {
			indexSession(t, f.indexer, &Session{ID: "raced", Agent: AgentClaudeCode, ProjectPath: "/repo", StartedAt: time.Date(2026, 7, 1, 9, 0, 0, 0, time.UTC),
				Turns: []Turn{{Index: 0, UserContent: "something else", AssistContent: "entirely"}}})
		}},
		{name: "a session that lost an embedding meanwhile", between: func() {
			f.exec(`DELETE FROM conv_turn_embeddings WHERE turn_id = 'raced:0'`)
		}},
	} {
		path := filepath.Join(dir, "raced.txt")
		f.write(path, "raced|who wrote this|the pass\n")
		racing := NewIndexer(IndexerConfig{Store: f.store, Embedder: embedder})
		racing.afterFileIndexed = test.between
		expectRead(test.name, path, racing, true)
		expectRead(test.name+", at the next pass", path, f.indexer, true)
		if session, err := f.store.GetSession(ctx, "raced"); err != nil || session.Turns[0].AssistContent != "the pass" {
			t.Fatalf("%s: the session is stored as %+v, %v", test.name, session, err)
		}
		if missing, err := f.store.MissingEmbeddingsCountForSession(ctx, "raced"); err != nil || missing != 0 {
			t.Fatalf("%s: %d turns are left without an embedding, %v", test.name, missing, err)
		}
		expectRead(test.name+", once it is as the file has it", path, f.indexer, false)
	}

	// A file that could not be read, or not be indexed whole.
	failing := filepath.Join(dir, "failing.txt")
	f.write(failing, "c|what failed|the model\n")
	unreadable := errors.New("unreadable")
	if _, err := f.indexer.IndexFile(ctx, AgentClaudeCode, failing, func() ([]*Session, error) { return nil, unreadable }); !errors.Is(err, unreadable) {
		t.Fatalf("a file that could not be read gave %v", err)
	}
	expectRead("a file that could not be read", failing, f.indexer, true)
	f.write(failing, "c|what failed|the model\nc|and then|it came back\n")
	broken := NewIndexer(IndexerConfig{Store: f.store, Embedder: failingEmbedder{}})
	result, err = broken.IndexFile(ctx, AgentClaudeCode, failing, func() ([]*Session, error) { return readSessionFile(failing) })
	if err != nil || len(result.Errors) != 1 {
		t.Fatalf("indexing without a model gave %+v, %v", result, err)
	}
	// Nothing is recorded of the file as it is now.
	if now, err := os.Stat(failing); err != nil {
		t.Fatal(err)
	} else if file, err := f.store.indexedFile(ctx, AgentClaudeCode, failing); err != nil || (file != nil && file.size == now.Size()) {
		t.Fatalf("the store remembers a file whose session it did not index: %+v, %v", file, err)
	}
	expectRead("a file whose session was not indexed", failing, f.indexer, true)
	if session, err := f.store.GetSession(ctx, "c"); err != nil || len(session.Turns) != 2 {
		t.Fatalf("the session is stored as %+v, %v", session, err)
	}
	expectRead("that file as it was", failing, f.indexer, false)

	// A file that is not there is for the reader to report.
	if _, err := f.indexer.IndexFile(ctx, AgentClaudeCode, filepath.Join(dir, "absent.txt"), func() ([]*Session, error) {
		return nil, os.ErrNotExist
	}); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a file that is not there gave %v", err)
	}

	// What one program read of a file says nothing to another, and a
	// program that cannot tell which it is remembers nothing.
	steady := filepath.Join(dir, "steady.txt")
	f.write(steady, "d|which build|this one\n")
	if f.indexer.reader == "" {
		t.Fatal("the indexer does not know which program it is")
	}
	other := NewIndexer(IndexerConfig{Store: f.store, Embedder: embedder})
	other.reader = "another build"
	unknown := NewIndexer(IndexerConfig{Store: f.store, Embedder: embedder})
	unknown.reader = ""
	expectRead("a new file", steady, f.indexer, true)
	expectRead("the file as it was", steady, f.indexer, false)
	expectRead("the file, to a program that cannot tell which it is", steady, unknown, true)
	expectRead("the file as it was", steady, f.indexer, false)
	expectRead("the file, to another program", steady, other, true)
	expectRead("the file, to that program again", steady, other, false)
	expectRead("the file, to the first program", steady, f.indexer, true)
	expectRead("the file, to a program that cannot tell which it is", steady, unknown, true)

	// With force, every file is read, and remembered as any other.
	forced := NewIndexer(IndexerConfig{Store: f.store, Embedder: embedder, Force: true})
	expectRead("the file as it was", steady, f.indexer, false)
	expectRead("the file, forced", steady, forced, true)
	expectRead("the file as it was", steady, f.indexer, false)
	f.write(steady, "d|which build|this one\nd|and now|still this one\n")
	expectRead("a changed file, forced", steady, forced, true)
	expectRead("the file as it was", steady, f.indexer, false)
}

// An indexing pass that finds nothing new is a pass of looking: it reads no
// file and writes nothing, neither to the store nor to the files made from it.
func TestPassOverNothingNewWritesNothing(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "conv.db")
	path := filepath.Join(t.TempDir(), "sessions.txt")
	written := time.Date(2026, 7, 2, 0, 0, 0, 0, time.UTC)
	if err := os.WriteFile(path, []byte("a|how do we deploy|with the release script\nb|where is the cache|in the store package\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, written, written); err != nil {
		t.Fatal(err)
	}
	// A pass is a program's run: it opens the store and closes it.
	pass := func() (read bool, changes int, derived string) {
		t.Helper()
		store, err := NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = store.Close() }()
		count := func() (n int) {
			t.Helper()
			if err := store.db.QueryRowContext(ctx, `SELECT total_changes()`).Scan(&n); err != nil {
				t.Fatal(err)
			}
			return n
		}
		before := count()
		indexer := NewIndexer(IndexerConfig{Store: store, Embedder: &contentEmbedder{}})
		result, err := indexer.IndexFile(ctx, AgentClaudeCode, path, func() ([]*Session, error) {
			read = true
			return readSessionFile(path)
		})
		if err != nil || len(result.Errors) != 0 || result.SessionsFound != 2 {
			t.Fatalf("index: %+v, %v", result, err)
		}
		if _, err := indexer.RebuildTQVectorStore(ctx); err != nil {
			t.Fatal(err)
		}
		if turns, err := indexer.RefreshRecallIndex(ctx); err != nil || turns != 2 {
			t.Fatalf("recall index of %d turns, %v", turns, err)
		}
		changes = count() - before
		entries, err := os.ReadDir(filepath.Dir(dbPath))
		if err != nil {
			t.Fatal(err)
		}
		for _, entry := range entries {
			if name := entry.Name(); strings.HasPrefix(name, "recall_index.") || strings.HasSuffix(name, ".tqmse") {
				info, err := entry.Info()
				if err != nil {
					t.Fatal(err)
				}
				derived += fmt.Sprintf("%s %d %d\n", name, info.Size(), info.ModTime().UnixNano())
			}
		}
		return read, changes, derived
	}
	read, changes, first := pass()
	if !read || changes == 0 || strings.Count(first, "\n") < 3 {
		t.Fatalf("the first pass: read=%v, %d changes to the store, files\n%s", read, changes, first)
	}
	for i := 0; i < 3; i++ {
		read, changes, now := pass()
		if read || changes != 0 {
			t.Errorf("pass %d over nothing new: read=%v, %d changes to the store", i, read, changes)
		}
		if now != first {
			t.Errorf("pass %d over nothing new left the files\n%s\nfrom\n%s", i, now, first)
		}
	}
}

// What the store remembers of a file is trusted only as far as it says what
// the store must hold.
func TestIndexerReadsAFileWhoseRecordSaysTooLittle(t *testing.T) {
	for _, test := range []struct {
		name   string
		damage string
		hashes string // what becomes of the sessions' content hashes
	}{
		{name: "a record that is not a list of sessions", damage: `UPDATE conv_files SET sessions = CAST('{"id":"a"}' AS BLOB)`},
		{name: "a record that cannot be read", damage: `UPDATE conv_files SET sessions = CAST('[{"id":' AS BLOB)`},
		{name: "a record of sessions without a content hash, and sessions without one",
			damage: `UPDATE conv_files SET sessions = CAST('[{"id":"a","hash":"","turns":1,"embeddings":1}]' AS BLOB)`,
			hashes: `UPDATE conv_sessions SET metadata = '{}'`},
	} {
		t.Run(test.name, func(t *testing.T) {
			f := newFileIndexing(t, &contentEmbedder{}, false)
			path := filepath.Join(t.TempDir(), "sessions.txt")
			f.write(path, "a|how do we deploy|with the release script\n")
			f.pass(f.indexer, path)
			if _, read := f.pass(f.indexer, path); read {
				t.Fatal("the file was read again though nothing changed")
			}
			f.exec(test.damage)
			if test.hashes != "" {
				f.exec(test.hashes)
			}
			if _, read := f.pass(f.indexer, path); !read {
				t.Fatal("the file was left unread")
			}
			if _, read := f.pass(f.indexer, path); read {
				t.Fatal("the file was read again after its record was made anew")
			}
		})
	}
}

// pickyEmbedder embeds as inner does, and no document that contains refused.
type pickyEmbedder struct {
	inner   DocumentEmbedder
	refused string
}

func (e pickyEmbedder) EmbedDocuments(ctx context.Context, documents []string) ([][]float32, error) {
	for _, document := range documents {
		if strings.Contains(document, e.refused) {
			return nil, errors.New("refused")
		}
	}
	return e.inner.EmbedDocuments(ctx, documents)
}

type failingEmbedder struct{}

func (failingEmbedder) EmbedDocuments(context.Context, []string) ([][]float32, error) {
	return nil, errors.New("no model")
}

// A file that has not changed is read again when the store no longer holds
// its sessions as it held them, and then the store ends up as it does when
// every file is read every time.
func TestIndexerReadsAFileAgainWhenTheStoreHoldsSomethingElse(t *testing.T) {
	ctx := context.Background()
	embedder := &contentEmbedder{}
	content := "a|how do we deploy|with the release script\na|and rollback|with the same script\nb|where is the cache|in the store package\n"
	for _, test := range []struct {
		name   string
		change func(f *fileIndexing, dir string)
		heals  bool // indexing brings back what the change took
		stays  bool // the file is read again each time, for indexing leaves the store as the change made it
	}{
		{name: "nothing", change: func(*fileIndexing, string) {}},
		{name: "a session removed", heals: true, change: func(f *fileIndexing, _ string) { f.drop("a") }},
		{name: "a session indexed from another file", heals: true, change: func(f *fileIndexing, dir string) {
			other := filepath.Join(dir, "other.txt")
			f.write(other, "a|something else|entirely\n")
			sessions, err := readSessionFile(other)
			if err != nil {
				t.Fatal(err)
			}
			if result, err := f.indexer.IndexSessions(ctx, sessions); err != nil || len(result.Errors) != 0 {
				t.Fatal(result, err)
			}
		}},
		{name: "an embedding removed", heals: true, change: func(f *fileIndexing, _ string) {
			f.exec(`DELETE FROM conv_turn_embeddings WHERE turn_id = 'a:1'`)
		}},
		{name: "every embedding removed", heals: true, change: func(f *fileIndexing, _ string) {
			f.exec(`DELETE FROM conv_turn_embeddings`)
		}},
		{name: "an embedding added to a session", change: func(f *fileIndexing, _ string) {
			f.exec(`INSERT INTO conv_turn_embeddings (turn_id, embedding) SELECT 'b:0:1', embedding FROM conv_turn_embeddings WHERE turn_id = 'b:0'`)
		}},
		{name: "a turn removed", change: func(f *fileIndexing, _ string) {
			f.exec(`DELETE FROM conv_turns WHERE id = 'a:1'`)
		}},
		{name: "a session's content hash gone", heals: true, change: func(f *fileIndexing, _ string) {
			f.exec(`UPDATE conv_sessions SET metadata = '{}' WHERE id = 'b'`)
		}},
		{name: "a session's content hash changed", heals: true, change: func(f *fileIndexing, _ string) {
			f.exec(`UPDATE conv_sessions SET metadata = '{"content_hash":"0000"}' WHERE id = 'b'`)
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			remembering, reading := newFileIndexing(t, embedder, false), newFileIndexing(t, embedder, true)
			dir := t.TempDir()
			path := filepath.Join(dir, "sessions.txt")
			for _, f := range []*fileIndexing{remembering, reading} {
				f.write(path, content)
				f.pass(f.indexer, path)
			}
			if _, read := remembering.pass(remembering.indexer, path); read {
				t.Fatal("the file was read again though nothing changed")
			}
			untouched := readStoredState(t, reading.store, "a", "b")
			for _, f := range []*fileIndexing{remembering, reading} {
				test.change(f, dir)
			}
			changed := test.name != "nothing"
			if _, read := remembering.pass(remembering.indexer, path); read != changed {
				t.Fatalf("read=%v after the store changed=%v", read, changed)
			}
			reading.pass(reading.indexer, path)
			got, want := readStoredState(t, remembering.store, "a", "b"), readStoredState(t, reading.store, "a", "b")
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("the store holds\n%+v\nreading the file each time leaves\n%+v", got, want)
			}
			if healed := reflect.DeepEqual(want, untouched); healed != (test.heals || !changed) {
				t.Fatalf("indexing healed the store: %v", healed)
			}
			// What the store holds now is what the file was indexed to.
			if _, read := remembering.pass(remembering.indexer, path); read {
				t.Fatal("the file was read a second time after the store changed")
			}
		})
	}
}

// Indexing files that are read only when they or the store changed must
// leave the store as reading every file every time leaves it, whatever is
// done to the files and to the store in between.
func TestRememberingFilesStoresWhatReadingThemEachTimeStores(t *testing.T) {
	ctx := context.Background()
	embedder := &contentEmbedder{}
	remembering, reading := newFileIndexing(t, embedder, false), newFileIndexing(t, embedder, true)
	sides := []*fileIndexing{remembering, reading}
	rng := rand.New(rand.NewSource(31))
	dir := t.TempDir()
	words := strings.Fields("deploy release rollback migration schema index cache token budget parser")
	sentence := func() string {
		parts := make([]string, 1+rng.Intn(4))
		for i := range parts {
			parts[i] = words[rng.Intn(len(words))]
		}
		return strings.Join(parts, " ")
	}
	// Each file holds the turns of its own sessions, but for one session
	// that two files hold.
	const files = 6
	paths := make([]string, files)
	contents := make([]string, files)
	line := func(file int) string {
		session := "s" + strconv.Itoa(file) + "-" + strconv.Itoa(rng.Intn(2))
		if file < 2 && rng.Intn(4) == 0 {
			session = "shared"
		}
		return session + "|" + sentence() + "|" + sentence() + "\n"
	}
	write := func(file int) {
		for _, side := range sides {
			side.write(paths[file], contents[file])
		}
	}
	for file := range paths {
		paths[file] = filepath.Join(dir, "file"+strconv.Itoa(file)+".txt")
		for i := 2 + rng.Intn(3); i > 0; i-- {
			contents[file] += line(file)
		}
		write(file)
	}
	sessionIDs := func() []string {
		seen := map[string]bool{}
		for _, content := range contents {
			for _, row := range strings.Split(strings.TrimSpace(content), "\n") {
				seen[strings.SplitN(row, "|", 2)[0]] = true
			}
		}
		ids := make([]string, 0, len(seen))
		for id := range seen {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		return ids
	}
	stored := func(side *fileIndexing) []string {
		rows, err := side.store.db.QueryContext(ctx, `SELECT id FROM conv_sessions ORDER BY id`)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = rows.Close() }()
		var ids []string
		for rows.Next() {
			var id string
			if err := rows.Scan(&id); err != nil {
				t.Fatal(err)
			}
			ids = append(ids, id)
		}
		return ids
	}

	ops := map[string]int{}
	var skipped, read int
	for round := 0; round < 120; round++ {
		file := rng.Intn(files)
		op := []string{"nothing", "nothing", "grow", "grow", "rewrite", "touch", "drop session", "drop embedding", "drop embeddings", "forced"}[rng.Intn(10)]
		ops[op]++
		indexers := func(side *fileIndexing) *Indexer { return side.indexer }
		switch op {
		case "grow":
			contents[file] += line(file)
			write(file)
		case "rewrite":
			contents[file] = ""
			for i := 1 + rng.Intn(4); i > 0; i-- {
				contents[file] += line(file)
			}
			write(file)
		case "touch":
			write(file)
		case "drop session":
			ids := sessionIDs()
			id := ids[rng.Intn(len(ids))]
			for _, side := range sides {
				side.drop(id)
			}
		case "drop embedding":
			ids := sessionIDs()
			id := ids[rng.Intn(len(ids))] + ":0"
			for _, side := range sides {
				side.exec(`DELETE FROM conv_turn_embeddings WHERE turn_id = ?`, id)
			}
		case "drop embeddings":
			for _, side := range sides {
				side.exec(`DELETE FROM conv_turn_embeddings`)
			}
		case "forced":
			indexers = func(side *fileIndexing) *Indexer {
				return NewIndexer(IndexerConfig{Store: side.store, Embedder: embedder, Force: true})
			}
		}
		for file := range paths {
			for _, side := range sides {
				_, wasRead := side.pass(indexers(side), paths[file])
				if side == remembering {
					if wasRead {
						read++
					} else {
						skipped++
					}
				}
			}
		}
		ids := stored(reading)
		if got := stored(remembering); !reflect.DeepEqual(got, ids) {
			t.Fatalf("round %d (%s): the store holds sessions %v, reading each file each time leaves %v", round, op, got, ids)
		}
		got, want := readStoredState(t, remembering.store, ids...), readStoredState(t, reading.store, ids...)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("round %d (%s): the store holds\n%+v\nreading each file each time leaves\n%+v", round, op, got, want)
		}
	}
	for _, op := range []string{"nothing", "grow", "rewrite", "touch", "drop session", "drop embedding", "drop embeddings", "forced"} {
		if ops[op] < 5 {
			t.Errorf("the run did %q %d times, too few to tell", op, ops[op])
		}
	}
	// The session that two files hold is indexed from each in turn, as it
	// is when both are read, so those files are read each time; most others
	// are not.
	if skipped < 250 || read < 100 {
		t.Errorf("%d files were left unread and %d read, too few of either to tell", skipped, read)
	}
	if reading.reads != 120*files {
		t.Errorf("the other side read %d files, want every file every time", reading.reads)
	}
	t.Log(fmt.Sprint("unread ", skipped, ", read ", read, ", ops ", ops))
}

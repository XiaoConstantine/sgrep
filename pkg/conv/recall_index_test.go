package conv

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// recallTestStore returns a store that holds sessions and whose recall index
// is current.
func recallTestStore(t *testing.T, sessions ...*Session) *Store {
	t.Helper()
	store, err := NewStore(StoreConfig{DBPath: filepath.Join(t.TempDir(), "conv.db"), Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	for _, session := range sessions {
		if err := store.StoreSession(context.Background(), session); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := store.RefreshRecallIndex(context.Background()); err != nil {
		t.Fatal(err)
	}
	return store
}

func recallTestSession(id, project string, turns ...Turn) *Session {
	for i := range turns {
		turns[i].Index = i
	}
	return &Session{
		ID: id, Agent: AgentClaudeCode, SourcePath: "/source/" + id, ProjectPath: project, ProjectName: "project",
		StartedAt: time.Date(2026, 7, 23, 12, 0, 0, 0, time.UTC), Turns: turns,
	}
}

func TestRecallRanksATurnByItsExchangeWithoutAModel(t *testing.T) {
	project, other := t.TempDir(), t.TempDir()
	// Agent sessions: a prompt names the subject, and later messages without
	// a prompt hold the answer.
	sessions := []*Session{
		recallTestSession("uploader", project,
			Turn{UserContent: "The uploader hammers the storage API after every timeout, find out why.", AssistContent: "Reading the request loop first and then the worker pool that drives it."},
			Turn{AssistContent: "Every worker waits the same fixed delay, so after a timeout they all fire together."},
			Turn{AssistContent: "Switched the delay to exponential backoff with jitter and capped it at thirty seconds."},
		),
		// Each of these two sessions matches one word of the question as
		// well as the session above does, but not both in one exchange.
		recallTestSession("downloader", project,
			Turn{UserContent: "The downloader stalls on large files whenever the mirror is slow, find out why.", AssistContent: "Reading the range request code first and then the mirror selection logic."},
			Turn{AssistContent: "The mirror list is never refreshed, so a slow mirror stays selected for every file."},
			Turn{AssistContent: "Added exponential backoff between range requests and refresh the mirror list every hour."},
		),
		recallTestSession("logo", project,
			Turn{UserContent: "The uploader page shows the old logo after the redesign, please replace it everywhere.", AssistContent: "Searching the templates and the static assets for the old logo file."},
			Turn{AssistContent: "The old logo is referenced from two templates and one stylesheet in the theme."},
			Turn{AssistContent: "Replaced the logo in both templates and the stylesheet, and removed the old file."},
		),
		// The same words in another project must never be recalled.
		recallTestSession("elsewhere", other,
			Turn{UserContent: "uploader backoff", AssistContent: "uploader backoff uploader backoff"},
		),
	}
	for i := 0; i < 12; i++ {
		sessions = append(sessions, recallTestSession(fmt.Sprintf("filler-%02d", i), project,
			Turn{UserContent: fmt.Sprintf("Refactor module %d so the parser no longer depends on the printer package.", i), AssistContent: "Listing the call sites of the printer inside the parser before moving anything."},
			Turn{AssistContent: "Moved the shared token types into their own package that both sides import."},
			Turn{AssistContent: "The parser builds without the printer now, and every existing test still passes."},
		))
	}
	store := recallTestStore(t, sessions...)
	// No embedder: any path that needs a model fails.
	service := NewRecallService(store, NewSearcher(store, nil), nil)

	response, err := service.Recall(context.Background(), "What did we do about the uploader backoff?", RecallOptions{CurrentDir: project})
	if err != nil {
		t.Fatal(err)
	}
	if response.RetrievalMode != "contextual" {
		t.Fatalf("retrieval mode = %q, warnings %+v", response.RetrievalMode, response.Warnings)
	}
	best := map[int]string{} // match rank -> session
	shown := map[string]bool{}
	for _, session := range response.Sessions {
		if session.SessionID == "elsewhere" {
			t.Fatalf("recalled a session of another project")
		}
		for _, evidence := range session.Evidence {
			if evidence.MatchRank > 0 {
				best[evidence.MatchRank] = session.SessionID
			}
			if session.SessionID == "uploader" {
				shown[evidence.Assistant] = true
			}
		}
	}
	if best[1] != "uploader" || !shown["Switched the delay to exponential backoff with jitter and capped it at thirty seconds."] {
		t.Fatalf("matches by rank are in sessions %v and the uploader session shows %v; want its exchange first, with the closing message", best, shown)
	}
	// One match per exchange: the other turns of the exchange are not matches.
	if best[2] == "uploader" {
		t.Fatalf("the uploader exchange supplied two matches: %v", best)
	}
}

func TestRecallIgnoresARecallIndexThatIsBehindOrDamaged(t *testing.T) {
	ctx := context.Background()
	project := t.TempDir()
	store := recallTestStore(t, recallTestSession("first", project,
		Turn{UserContent: "Where do the fixtures live?", AssistContent: "Under testdata."},
	))
	service := NewRecallService(store, NewSearcher(store, nil), nil)
	recall := func(query string) *RecallResponse {
		t.Helper()
		response, err := service.Recall(ctx, query, RecallOptions{CurrentDir: project})
		if err != nil {
			t.Fatal(err)
		}
		return response
	}
	if response := recall("fixtures"); response.RetrievalMode != "contextual" || len(response.Sessions) != 1 {
		t.Fatalf("current index: mode %q, %d sessions", response.RetrievalMode, len(response.Sessions))
	}

	// A session stored after the index was built: the index no longer
	// describes the store, so recall must not rank with it.
	if err := store.StoreSession(ctx, recallTestSession("second", project,
		Turn{UserContent: "Did the zebra migration finish?", AssistContent: "Yes, all tables moved."},
	)); err != nil {
		t.Fatal(err)
	}
	if _, err := store.RecallSearch(ctx, "zebra migration", nil, []string{project}, 8); !errors.Is(err, ErrRecallIndexUnavailable) {
		t.Fatalf("search with an index behind the store: %v", err)
	}
	if response := recall("zebra migration"); response.RetrievalMode == "contextual" {
		t.Fatalf("recall ranked with an index behind the store")
	}
	if _, err := store.RefreshRecallIndex(ctx); err != nil {
		t.Fatal(err)
	}
	response := recall("zebra migration")
	if response.RetrievalMode != "contextual" || len(response.Sessions) != 1 || response.Sessions[0].SessionID != "second" {
		t.Fatalf("refreshed index: mode %q, sessions %+v", response.RetrievalMode, response.Sessions)
	}

	// A truncated file is rejected when it is opened.
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(store.RecallIndexPath())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(store.RecallIndexPath(), info.Size()/2); err != nil {
		t.Fatal(err)
	}
	reopened, err := OpenStoreReadOnly(store.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reopened.Close() }()
	if _, err := reopened.RecallSearch(ctx, "zebra migration", nil, []string{project}, 8); !errors.Is(err, ErrRecallIndexUnavailable) {
		t.Fatalf("search with a truncated index: %v", err)
	}
}

// Recall reads only the turns it shows. Its reply must be the one it builds
// from whole sessions, whatever the shape of the sessions.
func TestRecallExcerptsGiveTheReplyOfWholeSessions(t *testing.T) {
	ctx := context.Background()
	project := t.TempDir()
	rng := rand.New(rand.NewPCG(7, 11))
	words := strings.Fields("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa")
	text := func(count int) string {
		picked := make([]string, count)
		for i := range picked {
			picked[i] = words[rng.IntN(len(words))]
		}
		return strings.Join(picked, " ")
	}
	var sessions []*Session
	for s := 0; s < 14; s++ {
		session := recallTestSession(fmt.Sprintf("session-%02d", s), project)
		for i, turns := 0, 1+rng.IntN(30); i < turns; i++ {
			// Odd sessions store gaps between turn indexes. Most turns have no
			// prompt, some prompts and messages are blank, a session may start
			// without a prompt or end without a message, and a few turns are
			// long enough to need shortening.
			turn := Turn{Index: i * (1 + s%2)}
			switch rng.IntN(6) {
			case 0, 1:
				turn.UserContent = text(2 + rng.IntN(12))
			case 2:
				turn.UserContent = " \n"
			}
			switch rng.IntN(8) {
			case 0:
				turn.AssistContent = "\t "
			case 1:
			case 2:
				turn.AssistContent = text(1500)
			default:
				turn.AssistContent = text(3 + rng.IntN(40))
			}
			session.Turns = append(session.Turns, turn)
		}
		sessions = append(sessions, session)
	}
	store := recallTestStore(t, sessions...)
	searcher := NewSearcher(store, nil)
	excerpts := NewRecallService(store, searcher, nil)
	whole := &RecallService{turns: searcher, sessions: store, snapshot: store}

	reasons := map[string]int{}
	for query := 0; query < 60; query++ {
		question := text(1 + rng.IntN(3))
		for _, budget := range []int{MinRecallMaxBytes, DefaultRecallMaxBytes} {
			options := RecallOptions{CurrentDir: project, MaxBytes: budget}
			got, err := excerpts.Recall(ctx, question, options)
			if err != nil {
				t.Fatal(err)
			}
			want, err := whole.Recall(ctx, question, options)
			if err != nil {
				t.Fatal(err)
			}
			gotJSON, _ := json.Marshal(got)
			wantJSON, _ := json.Marshal(want)
			if string(gotJSON) != string(wantJSON) {
				t.Fatalf("question %q at %d bytes:\nexcerpts: %s\nwhole:    %s", question, budget, gotJSON, wantJSON)
			}
			if got.RetrievalMode != "contextual" || len(gotJSON)+1 != got.Budget.UsedBytes || got.Budget.UsedBytes > budget {
				t.Fatalf("question %q: mode %q, %d bytes encoded, budget %+v", question, got.RetrievalMode, len(gotJSON)+1, got.Budget)
			}
			for _, session := range got.Sessions {
				for _, evidence := range session.Evidence {
					for _, reason := range evidence.Reasons {
						reasons[reason]++
					}
				}
			}
		}
	}
	for _, reason := range []string{"match", "exchange_start", "exchange_end", "next_prompt", "tail"} {
		if reasons[reason] == 0 {
			t.Errorf("no reply showed evidence for reason %q; the sessions do not exercise it", reason)
		}
	}
}

func TestRecallQueryTerms(t *testing.T) {
	// Stopwords and single letters go, numbers stay, and words are stemmed.
	got := recallQueryTerms("Why did PR #142 drop the session's tails in v2, and was it decided on 2026-07-23?")
	want := []string{"pr", "142", "drop", "session", "tail", "v2", "decid", "2026", "07", "23"}
	if !slices.Equal(got, want) {
		t.Errorf("terms = %q, want %q", got, want)
	}
	// Stems from Martin Porter's reference implementation.
	for word, stem := range map[string]string{
		"caresses": "caress", "ponies": "poni", "agreed": "agre", "plastered": "plaster", "motoring": "motor",
		"hopping": "hop", "filing": "file", "happy": "happi", "relational": "relat", "rational": "ration",
		"vietnamization": "vietnam", "sensibiliti": "sensibl", "electrical": "electr", "replacement": "replac",
		"adoption": "adopt", "effective": "effect", "controll": "control", "generalization": "gener",
		"indexing": "index", "retries": "retri", "is": "is", "sky": "sky",
	} {
		if got := string(porterStem([]byte(word))); got != stem {
			t.Errorf("stem of %q = %q, want %q", word, got, stem)
		}
	}
}

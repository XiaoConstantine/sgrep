package conv

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/rerank"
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

func TestRecallTokens(t *testing.T) {
	for _, test := range []struct {
		text string
		want []string
	}{
		{"Retry-After: 30s, HTTP_429", []string{"retry", "after", "30s", "http", "429"}},
		{"Ação RÁPIDA", []string{"ação", "rápida"}},
		// A combining mark stays with its letter.
		{"cafe\u0301 au lait", []string{"cafe\u0301", "au", "lait"}},
		{"हिन्दी खोज", []string{"हिन्दी", "खोज"}},
		// Text whose words are not the runs between spaces is indexed by
		// overlapping pairs of characters.
		{"数据库迁移", []string{"数据", "据库", "库迁", "迁移"}},
		{"データベース", []string{"デー", "ータ", "タベ", "ベー", "ース"}},
		{"검색 엔진", []string{"검색", "엔진"}},
		// The marks of such a script are characters of it: Thai writes
		// vowels and tones with them.
		{"กินข้าว", []string{"กิ", "ิน", "นข", "ข้", "้า", "าว"}},
		// A mark of no script stays with its character: a decomposed が.
		{"か\u3099く", []string{"かく"}},
		// A character with no neighbor of its kind stands alone, and a run
		// ends where another kind of word starts.
		{"猫", []string{"猫"}},
		{"用Python评估模型v2", []string{"用", "python", "评估", "估模", "模型", "v2"}},
		{"第3章", []string{"第", "3", "章"}},
		{"", nil},
		{"—… ¿?", nil},
	} {
		var got []string
		recallTokens(test.text, nil, func(token []byte) { got = append(got, string(token)) })
		if !slices.Equal(got, test.want) {
			t.Errorf("tokens of %q = %q, want %q", test.text, got, test.want)
		}
	}

	// A question keeps every pair, and drops a character that stands alone
	// as it drops a single letter.
	got := recallQueryTerms("数据库迁移 的 v2 为什么失败")
	want := []string{"数据", "据库", "库迁", "迁移", "v2", "为什", "什么", "么失", "失败"}
	if !slices.Equal(got, want) {
		t.Errorf("terms = %q, want %q", got, want)
	}
}

func TestRecallFindsTextWrittenWithoutSpaces(t *testing.T) {
	project := t.TempDir()
	store := recallTestStore(t,
		recallTestSession("migration", project,
			Turn{UserContent: "帮我检查数据库迁移脚本为什么失败", AssistContent: "先看迁移日志，再看外键约束。"},
			Turn{AssistContent: "迁移脚本在创建索引之前就添加了外键约束，所以失败。"},
		),
		recallTestSession("crawler", project,
			Turn{UserContent: "帮我写一个网页爬虫脚本", AssistContent: "爬虫用异步请求抓取网页，并限制并发数量。"},
		),
		recallTestSession("katakana", project,
			Turn{UserContent: "データベースのマイグレーションが遅い理由を調べて", AssistContent: "インデックスの再構築に時間がかかっています。"},
		),
		recallTestSession("mixed", project,
			Turn{UserContent: "用Python评估模型的召回率", AssistContent: "召回率是命中的问题数除以问题总数。"},
		),
	)
	ctx := context.Background()
	for _, test := range []struct{ query, session string }{
		{"数据库迁移为什么失败", "migration"},
		{"网页爬虫怎么限制并发", "crawler"},
		{"マイグレーションが遅い", "katakana"},
		{"python 召回率怎么评估", "mixed"},
	} {
		results, err := store.RecallSearch(ctx, test.query, nil, []string{project}, 8)
		if err != nil {
			t.Fatal(err)
		}
		if len(results) == 0 || results[0].SessionID != test.session {
			t.Errorf("recall of %q returned %+v first, want session %q", test.query, results, test.session)
		}
	}
	// Two sessions hold 脚本, so a match ranks by how much of the question
	// it holds, not merely by holding some of it.
	results, err := store.RecallSearch(ctx, "迁移脚本 外键约束", nil, []string{project}, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 2 || results[0].SessionID != "migration" || results[1].SessionID != "crawler" || results[0].Score <= results[1].Score {
		t.Errorf("recall returned %+v, want the session that holds both phrases ahead of the one that shares a word", results)
	}
}

func TestRecallReweighsLexicalMatchesByEmbedding(t *testing.T) {
	project := t.TempDir()
	// Three sessions match the question equally well by their words.
	turn := Turn{UserContent: "Why does the nightly export job time out?", AssistContent: "The export job waits on a lock that compaction holds."}
	store := recallTestStore(t,
		recallTestSession("alike", project, turn),
		recallTestSession("unembedded", project, turn),
		recallTestSession("unlike", project, turn),
	)
	ctx := context.Background()
	question := make([]float32, defaultDims)
	question[0] = 1
	orthogonal := make([]float32, defaultDims)
	orthogonal[1] = 1
	if err := store.StoreTurnEmbeddingBatch(ctx, []string{"alike:0", "unlike:0"}, [][]float32{question, orthogonal}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.RefreshRecallIndex(ctx); err != nil {
		t.Fatal(err)
	}

	const query = "nightly export job time out"
	lexical, err := store.RecallSearch(ctx, query, nil, []string{project}, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(lexical) != 3 {
		t.Fatalf("lexical recall returned %d results, want 3", len(lexical))
	}
	scores := make(map[string]float64)
	for _, result := range lexical {
		if result.MatchType != "contextual" {
			t.Errorf("lexical match type = %q, want contextual", result.MatchType)
		}
		scores[result.SessionID] = result.Score
	}

	hybrid, err := store.RecallSearch(ctx, query, question, []string{project}, 8)
	if err != nil {
		t.Fatal(err)
	}
	// A turn without a vector takes the mean similarity of those with one.
	similarity := map[string]float64{"alike": 1, "unembedded": 0.5, "unlike": 0}
	var order []string
	for _, result := range hybrid {
		order = append(order, result.SessionID)
		if result.MatchType != "contextual_hybrid" {
			t.Errorf("match type with an embedding = %q, want contextual_hybrid", result.MatchType)
		}
		want := scores[result.SessionID] * math.Exp(recallSemanticWeight*similarity[result.SessionID])
		if math.Abs(result.Score-want) > 1e-6*want {
			t.Errorf("score of %s = %v, want its lexical score %v times exp(%v * %v) = %v",
				result.SessionID, result.Score, scores[result.SessionID], recallSemanticWeight, similarity[result.SessionID], want)
		}
	}
	if want := []string{"alike", "unembedded", "unlike"}; !slices.Equal(order, want) {
		t.Fatalf("order with an embedding = %q, want %q", order, want)
	}
}

func TestRecallScoresByEmbeddingWithoutLoadingTheSidecar(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "conv.db")
	project := t.TempDir()
	writer, err := NewStore(StoreConfig{DBPath: dbPath, Dims: defaultDims})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	turn := Turn{UserContent: "Why does the nightly export job time out?", AssistContent: "The export job waits on a lock that compaction holds."}
	for _, id := range []string{"alike", "unlike"} {
		if err := writer.StoreSession(ctx, recallTestSession(id, project, turn)); err != nil {
			t.Fatal(err)
		}
	}
	question := make([]float32, defaultDims)
	question[0] = 1
	orthogonal := make([]float32, defaultDims)
	orthogonal[1] = 1
	if err := writer.StoreTurnEmbeddingBatch(ctx, []string{"unlike:0", "alike:0"}, [][]float32{orthogonal, question}); err != nil {
		t.Fatal(err)
	}
	if _, err := writer.RebuildTQVectorStore(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := writer.RefreshRecallIndex(ctx); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}

	reader, err := OpenStoreReadOnly(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reader.Close() }()
	recall := func() {
		t.Helper()
		results, err := reader.RecallSearch(ctx, "nightly export job time out", question, []string{project}, 8)
		if err != nil {
			t.Fatal(err)
		}
		if len(results) != 2 || results[0].SessionID != "alike" || results[0].MatchType != "contextual_hybrid" {
			t.Fatalf("recall with an embedding returned %+v, want the session whose vector is the question's first", results)
		}
	}
	// Scoring a few turns reads their vectors from the database: loading the
	// sidecar would read the vector of every stored turn.
	recall()
	if reader.tq != nil {
		t.Fatal("recall loaded the vector sidecar")
	}
	// Once a vector search has loaded the sidecar, recall scores with it.
	if _, err := reader.VectorSearch(ctx, question, 2, 0); err != nil {
		t.Fatal(err)
	}
	if reader.tq == nil {
		t.Fatal("the vector search did not load the sidecar")
	}
	recall()
}

// rerankerFunc scores the documents it is given, in their order.
type rerankerFunc func(documents []string) []rerank.RerankResult

func (f rerankerFunc) Rerank(_ context.Context, _ string, documents []string) ([]rerank.RerankResult, error) {
	return f(documents), nil
}

// countingSessionReader counts the whole sessions read through it.
type countingSessionReader struct {
	recallSessionReader
	sessions int
}

func (c *countingSessionReader) GetSession(ctx context.Context, id string) (*Session, error) {
	c.sessions++
	return c.recallSessionReader.GetSession(ctx, id)
}

func TestRecallRerankWeighsTheRerankerAgainstTheRecallIndex(t *testing.T) {
	project := t.TempDir()
	store := recallTestStore(t,
		// The answer holds every word of the question, in a turn without a
		// prompt of its own.
		recallTestSession("strong", project,
			Turn{UserContent: "Find out how long the uploader waits between attempts.", AssistContent: "Reading the worker loop first."},
			Turn{AssistContent: "The export job retry delay is configured in export.toml as retry_delay."},
		),
		recallTestSession("weak", project,
			Turn{UserContent: "Where is configuration documented?", AssistContent: "The retry settings are in the operations guide."},
		),
	)
	ctx := context.Background()
	const question = "export job retry delay configured"
	retrieved, err := store.RecallSearch(ctx, question, nil, []string{project}, 60)
	if err != nil {
		t.Fatal(err)
	}
	if len(retrieved) != 2 || retrieved[0].TurnID != "strong:1" || retrieved[1].TurnID != "weak:0" {
		t.Fatalf("retrieved %+v, want strong:1 then weak:0", retrieved)
	}
	// lead is how far retrieval puts the strong match ahead, in the units of
	// a reranker score.
	lead := math.Log(retrieved[0].Score / retrieved[1].Score)

	recall := func(scores func(documents []string) []rerank.RerankResult) (first string, documents []string, sessionsRead int) {
		t.Helper()
		reader := &countingSessionReader{recallSessionReader: store}
		service := &RecallService{
			turns: NewSearcher(store, nil), sessions: reader, excerpts: store, snapshot: store,
			reranker: rerankerFunc(func(given []string) []rerank.RerankResult {
				documents = given
				return scores(given)
			}),
		}
		response, err := service.Recall(ctx, question, RecallOptions{CurrentDir: project})
		if err != nil {
			t.Fatal(err)
		}
		if response.RetrievalMode != "contextual" || len(response.Warnings) != 0 {
			t.Fatalf("mode %q, warnings %+v; want a contextual recall without warnings", response.RetrievalMode, response.Warnings)
		}
		for _, session := range response.Sessions {
			for _, evidence := range session.Evidence {
				if evidence.MatchRank == 1 {
					first = session.SessionID
				}
			}
		}
		return first, documents, reader.sessions
	}
	both := func(strong, weak float64) func([]string) []rerank.RerankResult {
		return func([]string) []rerank.RerankResult {
			return []rerank.RerankResult{{Index: 0, Score: strong}, {Index: 1, Score: weak}}
		}
	}

	// The reranker judges against both turns, and the strong match more so,
	// by more than retrieval's lead. Its doubt counts for a third, so the
	// match retrieval found stays first.
	first, documents, sessionsRead := recall(both(-1.5*lead, -0.01))
	if first != "strong" {
		t.Errorf("first match = %q, want the retrieval order to survive the reranker's doubt", first)
	}
	// The strong match has no prompt of its own: the reranker reads it with
	// the prompt that opened its exchange, which only the recall index's
	// excerpts supplied.
	if len(documents) != 2 || !strings.HasPrefix(documents[0], "Find out how long the uploader waits between attempts.\n") {
		t.Errorf("reranked documents = %q, want the strong match after its exchange's opening prompt", documents)
	}
	if sessionsRead != 0 {
		t.Errorf("recall read %d whole sessions, want none", sessionsRead)
	}

	// The same difference in favor of the weak match counts in full.
	if first, _, _ := recall(both(0.01, 1.5*lead+0.02)); first != "weak" {
		t.Errorf("first match = %q, want the turn the reranker judges relevant", first)
	}
	// Within retrieval's lead, the reranker's preference changes nothing.
	if first, _, _ := recall(both(0.01, 0.5*lead)); first != "strong" {
		t.Errorf("first match = %q, want retrieval's lead to outweigh a smaller preference of the reranker", first)
	}
	// A turn the reranker did not score goes after the turns it scored.
	if first, _, _ := recall(func([]string) []rerank.RerankResult {
		return []rerank.RerankResult{{Index: 1, Score: -5}}
	}); first != "weak" {
		t.Errorf("first match = %q, want the only turn the reranker scored", first)
	}
}

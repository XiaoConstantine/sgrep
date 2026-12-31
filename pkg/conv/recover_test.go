package conv

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/rerank"
)

type fakeRecallRetriever struct {
	results        []SearchResult
	lexicalResults []SearchResult
	semanticErr    error
}

func (f *fakeRecallRetriever) RetrieveTurns(_ context.Context, _ string, opts SearchOptions) ([]SearchResult, error) {
	if opts.ExactMatch {
		return f.lexicalResults, nil
	}
	if f.semanticErr != nil {
		return nil, f.semanticErr
	}
	return f.results, nil
}

type sequenceRecallRetriever struct {
	results [][]SearchResult
	calls   int
}

func (s *sequenceRecallRetriever) RetrieveTurns(context.Context, string, SearchOptions) ([]SearchResult, error) {
	index := s.calls
	if index >= len(s.results) {
		index = len(s.results) - 1
	}
	s.calls++
	return s.results[index], nil
}

type fakeRecallSnapshot struct {
	generations []int64
	calls       int
	refreshed   bool
}

func (f *fakeRecallSnapshot) ConversationGeneration(context.Context) (int64, error) {
	index := f.calls
	if index >= len(f.generations) {
		index = len(f.generations) - 1
	}
	f.calls++
	return f.generations[index], nil
}

func (f *fakeRecallSnapshot) RefreshVectorSnapshot(context.Context) error {
	f.refreshed = true
	return nil
}

type fakeRecallReader struct {
	sessions map[string]*Session
	stats    IndexStats
}

func (f *fakeRecallReader) GetSession(_ context.Context, id string) (*Session, error) {
	session := f.sessions[id]
	if session == nil {
		return nil, errors.New("session not found")
	}
	return session, nil
}

func (f *fakeRecallReader) GetStats(context.Context) (*IndexStats, error) {
	stats := f.stats
	return &stats, nil
}

func TestRecallFramesMatchesWithTheirExchangeAcrossAgents(t *testing.T) {
	now := time.Date(2026, 7, 23, 12, 0, 0, 0, time.UTC)
	base := t.TempDir()
	repo := filepath.Join(base, "sgrep")
	cwd := filepath.Join(repo, "pkg", "conv")
	if err := os.MkdirAll(cwd, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(repo, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	reader := &fakeRecallReader{
		stats: IndexStats{TotalSessions: 4, LastIndexed: now},
		sessions: map[string]*Session{
			"codex-session": {
				ID: "codex-session", Agent: AgentCodexCLI, ProjectPath: repo, ProjectName: "sgrep", StartedAt: now,
				// An agent session: after a prompt, each assistant message is
				// its own turn without a prompt.
				Turns: []Turn{
					{Index: 0, UserContent: "initial request", AssistContent: "initial answer"},
					{Index: 1, UserContent: "how should incremental indexing work?", AssistContent: "checking the indexer"},
					{Index: 2, AssistContent: "the indexer rehashes whole sessions"},
					{Index: 3, AssistContent: "decision: hash each turn"},
					{Index: 4, UserContent: "remaining work", AssistContent: "open item"},
					{Index: 5, UserContent: "tests", AssistContent: "tests passed"},
				},
			},
			"claude-session": {
				ID: "claude-session", Agent: AgentClaudeCode, ProjectPath: filepath.Join(repo, "docs"), ProjectName: "sgrep", StartedAt: now.Add(-time.Hour),
				Turns: []Turn{{Index: 0, UserContent: "indexing", AssistContent: "alternative approach"}},
			},
			// A sibling whose path shares the repository's prefix and a parent
			// directory are both outside the project and must never be recalled.
			"sibling-session": {
				ID: "sibling-session", Agent: AgentPiMono, ProjectPath: repo + "-2", ProjectName: "sgrep-2", StartedAt: now,
				Turns: []Turn{{Index: 0, UserContent: "indexing", AssistContent: "sibling secret"}},
			},
			"parent-session": {
				ID: "parent-session", Agent: AgentCodexCLI, ProjectPath: base, StartedAt: now,
				Turns: []Turn{{Index: 0, UserContent: "indexing", AssistContent: "parent secret"}},
			},
		},
	}
	retriever := &fakeRecallRetriever{results: []SearchResult{
		{TurnID: "sibling-session:0", SessionID: "sibling-session", TurnIndex: 0, UserContent: "indexing", AssistContent: "sibling secret"},
		{TurnID: "parent-session:0", SessionID: "parent-session", TurnIndex: 0, UserContent: "indexing", AssistContent: "parent secret"},
		{TurnID: "codex-session:2", SessionID: "codex-session", TurnIndex: 2, AssistContent: "the indexer rehashes whole sessions"},
		{TurnID: "claude-session:0", SessionID: "claude-session", TurnIndex: 0, UserContent: "indexing", AssistContent: "alternative approach"},
		{TurnID: "codex-session:4", SessionID: "codex-session", TurnIndex: 4, UserContent: "remaining work", AssistContent: "open item"},
	}}
	service := &RecallService{turns: retriever, sessions: reader}

	response, err := service.Recall(context.Background(), "what remains from incremental indexing?", RecallOptions{MaxBytes: 24 * 1024, CurrentDir: cwd})
	if err != nil {
		t.Fatal(err)
	}
	if response.Status != RecallOK {
		t.Fatalf("status = %q, want ok; warnings=%+v", response.Status, response.Warnings)
	}
	if response.CurrentProject != repo {
		t.Fatalf("current project = %q, want repository root %q", response.CurrentProject, repo)
	}
	if len(response.Sessions) != 2 {
		t.Fatalf("sessions = %+v, want the two sessions inside %s", response.Sessions, repo)
	}
	if got := response.Sessions[1].SessionID; got != "claude-session" {
		t.Fatalf("second session = %q, want claude-session from a repository subdirectory", got)
	}
	if response.Sessions[0].SessionID != "codex-session" || response.Sessions[0].Affinity != "current" {
		t.Fatalf("first session = %+v, want current codex session", response.Sessions[0])
	}
	// Turn 2 matched: its exchange opens with turn 1's prompt and closes with
	// turn 3's message, and turn 4's prompt follows. Turn 4 also matched, and
	// turns 4 and 5 are the tail. Turn 0 belongs to no matched exchange.
	want := []struct {
		turn      int
		user      string
		assistant string
		reasons   []string
	}{
		{1, "how should incremental indexing work?", "", []string{"exchange_start"}},
		{2, "", "the indexer rehashes whole sessions", []string{"match"}},
		{3, "", "decision: hash each turn", []string{"exchange_end"}},
		{4, "remaining work", "open item", []string{"match", "next_prompt", "tail"}},
		{5, "tests", "tests passed", []string{"next_prompt", "tail"}},
	}
	evidence := response.Sessions[0].Evidence
	if len(evidence) != len(want) {
		t.Fatalf("codex evidence = %+v, want turns 1-5", evidence)
	}
	for i, w := range want {
		got := evidence[i]
		if got.TurnIndex != w.turn || got.User != w.user || got.Assistant != w.assistant {
			t.Fatalf("evidence %d = turn %d user %q assistant %q, want turn %d user %q assistant %q", i, got.TurnIndex, got.User, got.Assistant, w.turn, w.user, w.assistant)
		}
		for _, reason := range w.reasons {
			if !containsString(got.Reasons, reason) {
				t.Fatalf("turn %d reasons = %v, want %q", got.TurnIndex, got.Reasons, reason)
			}
		}
		if got.Citation == "" || !strings.HasPrefix(got.SourceRef, "conv://codex/") || !got.Untrusted {
			t.Fatalf("invalid evidence provenance: %+v", got)
		}
	}
}

func TestRecallFallsBackToLexicalAndHonorsBudget(t *testing.T) {
	huge := strings.Repeat("λ historical output ", 2000)
	session := &Session{
		ID: "pi-session", Agent: AgentPiMono, ProjectPath: "/repo", StartedAt: time.Now(),
		Turns: []Turn{{Index: 0, UserContent: huge, AssistContent: huge}},
	}
	service := &RecallService{
		turns: &fakeRecallRetriever{
			semanticErr:    errors.New("embedding server unavailable"),
			lexicalResults: []SearchResult{{TurnID: "pi-session:0", SessionID: "pi-session", TurnIndex: 0, UserContent: huge, AssistContent: huge}},
		},
		sessions: &fakeRecallReader{
			stats:    IndexStats{TotalSessions: 1},
			sessions: map[string]*Session{"pi-session": session},
		},
	}

	response, err := service.Recall(context.Background(), "historical output", RecallOptions{MaxBytes: MinRecallMaxBytes, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if response.Status != RecallPartial || response.RetrievalMode != "lexical_fallback" {
		t.Fatalf("unexpected fallback response: status=%s mode=%s", response.Status, response.RetrievalMode)
	}
	data, err := json.Marshal(response)
	if err != nil {
		t.Fatal(err)
	}
	if got := len(data) + 1; got > MinRecallMaxBytes {
		t.Fatalf("serialized response is %d bytes, budget is %d", got, MinRecallMaxBytes)
	}
	if len(response.Sessions) != 1 || len(response.Sessions[0].Evidence) != 1 || !response.Sessions[0].Evidence[0].Truncated {
		t.Fatalf("expected one truncated cited match, got %+v", response.Sessions)
	}
}

func TestRecallEmptyLexicalFallbackIsPartial(t *testing.T) {
	service := &RecallService{
		turns: &fakeRecallRetriever{semanticErr: errors.New("embedding server unavailable")},
		sessions: &fakeRecallReader{
			stats:    IndexStats{TotalSessions: 1},
			sessions: map[string]*Session{},
		},
	}

	response, err := service.Recall(context.Background(), "missing historical topic", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if response.Status != RecallPartial || response.RetrievalMode != "lexical_fallback" || len(response.Sessions) != 0 {
		t.Fatalf("incomplete empty retrieval was reported as definitive: %+v", response)
	}
}

func TestRecallRetriesWhenMatchedTurnWasReplaced(t *testing.T) {
	session := &Session{ID: "session", Agent: AgentCodexCLI, ProjectPath: "/repo", StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "new request", AssistContent: "new answer"}}}
	retriever := &sequenceRecallRetriever{results: [][]SearchResult{
		{{TurnID: "session:0", SessionID: "session", TurnIndex: 0, UserContent: "old request", AssistContent: "old answer"}},
		{{TurnID: "session:0", SessionID: "session", TurnIndex: 0, UserContent: "new request", AssistContent: "new answer"}},
	}}
	service := &RecallService{
		turns:    retriever,
		sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1}, sessions: map[string]*Session{"session": session}},
	}
	response, err := service.Recall(context.Background(), "request", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if retriever.calls != 2 {
		t.Fatalf("retrieval calls = %d, want one retry", retriever.calls)
	}
	if response.Status != RecallOK || len(response.Sessions) != 1 || response.Sessions[0].Evidence[0].User != "new request" {
		t.Fatalf("recall did not use one consistent snapshot: %+v", response)
	}
}

func TestRecallOmitsFirstAttemptWhenConsistencyRetryFails(t *testing.T) {
	session := &Session{ID: "session", Agent: AgentCodexCLI, ProjectPath: "/repo", StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "new request", AssistContent: "new answer"}}}
	stale := SearchResult{TurnID: "session:0", SessionID: "session", TurnIndex: 0, UserContent: "old request", AssistContent: "old answer"}
	retriever := &sequenceRecallRetriever{results: [][]SearchResult{{stale}, {stale}}}
	service := &RecallService{
		turns:    retriever,
		sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1}, sessions: map[string]*Session{"session": session}},
	}
	response, err := service.Recall(context.Background(), "request", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if response.Status != RecallPartial || len(response.Sessions) != 0 {
		t.Fatalf("stale first-attempt evidence leaked after retry failure: %+v", response)
	}
}

func TestRecallRetriesEmptyResultsWhenIndexGenerationChanged(t *testing.T) {
	session := &Session{ID: "session", Agent: AgentPiMono, ProjectPath: "/repo", StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "new topic", AssistContent: "new answer"}}}
	retriever := &sequenceRecallRetriever{results: [][]SearchResult{
		{},
		{{TurnID: "session:0", SessionID: "session", TurnIndex: 0, UserContent: "new topic", AssistContent: "new answer"}},
	}}
	snapshot := &fakeRecallSnapshot{generations: []int64{1, 2, 2, 2}}
	service := &RecallService{
		turns:    retriever,
		sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1}, sessions: map[string]*Session{"session": session}},
		snapshot: snapshot,
	}
	response, err := service.Recall(context.Background(), "new topic", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if response.Status != RecallOK || len(response.Sessions) != 1 || !snapshot.refreshed {
		t.Fatalf("generation retry failed: response=%+v refreshed=%v", response, snapshot.refreshed)
	}
}

func TestRecallEarlyResponsesHonorValidBudget(t *testing.T) {
	service := &RecallService{
		turns:    &fakeRecallRetriever{},
		sessions: &fakeRecallReader{stats: IndexStats{}},
	}
	response, err := service.Recall(context.Background(), strings.Repeat("\x00", 5000), RecallOptions{MaxBytes: MinRecallMaxBytes, CurrentDir: strings.Repeat("/long", 1000)})
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(response)
	if err != nil {
		t.Fatal(err)
	}
	if got := len(data) + 1; got > MinRecallMaxBytes {
		t.Fatalf("early response is %d bytes, budget is %d", got, MinRecallMaxBytes)
	}
	if !response.Budget.Truncated {
		t.Fatal("oversized early response did not report truncation")
	}
}

func TestRecallOversizedSessionMetadataStillHonorsBudget(t *testing.T) {
	id := strings.Repeat("session", 1000)
	project := "/repo/" + strings.Repeat("project/", 1000)
	session := &Session{ID: id, Agent: AgentClaudeCode, ProjectPath: project, StartedAt: time.Now(), Turns: []Turn{{Index: 0, UserContent: "query", AssistContent: "answer"}}}
	service := &RecallService{
		turns:    &fakeRecallRetriever{results: []SearchResult{{TurnID: id + ":0", SessionID: id, TurnIndex: 0, UserContent: "query", AssistContent: "answer"}}},
		sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1}, sessions: map[string]*Session{id: session}},
	}
	response, err := service.Recall(context.Background(), "query", RecallOptions{MaxBytes: MinRecallMaxBytes, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	data, _ := json.Marshal(response)
	if len(data)+1 > MinRecallMaxBytes {
		t.Fatalf("metadata-heavy response is %d bytes, budget is %d", len(data)+1, MinRecallMaxBytes)
	}
	if response.Status != RecallPartial || response.OmittedEvidence == 0 {
		t.Fatalf("metadata omission was not disclosed: %+v", response)
	}
}

func TestRecallIsDeterministic(t *testing.T) {
	now := time.Date(2026, 7, 23, 12, 0, 0, 0, time.UTC)
	session := &Session{ID: "session", Agent: AgentOpenCode, StartedAt: now, Turns: []Turn{{Index: 0, UserContent: "query", AssistContent: "answer"}}}
	service := &RecallService{
		turns:    &fakeRecallRetriever{results: []SearchResult{{TurnID: "session:0", SessionID: "session", TurnIndex: 0, UserContent: "query", AssistContent: "answer"}}},
		sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1, LastIndexed: now}, sessions: map[string]*Session{"session": session}},
	}
	first, err := service.Recall(context.Background(), "query", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	second, err := service.Recall(context.Background(), "query", RecallOptions{MaxBytes: 8192, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	firstJSON, _ := json.Marshal(first)
	secondJSON, _ := json.Marshal(second)
	if string(firstJSON) != string(secondJSON) {
		t.Fatalf("recall is not deterministic:\n%s\n%s", firstJSON, secondJSON)
	}
}

func containsString(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}

type fakeRecallReranker struct {
	documents []string
	scores    map[int]float64
	err       error
}

func (f *fakeRecallReranker) Rerank(_ context.Context, _ string, documents []string) ([]rerank.RerankResult, error) {
	f.documents = documents
	if f.err != nil {
		return nil, f.err
	}
	results := make([]rerank.RerankResult, 0, len(documents))
	for i := range documents {
		results = append(results, rerank.RerankResult{Index: i, Score: f.scores[i]})
	}
	return results, nil
}

func TestRecallRerankOrdersMatchesAndFallsBackOnFailure(t *testing.T) {
	session := &Session{
		ID: "session", Agent: AgentCodexCLI, ProjectPath: "/repo", StartedAt: time.Now(),
		Turns: []Turn{
			{Index: 0, UserContent: "how do indexer retries work?", AssistContent: "looking"},
			{Index: 1, AssistContent: "retries use exponential backoff"},
			{Index: 2, UserContent: "unrelated question", AssistContent: "other answer"},
		},
	}
	retrieved := []SearchResult{
		{TurnID: "session:2", SessionID: "session", TurnIndex: 2, UserContent: "unrelated question", AssistContent: "other answer"},
		{TurnID: "session:1", SessionID: "session", TurnIndex: 1, AssistContent: "retries use exponential backoff"},
	}
	firstMatch := func(response *RecallResponse) int {
		for _, evidence := range response.Sessions[0].Evidence {
			if evidence.MatchRank == 1 {
				return evidence.TurnIndex
			}
		}
		t.Fatalf("no evidence with match rank 1: %+v", response.Sessions)
		return -1
	}
	newService := func(reranker RecallReranker) *RecallService {
		return &RecallService{
			turns:    &fakeRecallRetriever{results: retrieved},
			sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: 1}, sessions: map[string]*Session{"session": session}},
			reranker: reranker,
		}
	}

	reranker := &fakeRecallReranker{scores: map[int]float64{0: 0.1, 1: 0.9}}
	response, err := newService(reranker).Recall(context.Background(), "how are retries spaced?", RecallOptions{CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if got := firstMatch(response); got != 1 {
		t.Fatalf("first match = turn %d, want turn 1 ranked first by the reranker", got)
	}
	if len(reranker.documents) != 2 || !strings.HasPrefix(reranker.documents[1], "how do indexer retries work?") {
		t.Fatalf("reranked documents = %q, want turn 1 scored with its exchange's opening prompt", reranker.documents)
	}

	response, err = newService(&fakeRecallReranker{err: errors.New("server down")}).Recall(context.Background(), "how are retries spaced?", RecallOptions{CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if got := firstMatch(response); got != 2 {
		t.Fatalf("first match = turn %d, want retrieval order when reranking fails", got)
	}
	var warned bool
	for _, warning := range response.Warnings {
		warned = warned || warning.Code == "rerank_unavailable"
	}
	if !warned {
		t.Fatalf("warnings = %+v, want rerank_unavailable", response.Warnings)
	}
}

func TestRecallKeepsTopMatchesAcrossSessionsAndPrunesWeakestFirst(t *testing.T) {
	// Ranks 1-10 alternate between session A and five single-match sessions.
	// A's matched turns are separated by unmatched turns so that no match is
	// also the next prompt framing another match.
	order := []struct {
		session string
		turn    int
	}{{"A", 0}, {"B", 0}, {"A", 2}, {"C", 0}, {"A", 4}, {"D", 0}, {"A", 6}, {"E", 0}, {"A", 8}, {"F", 0}}
	newService := func(text string) *RecallService {
		sessions := map[string]*Session{}
		var results []SearchResult
		for _, o := range order {
			session := sessions[o.session]
			if session == nil {
				session = &Session{ID: o.session, Agent: AgentCodexCLI, ProjectPath: "/repo", StartedAt: time.Now()}
				sessions[o.session] = session
			}
			if n := len(session.Turns); n > 0 {
				session.Turns = append(session.Turns, Turn{Index: session.Turns[n-1].Index + 1, UserContent: "unrelated", AssistContent: "unrelated"})
			}
			user := fmt.Sprintf("%s question %d %s", o.session, o.turn, text)
			session.Turns = append(session.Turns, Turn{Index: o.turn, UserContent: user, AssistContent: o.session + " answer " + text})
			results = append(results, SearchResult{TurnID: fmt.Sprintf("%s:%d", o.session, o.turn), SessionID: o.session, TurnIndex: o.turn, UserContent: user, AssistContent: o.session + " answer " + text})
		}
		return &RecallService{
			turns:    &fakeRecallRetriever{results: results},
			sessions: &fakeRecallReader{stats: IndexStats{TotalSessions: len(sessions)}, sessions: sessions},
		}
	}
	service := newService(strings.Repeat("payment retry backoff detail ", 20))
	matchedRanks := func(response *RecallResponse) map[int]string {
		ranks := map[int]string{}
		for _, session := range response.Sessions {
			for _, evidence := range session.Evidence {
				if evidence.MatchRank > 0 {
					ranks[evidence.MatchRank] = session.SessionID
				}
			}
		}
		return ranks
	}

	response, err := service.Recall(context.Background(), "payment retry", RecallOptions{MaxBytes: MaxRecallMaxBytes, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	ranks := matchedRanks(response)
	if len(ranks) != recallMaxMatches {
		t.Fatalf("matched ranks = %v, want the top %d", ranks, recallMaxMatches)
	}
	for rank := 1; rank <= recallMaxMatches; rank++ {
		if ranks[rank] != order[rank-1].session {
			t.Fatalf("rank %d = session %q, want %q; matched %v", rank, ranks[rank], order[rank-1].session, ranks)
		}
	}

	response, err = service.Recall(context.Background(), "payment retry", RecallOptions{MaxBytes: MinRecallMaxBytes, CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	ranks = matchedRanks(response)
	if len(ranks) == 0 || len(ranks) == recallMaxMatches {
		t.Fatalf("matched ranks under a 4 KiB budget = %v, want some but not all matches pruned", ranks)
	}
	for rank := 1; rank <= len(ranks); rank++ {
		if _, ok := ranks[rank]; !ok {
			t.Fatalf("matched ranks under a 4 KiB budget = %v, want the best-ranked matches kept", ranks)
		}
	}

	// With long turns the default budget cannot hold every field whole, so
	// recall shortens fields instead of dropping matches, and each shortened
	// field still opens with the start of its message.
	long := strings.Repeat("payment retry backoff detail ", 150)
	response, err = newService(long).Recall(context.Background(), "payment retry", RecallOptions{CurrentDir: "/repo"})
	if err != nil {
		t.Fatal(err)
	}
	if ranks = matchedRanks(response); len(ranks) != recallMaxMatches {
		t.Fatalf("matched ranks with long turns = %v, want all %d kept", ranks, recallMaxMatches)
	}
	if response.Budget.UsedBytes > DefaultRecallMaxBytes {
		t.Fatalf("used %d bytes, budget %d", response.Budget.UsedBytes, DefaultRecallMaxBytes)
	}
	for _, session := range response.Sessions {
		for _, evidence := range session.Evidence {
			if evidence.MatchRank == 0 {
				continue
			}
			opening := session.SessionID + " answer " + long[:300]
			if !strings.HasPrefix(evidence.Assistant, opening) {
				t.Fatalf("rank %d assistant field lost its opening: %.80q", evidence.MatchRank, evidence.Assistant)
			}
		}
	}
}

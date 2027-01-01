package conv

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/XiaoConstantine/sgrep/pkg/rerank"
)

const (
	RecallSchema          = "sgrep.conv.recover/v1"
	DefaultRecallMaxBytes = 24 * 1024
	MinRecallMaxBytes     = 4 * 1024
	MaxRecallMaxBytes     = 128 * 1024
)

type RecallStatus string

const (
	RecallOK                 RecallStatus = "ok"
	RecallPartial            RecallStatus = "partial"
	RecallNoMatches          RecallStatus = "no_matches"
	RecallNotReady           RecallStatus = "not_ready"
	RecallBackendUnavailable RecallStatus = "backend_unavailable"
	RecallInvalidRequest     RecallStatus = "invalid_request"
	RecallInternalError      RecallStatus = "internal_error"
)

// RecallOptions controls the bounded context returned to a coding agent.
type RecallOptions struct {
	MaxBytes   int
	CurrentDir string
	// Semantic adds embedding similarity to the ranking. It costs one query
	// embedding; without it recall runs no model.
	Semantic bool
}

type RecallBudget struct {
	MaxBytes  int  `json:"max_bytes"`
	UsedBytes int  `json:"used_bytes"`
	Truncated bool `json:"truncated"`
}

type RecallIndex struct {
	LastIndexed *time.Time `json:"last_indexed,omitempty"`
	Ready       bool       `json:"ready"`
}

type RecallWarning struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type RecallEvidence struct {
	Citation    string   `json:"citation"`
	SourceRef   string   `json:"source_ref"`
	TurnIndex   int      `json:"turn_index"`
	Reasons     []string `json:"reasons"`
	MatchRank   int      `json:"match_rank,omitempty"`
	User        string   `json:"user"`
	Assistant   string   `json:"assistant"`
	ContentHash string   `json:"content_hash"`
	Truncated   bool     `json:"truncated"`
	Untrusted   bool     `json:"untrusted"`
}

type RecallSession struct {
	SourceID    string           `json:"source_id"`
	Agent       AgentType        `json:"agent"`
	SessionID   string           `json:"session_id"`
	ProjectPath string           `json:"project_path,omitempty"`
	ProjectName string           `json:"project_name,omitempty"`
	GitBranch   string           `json:"git_branch,omitempty"`
	GitCommit   string           `json:"git_commit,omitempty"`
	StartedAt   time.Time        `json:"started_at"`
	EndedAt     time.Time        `json:"ended_at,omitempty"`
	Affinity    string           `json:"affinity"`
	Evidence    []RecallEvidence `json:"evidence"`
}

type RecallResponse struct {
	Schema          string          `json:"schema"`
	Status          RecallStatus    `json:"status"`
	Query           string          `json:"query"`
	CurrentProject  string          `json:"current_project,omitempty"`
	RetrievalMode   string          `json:"retrieval_mode"`
	Index           RecallIndex     `json:"index"`
	Budget          RecallBudget    `json:"budget"`
	Sessions        []RecallSession `json:"sessions"`
	OmittedEvidence int             `json:"omitted_evidence"`
	Warnings        []RecallWarning `json:"warnings"`
}

type recallTurnRetriever interface {
	RetrieveTurns(context.Context, string, SearchOptions) ([]SearchResult, error)
}

// recallExchangeRetriever ranks with the recall index. A retriever without it,
// or a store whose index is not built, leaves recall on RetrieveTurns.
type recallExchangeRetriever interface {
	RetrieveExchanges(ctx context.Context, query string, projectRoots []string, limit int, semantic bool) ([]SearchResult, bool, error)
}

type recallSessionReader interface {
	GetSession(context.Context, string) (*Session, error)
	GetStats(context.Context) (*IndexStats, error)
}

// recallExcerptReader reads the sessions of results with only the turns recall
// shows for them, as Store.RecallExcerpts does.
type recallExcerptReader interface {
	RecallExcerpts(ctx context.Context, results []SearchResult) (map[string]*Session, error)
}

type recallSnapshot interface {
	ConversationGeneration(context.Context) (int64, error)
	RefreshVectorSnapshot(context.Context) error
}

// RecallReranker scores documents against a query with a cross-encoder.
type RecallReranker interface {
	Rerank(ctx context.Context, query string, documents []string) ([]rerank.RerankResult, error)
}

const (
	// recallMaxMatches is how many matched turns recall returns across all
	// sessions, each framed by its exchange; the byte budget bounds the rest.
	recallMaxMatches = 8
	// recallRerankCandidates is how many retrieved turns the reranker reorders.
	recallRerankCandidates = 30
	// recallRerankTrust and recallRerankDoubt weigh the reranker's score
	// against the retrieval score of a turn the recall index retrieved. The
	// reranker's score is a logit, positive when it judges that the turn
	// answers the question, and the turn ranks by
	//
	//	log(retrieval score) + weight * reranker score
	//
	// where weight is recallRerankTrust for a positive score and
	// recallRerankDoubt for a negative one. The reranker reads at most
	// recallRerankDocBytes of a turn, the start and the end of a long one,
	// so it can miss an answer that retrieval found: its judgment against a
	// turn counts for less than its judgment for one. Ordering by its score
	// alone found fewer answers in long agent sessions than retrieval did.
	recallRerankTrust = 1.0
	recallRerankDoubt = 1.0 / 3
	// recallRerankDocBytes bounds each reranked document; cross-encoder cost
	// grows with document length.
	recallRerankDocBytes = 1024
	// recallRerankPromptBytes bounds the opening prompt prepended to a turn
	// without its own prompt.
	recallRerankPromptBytes = 256
)

// RecallService assembles cited, query-aware context from prior conversations.
type RecallService struct {
	turns    recallTurnRetriever
	sessions recallSessionReader
	excerpts recallExcerptReader
	snapshot recallSnapshot
	reranker RecallReranker
}

// NewRecallService returns a recall service. reranker may be nil, in which
// case results keep their retrieval order.
func NewRecallService(store *Store, searcher *Searcher, reranker RecallReranker) *RecallService {
	return &RecallService{turns: searcher, sessions: store, excerpts: store, snapshot: store, reranker: reranker}
}

type recallSessionGroup struct {
	session *Session
	matches []rankedRecallTurn
	score   float64
}

type rankedRecallTurn struct {
	result SearchResult
	rank   int
}

type evidenceKey struct {
	sessionID string
	turnIndex int
}

type evidencePriority struct {
	priority  int
	session   int
	matchRank int
}

// Recall searches all indexed agents and returns bounded historical evidence.
func (s *RecallService) Recall(ctx context.Context, query string, opts RecallOptions) (*RecallResponse, error) {
	query = strings.TrimSpace(query)
	if opts.MaxBytes == 0 {
		opts.MaxBytes = DefaultRecallMaxBytes
	}
	response := newRecallResponse(query, opts.MaxBytes)
	if query == "" || len(query) > 2048 || opts.MaxBytes < MinRecallMaxBytes || opts.MaxBytes > MaxRecallMaxBytes {
		response.Status = RecallInvalidRequest
		response.Warnings = append(response.Warnings, RecallWarning{Code: "invalid_request", Message: "query must be 1-2048 bytes and max-bytes must be 4096-131072"})
		finalizeRecallBudget(response)
		return response, nil
	}

	projectRoot, projectRoots, err := recallProjectRoots(opts.CurrentDir)
	if err != nil {
		response.Status = RecallInvalidRequest
		response.Warnings = append(response.Warnings, RecallWarning{Code: "invalid_cwd", Message: err.Error()})
		finalizeRecallBudget(response)
		return response, nil
	}
	response.CurrentProject = projectRoot

	stats, err := s.sessions.GetStats(ctx)
	if err != nil {
		return nil, fmt.Errorf("read conversation index status: %w", err)
	}
	if !stats.LastIndexed.IsZero() {
		lastIndexed := stats.LastIndexed
		response.Index.LastIndexed = &lastIndexed
	}
	response.Index.Ready = stats.TotalSessions > 0
	if stats.TotalSessions == 0 {
		response.Status = RecallNotReady
		response.Warnings = append(response.Warnings, RecallWarning{Code: "index_empty", Message: "conversation index is empty; run sgrep conv index after obtaining user consent"})
		finalizeRecallBudget(response)
		return response, nil
	}

	var generation int64
	if s.snapshot != nil {
		generation, err = s.snapshot.ConversationGeneration(ctx)
		if err != nil {
			return nil, fmt.Errorf("read conversation index generation: %w", err)
		}
	}

	searchOpts := DefaultSearchOptions()
	searchOpts.Limit = 60
	searchOpts.Threshold = 0.35
	searchOpts.UseHybrid = true
	searchOpts.ProjectRoots = projectRoots
	var results []SearchResult
	var retrieve func() ([]SearchResult, error)
	if exchanges, ok := s.turns.(recallExchangeRetriever); ok {
		// Without a reranker only the returned matches are read; the
		// reranker reorders more.
		limit := searchOpts.Limit
		if s.reranker == nil {
			limit = recallMaxMatches
		}
		ranked, semantic, searchErr := exchanges.RetrieveExchanges(ctx, query, projectRoots, limit, opts.Semantic)
		if searchErr == nil {
			results = ranked
			response.RetrievalMode = "contextual"
			if semantic {
				response.RetrievalMode = "contextual_hybrid"
			} else if opts.Semantic {
				response.Status = RecallPartial
				response.Warnings = append(response.Warnings, RecallWarning{Code: "semantic_fallback", Message: "embedding the query failed; results use lexical context only"})
			}
			retrieve = func() ([]SearchResult, error) {
				ranked, _, err := exchanges.RetrieveExchanges(ctx, query, projectRoots, limit, semantic)
				return ranked, err
			}
		}
	}
	if retrieve == nil {
		var searchErr error
		results, searchErr = s.turns.RetrieveTurns(ctx, query, searchOpts)
		if searchErr != nil {
			searchOpts.ExactMatch = true
			searchOpts.UseHybrid = false
			results, err = s.turns.RetrieveTurns(ctx, query, searchOpts)
			if err != nil {
				response.Status = RecallBackendUnavailable
				response.Warnings = append(response.Warnings, RecallWarning{Code: "retrieval_unavailable", Message: "semantic and lexical conversation retrieval failed"})
				finalizeRecallBudget(response)
				return response, nil
			}
			response.Status = RecallPartial
			response.RetrievalMode = "lexical_fallback"
			response.Warnings = append(response.Warnings, RecallWarning{Code: "semantic_fallback", Message: "semantic retrieval failed; results use lexical matching only"})
		}
		retrieve = func() ([]SearchResult, error) { return s.turns.RetrieveTurns(ctx, query, searchOpts) }
	}
	// Results of the recall index are framed from excerpts of their sessions.
	excerpts := response.RetrievalMode != "hybrid" && response.RetrievalMode != "lexical_fallback"
	results = s.rerankResults(ctx, query, results, response, excerpts)
	groups, inconsistent := s.groupRecallResults(ctx, results, projectRoots, excerpts)
	if s.snapshot != nil {
		currentGeneration, generationErr := s.snapshot.ConversationGeneration(ctx)
		if generationErr != nil {
			return nil, fmt.Errorf("verify conversation index generation: %w", generationErr)
		}
		inconsistent = inconsistent || currentGeneration != generation
	}
	if inconsistent {
		// A session was replaced between retrieval and hydration. Refresh any
		// loaded vector sidecar and retry once so stale scores cannot be attached
		// to new turn content.
		if s.snapshot != nil {
			if refreshErr := s.snapshot.RefreshVectorSnapshot(ctx); refreshErr != nil {
				return nil, fmt.Errorf("refresh conversation vector snapshot: %w", refreshErr)
			}
			generation, err = s.snapshot.ConversationGeneration(ctx)
			if err != nil {
				return nil, fmt.Errorf("read refreshed conversation index generation: %w", err)
			}
		}
		results, err = retrieve()
		if err == nil {
			results = s.rerankResults(ctx, query, results, response, excerpts)
			groups, inconsistent = s.groupRecallResults(ctx, results, projectRoots, excerpts)
		}
		if s.snapshot != nil && err == nil {
			currentGeneration, generationErr := s.snapshot.ConversationGeneration(ctx)
			if generationErr != nil {
				return nil, fmt.Errorf("verify refreshed conversation index generation: %w", generationErr)
			}
			inconsistent = inconsistent || currentGeneration != generation
		}
		if inconsistent || err != nil {
			// Do not retain first-attempt groups: a generation change means their
			// scores may all have come from the stale sidecar.
			groups = nil
			response.Status = RecallPartial
			response.Warnings = append(response.Warnings, RecallWarning{Code: "index_changed", Message: "the conversation index changed during recall; inconsistent sessions were omitted"})
		}
	}
	if len(groups) == 0 {
		if response.Status != RecallPartial {
			response.Status = RecallNoMatches
		}
		finalizeRecallBudget(response)
		return response, nil
	}

	// Pruning to the budget drops session tails first, then shortens long
	// fields, and only then drops the evidence with the largest priority.
	// Priorities follow each match's rank across all sessions: a match's
	// framing goes before the match itself, and the weakest match's evidence
	// goes first.
	matchOrder := make(map[int]int)
	var ranks []int
	for _, group := range groups {
		for _, match := range group.matches {
			ranks = append(ranks, match.rank)
		}
	}
	sort.Ints(ranks)
	for order, rank := range ranks {
		matchOrder[rank] = order
	}
	tailPriority := 2 * len(ranks)

	priorities := make(map[evidenceKey]evidencePriority)
	for i, group := range groups {
		recallSession := buildRecallSession(group, i)
		response.Sessions = append(response.Sessions, recallSession)
		for _, match := range group.matches {
			addRecallTurn(&response.Sessions[i], group.session, match.result.TurnIndex, "match", match.rank, 2*matchOrder[match.rank], i, priorities, opts.MaxBytes, recallBothFields)
		}
		turns := group.session.Turns
		for _, match := range group.matches {
			position := turnPosition(turns, match.result.TurnIndex)
			if position < 0 {
				continue
			}
			// Frame the match with its exchange: the prompt that opened it,
			// the assistant message that closed it, and the next prompt. In
			// agent sessions most turns are assistant messages without a
			// prompt, so the subject of a match is often only in the opening
			// prompt and its outcome only in the closing message.
			start, end := exchangeBounds(turns, position)
			framing := 2*matchOrder[match.rank] + 1
			addRecallTurn(&response.Sessions[i], group.session, turns[start].Index, "exchange_start", 0, framing, i, priorities, opts.MaxBytes, recallUserField)
			addRecallTurn(&response.Sessions[i], group.session, turns[end].Index, "exchange_end", 0, framing, i, priorities, opts.MaxBytes, recallAssistantField)
			if end+1 < len(turns) {
				addRecallTurn(&response.Sessions[i], group.session, turns[end+1].Index, "next_prompt", 0, framing, i, priorities, opts.MaxBytes, recallUserField)
			}
		}
		completed := completedTurnIndexes(turns, 2)
		for _, turnIndex := range completed {
			addRecallTurn(&response.Sessions[i], group.session, turnIndex, "tail", 0, tailPriority, i, priorities, opts.MaxBytes, recallBothFields)
		}
	}

	for _, session := range response.Sessions {
		for _, evidence := range session.Evidence {
			if evidence.Truncated {
				response.Budget.Truncated = true
			}
		}
	}
	if response.Budget.Truncated {
		response.Warnings = append(response.Warnings, RecallWarning{Code: "budget_truncated", Message: "historical evidence was omitted or truncated to fit the response budget"})
	}
	if response.RetrievalMode == "lexical_fallback" || response.Budget.Truncated || (opts.Semantic && response.RetrievalMode == "contextual") {
		response.Status = RecallPartial
	}
	// Evidence larger than the budget will be cut, which makes the response
	// partial. Status is serialized inside the bounded document, so set it
	// before pruning rather than pruning again after changing it.
	if recallSizeFloor(response) > response.Budget.MaxBytes {
		response.Status = RecallPartial
	}
	pruneRecallToBudget(response, priorities)
	if (response.OmittedEvidence > 0 || response.Budget.Truncated) && response.Status != RecallPartial {
		response.Status = RecallPartial
		pruneRecallToBudget(response, priorities)
	}
	return response, nil
}

func newRecallResponse(query string, maxBytes int) *RecallResponse {
	return &RecallResponse{
		Schema:        RecallSchema,
		Status:        RecallOK,
		Query:         query,
		RetrievalMode: "hybrid",
		Budget:        RecallBudget{MaxBytes: maxBytes},
		Sessions:      make([]RecallSession, 0),
		Warnings:      make([]RecallWarning, 0),
	}
}

// rerankResults reorders the top retrieved turns with the reranker. Each turn
// is scored with its exchange's opening prompt when it has no prompt of its
// own, since that prompt often names the subject a question asks about. With
// contextual, the results come from the recall index: their scores then
// weigh in with the reranker's, and the index says which turn opened each
// exchange, so no whole session is read. Otherwise the reranker's score
// alone orders the turns. If reranking fails, results keep their retrieval
// order and a warning says so.
func (s *RecallService) rerankResults(ctx context.Context, query string, results []SearchResult, response *RecallResponse, contextual bool) []SearchResult {
	if s.reranker == nil || len(results) < 2 {
		return results
	}
	n := min(len(results), recallRerankCandidates)
	sessions := make(map[string]*Session)
	if contextual && s.excerpts != nil {
		// A session the excerpts leave out is read whole below.
		if excerpts, err := s.excerpts.RecallExcerpts(ctx, results[:n]); err == nil {
			sessions = excerpts
		}
	}
	documents := make([]string, n)
	for i, result := range results[:n] {
		text := strings.TrimSpace(result.UserContent + "\n" + result.AssistContent)
		if strings.TrimSpace(result.UserContent) == "" {
			if prompt := s.openingPrompt(ctx, result, sessions); prompt != "" {
				prompt, _ = truncateMiddleBytes(prompt, recallRerankPromptBytes)
				text = prompt + "\n" + text
			}
		}
		documents[i], _ = truncateMiddleBytes(text, recallRerankDocBytes)
	}
	scored, err := s.reranker.Rerank(ctx, query, documents)
	if err != nil || len(scored) == 0 {
		for _, warning := range response.Warnings {
			if warning.Code == "rerank_unavailable" {
				return results
			}
		}
		response.Warnings = append(response.Warnings, RecallWarning{Code: "rerank_unavailable", Message: "reranking failed; results use retrieval order"})
		return results
	}
	scores := make([]float64, n)
	for i := range scores {
		scores[i] = math.Inf(-1)
	}
	for _, result := range scored {
		if result.Index >= 0 && result.Index < n {
			scores[result.Index] = result.Score
		}
	}
	if contextual {
		for i, score := range scores {
			// The recall index scores every turn it returns above zero; a
			// turn without such a score, or one the reranker did not score,
			// goes after those that have both.
			retrieval := results[i].Score
			if math.IsInf(score, -1) || retrieval <= 0 {
				scores[i] = math.Inf(-1)
				continue
			}
			weight := recallRerankTrust
			if score < 0 {
				weight = recallRerankDoubt
			}
			scores[i] = math.Log(retrieval) + weight*score
		}
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
	reranked := make([]SearchResult, 0, len(results))
	for _, i := range order {
		reranked = append(reranked, results[i])
	}
	return append(reranked, results[n:]...)
}

// openingPrompt returns the prompt that opened the exchange holding result.
func (s *RecallService) openingPrompt(ctx context.Context, result SearchResult, sessions map[string]*Session) string {
	session, ok := sessions[result.SessionID]
	if !ok {
		session, _ = s.sessions.GetSession(ctx, result.SessionID)
		sessions[result.SessionID] = session
	}
	if session == nil {
		return ""
	}
	position := turnPosition(session.Turns, result.TurnIndex)
	if position < 0 {
		return ""
	}
	start, _ := exchangeBounds(session.Turns, position)
	return strings.TrimSpace(session.Turns[start].UserContent)
}

// recallProjectRoots resolves dir (default: the working directory) to the
// project recall may read: the nearest ancestor containing .git, or dir itself
// outside a repository. It returns that root and every spelling of it to match
// against stored session paths, because agents may record either the logical
// or the symlink-resolved path.
func recallProjectRoots(dir string) (string, []string, error) {
	if dir == "" {
		var err error
		dir, err = os.Getwd()
		if err != nil {
			return "", nil, err
		}
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", nil, err
	}
	root := findRepositoryRoot(filepath.Clean(abs))
	roots := []string{root}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		if resolvedRoot := findRepositoryRoot(resolved); resolvedRoot != root {
			roots = append(roots, resolvedRoot)
		}
	}
	for _, candidate := range roots {
		if filepath.Dir(candidate) == candidate {
			return "", nil, fmt.Errorf("refusing to recall across the whole filesystem from %s; run from a project directory or pass --cwd", candidate)
		}
	}
	return root, roots, nil
}

func findRepositoryRoot(dir string) string {
	for current := dir; ; current = filepath.Dir(current) {
		if _, err := os.Lstat(filepath.Join(current, ".git")); err == nil {
			return current
		}
		if filepath.Dir(current) == current {
			return dir
		}
	}
}

// groupRecallResults groups the best recallMaxMatches results by session and
// loads their sessions. With excerpts, it loads only the turns recall shows
// for those results instead of whole sessions; a later result is reached only
// after an earlier one proved inconsistent, which recall retries anyway.
func (s *RecallService) groupRecallResults(ctx context.Context, results []SearchResult, projectRoots []string, excerpts bool) ([]recallSessionGroup, bool) {
	var sessions map[string]*Session
	if excerpts && s.excerpts != nil {
		sessions, _ = s.excerpts.RecallExcerpts(ctx, results[:min(len(results), recallMaxMatches)])
	}
	bySession := make(map[string]*recallSessionGroup)
	seenTurns := make(map[string]struct{})
	blockedSessions := make(map[string]struct{})
	inconsistent := false
	matched := 0
	for i, result := range results {
		if matched >= recallMaxMatches {
			break
		}
		if _, blocked := blockedSessions[result.SessionID]; blocked {
			continue
		}
		if _, ok := seenTurns[result.TurnID]; ok {
			continue
		}
		seenTurns[result.TurnID] = struct{}{}
		group := bySession[result.SessionID]
		if group == nil {
			session := sessions[result.SessionID]
			if session == nil {
				var err error
				session, err = s.sessions.GetSession(ctx, result.SessionID)
				if err != nil {
					continue
				}
			}
			if !withinProjectRoots(session.ProjectPath, projectRoots) {
				// Retrieval already filters by project; this guards against a
				// retriever that ignores the filter.
				blockedSessions[result.SessionID] = struct{}{}
				continue
			}
			group = &recallSessionGroup{session: session}
			bySession[result.SessionID] = group
		}
		position := turnPosition(group.session.Turns, result.TurnIndex)
		if position < 0 || group.session.Turns[position].UserContent != result.UserContent || group.session.Turns[position].AssistContent != result.AssistContent {
			inconsistent = true
			blockedSessions[result.SessionID] = struct{}{}
			matched -= len(group.matches)
			delete(bySession, result.SessionID)
			continue
		}
		rank := i + 1
		group.matches = append(group.matches, rankedRecallTurn{result: result, rank: rank})
		matched++
		group.score += 1.0 / (60.0 + float64(rank))
	}

	groups := make([]recallSessionGroup, 0, len(bySession))
	for _, group := range bySession {
		groups = append(groups, *group)
	}
	sort.SliceStable(groups, func(i, j int) bool {
		if groups[i].score != groups[j].score {
			return groups[i].score > groups[j].score
		}
		if groups[i].session.Agent != groups[j].session.Agent {
			return groups[i].session.Agent < groups[j].session.Agent
		}
		return groups[i].session.ID < groups[j].session.ID
	})
	return groups, inconsistent
}

func withinProjectRoots(projectPath string, roots []string) bool {
	if projectPath == "" || !filepath.IsAbs(projectPath) {
		return false
	}
	project := filepath.Clean(projectPath)
	for _, root := range roots {
		rel, err := filepath.Rel(root, project)
		if err == nil && (rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))) {
			return true
		}
	}
	return false
}

func buildRecallSession(group recallSessionGroup, index int) RecallSession {
	return RecallSession{
		SourceID:    fmt.Sprintf("S%d", index+1),
		Agent:       group.session.Agent,
		SessionID:   group.session.ID,
		ProjectPath: group.session.ProjectPath,
		ProjectName: group.session.ProjectName,
		GitBranch:   group.session.GitBranch,
		GitCommit:   group.session.GitCommit,
		StartedAt:   group.session.StartedAt,
		EndedAt:     group.session.EndedAt,
		Affinity:    "current",
		Evidence:    make([]RecallEvidence, 0),
	}
}

// recallFields selects which sides of a turn an evidence entry shows.
type recallFields int

const (
	recallUserField recallFields = 1 << iota
	recallAssistantField
	recallBothFields = recallUserField | recallAssistantField
)

func addRecallTurn(dst *RecallSession, session *Session, turnIndex int, reason string, matchRank, priority, sessionRank int, priorities map[evidenceKey]evidencePriority, maxBytes int, fields recallFields) {
	position := turnPosition(session.Turns, turnIndex)
	if position < 0 {
		return
	}
	turn := session.Turns[position]
	perFieldLimit := maxBytes / 5
	if perFieldLimit < 512 {
		perFieldLimit = 512
	}
	if perFieldLimit > 4096 {
		perFieldLimit = 4096
	}
	// fill adds the selected sides that the entry does not show yet.
	fill := func(evidence *RecallEvidence) {
		var truncated bool
		if fields&recallUserField != 0 && evidence.User == "" {
			evidence.User, truncated = truncateMiddleBytes(turn.UserContent, perFieldLimit)
			evidence.Truncated = evidence.Truncated || truncated
		}
		if fields&recallAssistantField != 0 && evidence.Assistant == "" {
			evidence.Assistant, truncated = truncateMiddleBytes(turn.AssistContent, perFieldLimit)
			evidence.Truncated = evidence.Truncated || truncated
		}
	}

	key := evidenceKey{sessionID: session.ID, turnIndex: turnIndex}
	for i := range dst.Evidence {
		if dst.Evidence[i].TurnIndex == turnIndex {
			dst.Evidence[i].Reasons = appendReason(dst.Evidence[i].Reasons, reason)
			if reason == "match" && (dst.Evidence[i].MatchRank == 0 || matchRank < dst.Evidence[i].MatchRank) {
				dst.Evidence[i].MatchRank = matchRank
			}
			fill(&dst.Evidence[i])
			if old := priorities[key]; priority < old.priority {
				priorities[key] = evidencePriority{priority: priority, session: sessionRank, matchRank: matchRank}
			}
			return
		}
	}

	hash := sha256.Sum256([]byte(turn.UserContent + "\x00" + turn.AssistContent))
	evidence := RecallEvidence{
		SourceRef:   fmt.Sprintf("conv://%s/%s/turn/%d", session.Agent, url.PathEscape(session.ID), turnIndex),
		TurnIndex:   turnIndex,
		Reasons:     []string{reason},
		MatchRank:   matchRank,
		ContentHash: hex.EncodeToString(hash[:]),
		Untrusted:   true,
	}
	fill(&evidence)
	dst.Evidence = append(dst.Evidence, evidence)
	priorities[key] = evidencePriority{priority: priority, session: sessionRank, matchRank: matchRank}
}

// exchangeBounds returns the positions of the first and last turns of the
// exchange holding position: the exchange starts at the nearest turn with a
// user prompt and runs until the next one.
func exchangeBounds(turns []Turn, position int) (int, int) {
	start := position
	for start > 0 && strings.TrimSpace(turns[start].UserContent) == "" {
		start--
	}
	end := position
	for end+1 < len(turns) && strings.TrimSpace(turns[end+1].UserContent) == "" {
		end++
	}
	return start, end
}

func appendReason(reasons []string, reason string) []string {
	for _, existing := range reasons {
		if existing == reason {
			return reasons
		}
	}
	return append(reasons, reason)
}

func turnPosition(turns []Turn, turnIndex int) int {
	for i := range turns {
		if turns[i].Index == turnIndex {
			return i
		}
	}
	return -1
}

func completedTurnIndexes(turns []Turn, limit int) []int {
	indexes := make([]int, 0, limit)
	for i := len(turns) - 1; i >= 0 && len(indexes) < limit; i-- {
		if strings.TrimSpace(turns[i].AssistContent) != "" {
			indexes = append(indexes, turns[i].Index)
		}
	}
	for i, j := 0, len(indexes)-1; i < j; i, j = i+1, j-1 {
		indexes[i], indexes[j] = indexes[j], indexes[i]
	}
	return indexes
}

func pruneRecallToBudget(response *RecallResponse, priorities map[evidenceKey]evidencePriority) {
	// Evidence is only shortened or removed below, so this order holds.
	sortRecallEvidence(response)
	for {
		if floor := recallSizeFloor(response); response.Budget.MaxBytes > 0 && floor > response.Budget.MaxBytes {
			// Measuring the response encodes all of it, which is most of
			// this loop's cost. While the evidence alone exceeds the budget
			// the measurement is known, so do what EnforceRecallBudget does
			// to a response that cannot fit, without encoding it.
			response.Budget.UsedBytes = floor
			response.Budget.Truncated = true
			response.Query, response.CurrentProject = "", ""
			for i := range response.Warnings {
				response.Warnings[i].Message, _ = truncateMiddleBytes(response.Warnings[i].Message, 256)
			}
		} else {
			sortAndCiteRecall(response)
			finalizeRecallBudget(response)
			if response.Budget.UsedBytes <= response.Budget.MaxBytes {
				return
			}
		}
		if !response.Budget.Truncated {
			response.Budget.Truncated = true
			response.Warnings = append(response.Warnings, RecallWarning{Code: "budget_truncated", Message: "historical evidence was omitted or truncated to fit the response budget"})
		}
		sessionIndex, evidenceIndex := worstRecallEvidence(response, priorities)
		if sessionIndex < 0 {
			break
		}
		// Session tails go whole and first. Otherwise shorten long fields
		// before dropping a match or its framing: a match whose field keeps
		// its opening is more useful than no match.
		if !isRecallTail(response.Sessions[sessionIndex].Evidence[evidenceIndex]) && shrinkLongestRecallField(response) {
			continue
		}
		if totalRecallEvidence(response) == 1 {
			evidence := &response.Sessions[sessionIndex].Evidence[evidenceIndex]
			oldSize := len(evidence.User) + len(evidence.Assistant)
			if oldSize <= 128 {
				response.Sessions[sessionIndex].Evidence = nil
				response.OmittedEvidence++
				response.Budget.Truncated = true
				removeEmptyRecallSessions(response)
				continue
			}
			target := oldSize / 2
			evidence.User, _ = truncateMiddleBytes(evidence.User, target/2)
			evidence.Assistant, _ = truncateMiddleBytes(evidence.Assistant, target/2)
			evidence.Truncated = true
			response.Budget.Truncated = true
			continue
		}
		response.Sessions[sessionIndex].Evidence = append(response.Sessions[sessionIndex].Evidence[:evidenceIndex], response.Sessions[sessionIndex].Evidence[evidenceIndex+1:]...)
		response.OmittedEvidence++
		response.Budget.Truncated = true
		removeEmptyRecallSessions(response)
	}
	sortAndCiteRecall(response)
	finalizeRecallBudget(response)
}

// recallEncodedFloors are the encoded sizes of a response without sessions,
// of a session without evidence and of evidence without text, each with the
// shortest values its fields can take. They come from the encoder, so they
// follow the JSON tags of the types.
var recallEncodedFloors = sync.OnceValue(func() (floors struct{ response, session, evidence int }) {
	size := func(value any) int {
		data, _ := json.Marshal(value)
		return len(data)
	}
	floors.response = size(RecallResponse{
		Index:    RecallIndex{Ready: true},
		Budget:   RecallBudget{Truncated: true},
		Sessions: []RecallSession{},
		Warnings: []RecallWarning{},
	})
	floors.session = size(RecallSession{Evidence: []RecallEvidence{}})
	floors.evidence = size(RecallEvidence{Reasons: []string{}, Truncated: true, Untrusted: true})
	return floors
})

// recallSizeFloor returns a size the encoded response cannot be below: the
// fixed parts of its sessions and evidence plus the bytes of their longest
// strings, which never encode shorter than they are.
func recallSizeFloor(response *RecallResponse) int {
	floors := recallEncodedFloors()
	size := floors.response
	for si := range response.Sessions {
		session := &response.Sessions[si]
		size += floors.session + len(session.SessionID)
		for ei := range session.Evidence {
			evidence := &session.Evidence[ei]
			size += floors.evidence + len(evidence.SourceRef) + len(evidence.User) + len(evidence.Assistant) + len(evidence.ContentHash)
		}
	}
	return size
}

// recallFieldFloor is the shortest a field is cut to before evidence is
// dropped. Middle truncation keeps about half of it from the start, which
// holds the opening of the message.
const recallFieldFloor = 1024

func isRecallTail(evidence RecallEvidence) bool {
	for _, reason := range evidence.Reasons {
		if reason != "tail" {
			return false
		}
	}
	return true
}

// shrinkLongestRecallField halves the longest evidence field above
// recallFieldFloor, down to the floor, and reports whether it found one.
func shrinkLongestRecallField(response *RecallResponse) bool {
	var longest *string
	var owner *RecallEvidence
	for si := range response.Sessions {
		for ei := range response.Sessions[si].Evidence {
			evidence := &response.Sessions[si].Evidence[ei]
			for _, field := range []*string{&evidence.User, &evidence.Assistant} {
				if len(*field) > recallFieldFloor && (longest == nil || len(*field) > len(*longest)) {
					longest, owner = field, evidence
				}
			}
		}
	}
	if longest == nil {
		return false
	}
	*longest, _ = truncateMiddleBytes(*longest, max(recallFieldFloor, len(*longest)/2))
	owner.Truncated = true
	return true
}

func worstRecallEvidence(response *RecallResponse, priorities map[evidenceKey]evidencePriority) (int, int) {
	bestSession, bestEvidence := -1, -1
	var worst evidencePriority
	for si := range response.Sessions {
		for ei := range response.Sessions[si].Evidence {
			evidence := response.Sessions[si].Evidence[ei]
			p := priorities[evidenceKey{sessionID: response.Sessions[si].SessionID, turnIndex: evidence.TurnIndex}]
			if bestSession == -1 || p.priority > worst.priority ||
				(p.priority == worst.priority && p.session > worst.session) ||
				(p.priority == worst.priority && p.session == worst.session && p.matchRank > worst.matchRank) {
				bestSession, bestEvidence, worst = si, ei, p
			}
		}
	}
	return bestSession, bestEvidence
}

func totalRecallEvidence(response *RecallResponse) int {
	total := 0
	for i := range response.Sessions {
		total += len(response.Sessions[i].Evidence)
	}
	return total
}

func removeEmptyRecallSessions(response *RecallResponse) {
	out := response.Sessions[:0]
	for _, session := range response.Sessions {
		if len(session.Evidence) > 0 {
			out = append(out, session)
		}
	}
	response.Sessions = out
}

// sortRecallEvidence orders each session's evidence by turn.
func sortRecallEvidence(response *RecallResponse) {
	for si := range response.Sessions {
		sort.SliceStable(response.Sessions[si].Evidence, func(i, j int) bool {
			return response.Sessions[si].Evidence[i].TurnIndex < response.Sessions[si].Evidence[j].TurnIndex
		})
	}
}

func sortAndCiteRecall(response *RecallResponse) {
	sortRecallEvidence(response)
	citation := 1
	for si := range response.Sessions {
		for ei := range response.Sessions[si].Evidence {
			response.Sessions[si].Evidence[ei].Citation = fmt.Sprintf("E%d", citation)
			citation++
		}
	}
}

// EnforceRecallBudget bounds non-evidence fields and records the exact compact
// JSON size, including the newline emitted by json.Encoder. Evidence pruning is
// handled separately, but every early status uses this path as well.
func EnforceRecallBudget(response *RecallResponse) {
	finalizeRecallSize(response)
	if response.Budget.MaxBytes <= 0 || response.Budget.UsedBytes <= response.Budget.MaxBytes {
		return
	}
	response.Budget.Truncated = true
	response.Query, _ = truncateMiddleBytes(response.Query, 512)
	response.CurrentProject, _ = truncateMiddleBytes(response.CurrentProject, 256)
	for i := range response.Warnings {
		response.Warnings[i].Message, _ = truncateMiddleBytes(response.Warnings[i].Message, 256)
	}
	finalizeRecallSize(response)
	if response.Budget.UsedBytes > response.Budget.MaxBytes {
		response.Query = ""
		response.CurrentProject = ""
		finalizeRecallSize(response)
	}
}

func finalizeRecallBudget(response *RecallResponse) {
	EnforceRecallBudget(response)
}

func finalizeRecallSize(response *RecallResponse) {
	data, err := json.Marshal(response)
	if err != nil {
		return
	}
	// The size counts the digits of used_bytes, which it sets. Settle that
	// by arithmetic instead of encoding the response again for each try.
	used := response.Budget.UsedBytes
	rest := len(data) + 1 - len(strconv.Itoa(used))
	for i := 0; i < 8; i++ {
		next := rest + len(strconv.Itoa(used))
		if next == used {
			break
		}
		used = next
	}
	response.Budget.UsedBytes = used
}

func truncateMiddleBytes(value string, maxBytes int) (string, bool) {
	if maxBytes <= 0 || len(value) <= maxBytes {
		return value, false
	}
	const marker = "\n…[truncated]…\n"
	if maxBytes <= len(marker)+8 {
		value = value[:maxBytes]
		for !utf8.ValidString(value) && len(value) > 0 {
			value = value[:len(value)-1]
		}
		return value, true
	}
	available := maxBytes - len(marker)
	headEnd := available / 2
	for headEnd > 0 && !utf8.RuneStart(value[headEnd]) {
		headEnd--
	}
	tailStart := len(value) - (available - headEnd)
	for tailStart < len(value) && !utf8.RuneStart(value[tailStart]) {
		tailStart++
	}
	return value[:headEnd] + marker + value[tailStart:], true
}

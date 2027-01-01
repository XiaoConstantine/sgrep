package embed

import (
	"bytes"
	"context"
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/XiaoConstantine/sgrep/pkg/modelcfg"
	"github.com/XiaoConstantine/sgrep/pkg/server"
	"github.com/XiaoConstantine/sgrep/pkg/util"
)

const (
	defaultEndpoint = "http://localhost:8080"
	defaultTimeout  = 30 * time.Second
	// serverCheckTimeout is how long the managed server has to answer the
	// first request, when that request is its readiness check. It is the
	// time the server manager gives its own readiness check.
	serverCheckTimeout = 2 * time.Second
)

// Config holds embedder configuration (dependency injection).
type Config struct {
	Endpoint  string
	Timeout   time.Duration
	CacheSize int
	AutoStart bool
	ServerMgr *server.Manager
	EventBox  *util.EventBox
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	// An empty endpoint means managed mode: NewWithConfig creates a server
	// manager whose endpoint honors SGREP_PORT. SGREP_ENDPOINT explicitly opts
	// into external-server mode and disables process lifecycle management.
	return Config{
		Endpoint:  strings.TrimSpace(os.Getenv("SGREP_ENDPOINT")),
		Timeout:   defaultTimeout,
		CacheSize: 10000,
		AutoStart: true,
	}
}

// managedServer is the embedding server whose lifecycle the embedder manages.
type managedServer interface {
	// IsLaunched reports whether the server's process is up with the current
	// launch arguments, without asking the server anything.
	IsLaunched() bool
	// IsReady reports whether the server also answers an embedding request.
	IsReady() bool
	// Start starts the server, replacing one that is not ready.
	Start() error
}

// Embedder generates embeddings via llama.cpp server.
type Embedder struct {
	endpoint   string
	client     *http.Client
	cache      *Cache
	serverMgr  managedServer // nil when the embedder does not manage the server
	autoStart  bool
	startOnce  sync.Once
	startError error
	// serverChecked is set once the server has been found ready or started.
	serverChecked atomic.Bool
	// serverCheckTimeout bounds the request that checks the server.
	serverCheckTimeout time.Duration
	eventBox           *util.EventBox

	// Stats
	totalRequests atomic.Int64
	cacheHits     atomic.Int64
	errors        atomic.Int64
}

// New creates a new embedder with auto-start enabled.
func New() *Embedder {
	return NewWithConfig(DefaultConfig())
}

// NewWithOptions creates a new embedder with configurable auto-start.
// Deprecated: Use NewWithConfig for full control.
func NewWithOptions(autoStart bool) *Embedder {
	cfg := DefaultConfig()
	cfg.AutoStart = autoStart
	return NewWithConfig(cfg)
}

// NewWithConfig creates an embedder with full configuration control.
// This is the preferred constructor for dependency injection.
func NewWithConfig(cfg Config) *Embedder {
	endpoint := cfg.Endpoint
	if endpoint == "" {
		endpoint = defaultEndpoint
	}

	var mgr managedServer
	if cfg.AutoStart {
		if cfg.ServerMgr != nil {
			mgr = cfg.ServerMgr
			endpoint = cfg.ServerMgr.Endpoint()
		} else if cfg.Endpoint == "" {
			if created, _ := server.NewManager(); created != nil {
				mgr = created
				endpoint = created.Endpoint()
			}
		}
	}

	timeout := cfg.Timeout
	if timeout == 0 {
		timeout = defaultTimeout
	}

	cacheSize := cfg.CacheSize
	if cacheSize == 0 {
		cacheSize = 10000
	}

	// Optimized HTTP transport for concurrent embedding requests
	transport := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:        100,
		MaxIdleConnsPerHost: 100, // High for concurrent batch requests
		MaxConnsPerHost:     100,
		IdleConnTimeout:     90 * time.Second,
		DisableCompression:  true, // Embeddings don't compress well
	}

	return &Embedder{
		endpoint:           endpoint,
		client:             &http.Client{Timeout: timeout, Transport: transport},
		cache:              NewCache(cacheSize),
		serverMgr:          mgr,
		autoStart:          cfg.AutoStart,
		serverCheckTimeout: serverCheckTimeout,
		eventBox:           cfg.EventBox,
	}
}

// Embed generates an unprefixed embedding for compatibility. Retrieval code
// should use EmbedQuery or EmbedDocument so query and document task formatting
// cannot be accidentally mixed.
func (e *Embedder) Embed(ctx context.Context, text string) ([]float32, error) {
	return e.embedText(ctx, text)
}

// EmbedQuery generates a retrieval query embedding.
func (e *Embedder) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	return e.embedText(ctx, modelcfg.QueryText(text))
}

// EmbedDocument generates a retrieval document embedding.
func (e *Embedder) EmbedDocument(ctx context.Context, text string) ([]float32, error) {
	return e.embedText(ctx, modelcfg.DocumentText(text))
}

func (e *Embedder) embedText(ctx context.Context, text string) ([]float32, error) {
	if err := modelcfg.ValidateInput(text); err != nil {
		return nil, err
	}
	// Checking that the server is ready costs an embedding request of its
	// own, which a command that embeds one query would pay on every run. When
	// the server's process is up, this request is the check instead.
	probing := e.requestChecksServer()
	if !probing {
		if err := e.ensureServer(); err != nil {
			return nil, err
		}
	}

	e.totalRequests.Add(1)

	if cached := e.cache.Get(text); cached != nil {
		e.cacheHits.Add(1)
		return cached, nil
	}

	var embedding []float32
	var err error
	if probing {
		embedding, err = e.checkServerWith(ctx, text)
	} else {
		embedding, err = e.callLlamaCpp(ctx, text)
	}
	if err != nil {
		e.errors.Add(1)
		return nil, err
	}

	e.cache.Set(text, embedding)
	return embedding, nil
}

// checkServerWith embeds text as the readiness check of the managed server.
// The server has as long to answer as the readiness check gives it. If it
// does not, it is checked as any other request would check it, which restarts
// a server that is not ready, and asked again.
func (e *Embedder) checkServerWith(ctx context.Context, text string) ([]float32, error) {
	checkCtx, cancel := context.WithTimeout(ctx, e.serverCheckTimeout)
	embedding, err := e.callLlamaCpp(checkCtx, text)
	cancel()
	if err != nil && ctx.Err() == nil {
		if startErr := e.ensureServer(); startErr != nil {
			return nil, startErr
		}
		embedding, err = e.callLlamaCpp(ctx, text)
	}
	if err == nil {
		// The answer shows the server is ready: no later request checks.
		e.startOnce.Do(func() {})
		e.serverChecked.Store(true)
	}
	return embedding, err
}

// requestChecksServer reports whether the embedding request about to be sent
// can stand in for the readiness check of the managed server: no check has
// run yet, and the server's process is up with the current launch arguments.
func (e *Embedder) requestChecksServer() bool {
	if !e.autoStart || e.serverMgr == nil || e.serverChecked.Load() {
		return false
	}
	return e.serverMgr.IsLaunched()
}

// ensureServer starts the embedding server if auto-start is enabled.
func (e *Embedder) ensureServer() error {
	if !e.autoStart || e.serverMgr == nil {
		return nil
	}

	e.startOnce.Do(func() {
		defer e.serverChecked.Store(true)
		if !e.serverMgr.IsReady() {
			// Emit event if eventBox is configured
			if e.eventBox != nil {
				e.eventBox.Set(util.EvtServerStarting, nil)
			}

			fmt.Fprintln(os.Stderr, "Starting embedding server...")
			e.startError = e.serverMgr.Start()

			if e.startError == nil {
				fmt.Fprintln(os.Stderr, "Embedding server started")
				if e.eventBox != nil {
					e.eventBox.Set(util.EvtServerReady, nil)
				}
			} else {
				if e.eventBox != nil {
					e.eventBox.Set(util.EvtServerError, e.startError)
				}
			}
		}
	})

	return e.startError
}

// EmbedBatch generates unprefixed embeddings for compatibility.
func (e *Embedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	return e.embedBatch(ctx, texts)
}

// EmbedQueryBatch generates retrieval query embeddings in one request.
func (e *Embedder) EmbedQueryBatch(ctx context.Context, texts []string) ([][]float32, error) {
	prefixed := make([]string, len(texts))
	for i, text := range texts {
		prefixed[i] = modelcfg.QueryText(text)
	}
	return e.embedBatch(ctx, prefixed)
}

// EmbedDocuments generates retrieval document embeddings in one request.
func (e *Embedder) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	prefixed := make([]string, len(texts))
	for i, text := range texts {
		prefixed[i] = modelcfg.DocumentText(text)
	}
	return e.embedBatch(ctx, prefixed)
}

func (e *Embedder) embedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	for _, text := range texts {
		if err := modelcfg.ValidateInput(text); err != nil {
			return nil, err
		}
	}
	if err := e.ensureServer(); err != nil {
		return nil, err
	}

	results := make([][]float32, len(texts))
	uncachedIndices := make([]int, 0, len(texts))
	uncachedTexts := make([]string, 0, len(texts))

	for i, text := range texts {
		if cached := e.cache.Get(text); cached != nil {
			results[i] = cached
			e.cacheHits.Add(1)
		} else {
			uncachedIndices = append(uncachedIndices, i)
			uncachedTexts = append(uncachedTexts, text)
		}
	}

	// If all cached, return early
	if len(uncachedTexts) == 0 {
		return results, nil
	}

	// Try true batch API first (single request for all texts)
	embeddings, err := e.callLlamaCppBatch(ctx, uncachedTexts)
	if err != nil {
		// Fall back to individual requests if batch fails
		return e.embedBatchFallback(ctx, texts)
	}

	// Store results and cache them
	for i, idx := range uncachedIndices {
		results[idx] = embeddings[i]
		e.cache.Set(uncachedTexts[i], embeddings[i])
	}

	return results, nil
}

// callLlamaCppBatch sends multiple texts in a single request
func (e *Embedder) callLlamaCppBatch(ctx context.Context, texts []string) ([][]float32, error) {
	reqBody, err := json.Marshal(llamaCppBatchRequest{Content: texts})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, "POST",
		e.endpoint+"/embedding", bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := e.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("llama.cpp batch request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("llama.cpp returned status %d: %s", resp.StatusCode, string(body))
	}

	// Parse batch response - array of embedding results
	var batchResult []llamaCppResponseItem
	if err := jsonv2.UnmarshalRead(resp.Body, &batchResult); err != nil {
		return nil, fmt.Errorf("failed to parse batch response: %w", err)
	}

	if len(batchResult) != len(texts) {
		return nil, fmt.Errorf("batch response count mismatch: got %d, expected %d", len(batchResult), len(texts))
	}

	results := make([][]float32, len(texts))
	for _, item := range batchResult {
		if item.Index >= len(texts) || len(item.Embedding) == 0 {
			return nil, fmt.Errorf("invalid batch response item: index=%d", item.Index)
		}
		results[item.Index] = item.Embedding[0]
	}

	return results, nil
}

// embedBatchFallback uses concurrent individual requests as fallback
func (e *Embedder) embedBatchFallback(ctx context.Context, texts []string) ([][]float32, error) {
	results := make([][]float32, len(texts))
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error

	// Semaphore for concurrency control
	sem := make(chan struct{}, 8)

	for i, text := range texts {
		i, text := i, text // Capture loop variables
		wg.Go(func() {
			sem <- struct{}{}
			defer func() { <-sem }()

			emb, err := e.embedText(ctx, text)
			if err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
				return
			}

			mu.Lock()
			results[i] = emb
			mu.Unlock()
		})
	}

	wg.Wait()

	if firstErr != nil {
		return nil, firstErr
	}

	return results, nil
}

type llamaCppRequest struct {
	Content string `json:"content"`
}

// llamaCppBatchRequest supports sending multiple texts in one request
type llamaCppBatchRequest struct {
	Content []string `json:"content"`
}

// llamaCppResponse handles both formats:
// - Array format: [{"index": 0, "embedding": [[...]]}]
// - Object format: {"embedding": [...]}
type llamaCppResponseItem struct {
	Index     int         `json:"index"`
	Embedding [][]float32 `json:"embedding"` // Nested array in new format
}

func (e *Embedder) callLlamaCpp(ctx context.Context, text string) ([]float32, error) {
	reqBody, err := json.Marshal(llamaCppRequest{Content: text})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, "POST",
		e.endpoint+"/embedding", bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := e.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("llama.cpp request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("llama.cpp returned status %d: %s", resp.StatusCode, string(body))
	}

	// Read raw response
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response: %w", err)
	}

	// Try array format first (new llama.cpp format)
	var arrayResult []llamaCppResponseItem
	if err := json.Unmarshal(body, &arrayResult); err == nil && len(arrayResult) > 0 {
		if len(arrayResult[0].Embedding) > 0 {
			return arrayResult[0].Embedding[0], nil
		}
	}

	// Try simple object format
	var objectResult struct {
		Embedding []float32 `json:"embedding"`
	}
	if err := json.Unmarshal(body, &objectResult); err == nil && len(objectResult.Embedding) > 0 {
		return objectResult.Embedding, nil
	}

	return nil, fmt.Errorf("failed to parse embedding response: %s", string(body[:min(100, len(body))]))
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Stats returns embedder statistics.
func (e *Embedder) Stats() (total, hits, errors int64) {
	return e.totalRequests.Load(), e.cacheHits.Load(), e.errors.Load()
}

// Cache is a simple LRU-ish cache for embeddings.
type Cache struct {
	mu       sync.RWMutex
	data     map[string][]float32
	maxSize  int
	hitCount atomic.Int64
}

func NewCache(maxSize int) *Cache {
	return &Cache{
		data:    make(map[string][]float32),
		maxSize: maxSize,
	}
}

func (c *Cache) Get(key string) []float32 {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if v, ok := c.data[key]; ok {
		c.hitCount.Add(1)
		return v
	}
	return nil
}

func (c *Cache) Set(key string, value []float32) {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Simple eviction: clear half when full
	if len(c.data) >= c.maxSize {
		count := 0
		for k := range c.data {
			delete(c.data, k)
			count++
			if count >= c.maxSize/2 {
				break
			}
		}
	}

	c.data[key] = value
}

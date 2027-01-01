package conv

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"unicode"
	"unicode/utf8"
	"unsafe"
)

// The recall index ranks turns with the words of their context. A question
// asked weeks later names its subject, but the turn that answers it often does
// not: the subject is in the prompt that opened the exchange, in the message
// that closed it, or in what the session was about. So every turn is scored
// with BM25 at three levels, and the scores are added:
//
//	turn      its own prompt and assistant message
//	exchange  the opening prompt, the closing message and the messages between
//	session   the first prompt and every later prompt
//
// The index is one read-only file next to the database, built from the stored
// turns without a model and memory-mapped by readers. It holds the postings
// of the three levels, so a query reads a few byte ranges and adds numbers:
// no SQL, no model, and a cost that grows with the postings of the query's
// terms rather than with the text of the turns. It also holds where each
// exchange and session starts, so recall can tell which turns frame a match
// and read only those.
const (
	convRecallIndexFileName = "recall_index.bin"
	recallIndexMagic        = "SGRECALL"
	// recallIndexVersion changes when the file layout or the indexed text
	// changes; readers ignore files of another version.
	recallIndexVersion = 2

	recallLevelTurn     = 0
	recallLevelExchange = 1
	recallLevelSession  = 2

	recallBM25K1 = 1.2
	recallBM25B  = 0.75
	// Weights of the exchange and session scores relative to the turn score.
	recallExchangeWeight = 0.5
	recallSessionWeight  = 0.25
	// An exchange counts a term in its opening prompt or closing message
	// twice, and in the messages between them half. Frequencies are stored
	// in units of recallExchangeUnit so they stay whole numbers.
	recallExchangeUnit = 0.5
	recallPromptUnits  = 4
	recallClosingUnits = 4
	recallMiddleUnits  = 1
	// With an embedding of the question, a candidate's lexical score is
	// multiplied by exp(recallSemanticWeight * cosine similarity). The
	// embedding so reweighs lexical evidence in proportion to it: the
	// similarities of one question's candidates lie within about 0.3 of each
	// other, so the most similar candidate gains about a factor of 2 on the
	// least similar. A turn thus needs words of the question to rank well,
	// which matters where the embedding model is poor, as on text in a
	// language it was not trained on: adding the similarity to a normalized
	// lexical score instead found fewer answers than no embedding there.
	recallSemanticWeight = 2.5
	// recallCandidates is how many turns the lexical ranking hands to the
	// semantic one. Beyond these, a turn cannot reach recall's few matches.
	recallCandidates = 200

	recallSessionFirstPromptBytes = 4000
	recallSessionPromptBytes      = 600
	recallMaxQueryTerms           = 64
	// Longer tokens are hashes and encoded data; they count toward a
	// document's length but are not indexed.
	recallMaxTokenBytes = 64

	recallHeaderBytes   = 48
	recallTermMetaBytes = 32

	// Turn flags: whether the turn has a prompt and an assistant message.
	recallTurnHasPrompt    = 1
	recallTurnHasAssistant = 2
)

// Sections of the index file, in file order.
const (
	recallSectionSessionIDOffsets = iota
	recallSectionSessionIDs
	recallSectionProjectOffsets
	recallSectionProjects
	recallSectionSessionFirstExchange
	recallSectionExchangeSession
	recallSectionExchangeFirstTurn
	recallSectionTurnExchange
	recallSectionTurnIndex
	recallSectionTurnFlags
	recallSectionTurnNorms
	recallSectionExchangeNorms
	recallSectionSessionNorms
	recallSectionTermOffsets
	recallSectionTerms
	recallSectionTermMeta
	recallSectionPostings
	recallSectionCount
)

// ErrRecallIndexUnavailable reports that the recall index is missing, was
// written by another sgrep version, or is older than the stored turns.
// Indexing rebuilds it.
var ErrRecallIndexUnavailable = errors.New("conversation recall index is unavailable")

var errRecallIndexCorrupt = errors.New("conversation recall index is corrupt")

// recallStopwords are query words too common to rank by.
var recallStopwords = func() map[string]struct{} {
	words := strings.Fields(`a an the in on at to for of with by from as and or but is are was were be
		have has had do does did how what where when why which find show get list it its this that
		these those there their they them he she his her we our you your i me my not no so if then
		than into over about after before during while`)
	set := make(map[string]struct{}, len(words))
	for _, word := range words {
		set[word] = struct{}{}
	}
	return set
}()

// recallUnspaced reports whether r belongs to a script whose words are not
// the runs between spaces: Chinese, Japanese, Thai, Lao, Khmer and Burmese,
// which write no spaces between words, and Korean, which attaches particles
// to them.
func recallUnspaced(r rune) bool {
	if r < 0x0E00 {
		return false
	}
	// The long vowel marks of kana are letters of no script.
	if r == 0x30FC || r == 0xFF70 {
		return true
	}
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul,
		unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar)
}

// recallTokens calls emit with each token of text, lowercased. A token is a
// run of letters and digits with the marks that follow them. In a script
// that recallUnspaced reports, such a run is a phrase or a sentence, which no
// question repeats. There every two adjacent characters are a token, as in
// the bigram analyzers search engines use for Chinese and Japanese, and a
// character with no such neighbor is a token by itself. emit must not keep
// the slice, which is reused.
func recallTokens(text string, buf []byte, emit func(token []byte)) []byte {
	buf = buf[:0]
	var (
		pair     [2 * utf8.UTFMax]byte
		previous rune // the last character of an unspaced script, if a run of them is open
		paired   bool // previous already ended a pair
	)
	// endRun closes a run of an unspaced script.
	endRun := func() {
		if previous != 0 && !paired {
			emit(pair[:utf8.EncodeRune(pair[:], previous)])
		}
		previous, paired = 0, false
	}
	for i := 0; i < len(text); {
		c := text[i]
		if c < utf8.RuneSelf {
			i++
			if c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
				if previous != 0 {
					endRun()
				}
				buf = append(buf, c)
				continue
			}
		} else {
			r, size := utf8.DecodeRuneInString(text[i:])
			i += size
			if recallUnspaced(r) {
				if len(buf) > 0 {
					emit(buf)
					buf = buf[:0]
				}
				if previous != 0 {
					n := utf8.EncodeRune(pair[:], previous)
					emit(pair[:n+utf8.EncodeRune(pair[n:], r)])
					paired = true
				}
				previous = r
				continue
			}
			if unicode.IsMark(r) {
				// A mark belongs to the letter before it: the vowel signs of
				// Indic scripts and the accents of decomposed text.
				if len(buf) > 0 {
					buf = utf8.AppendRune(buf, r)
				}
				if len(buf) > 0 || previous != 0 {
					continue
				}
			} else if unicode.IsLetter(r) || unicode.IsNumber(r) {
				if previous != 0 {
					endRun()
				}
				buf = utf8.AppendRune(buf, unicode.ToLower(r))
				continue
			}
		}
		if len(buf) > 0 {
			emit(buf)
			buf = buf[:0]
		}
		if previous != 0 {
			endRun()
		}
	}
	if len(buf) > 0 {
		emit(buf)
	}
	endRun()
	return buf
}

// recallStem stems an English word in place; tokens with digits or other
// scripts are terms as they are.
func recallStem(token []byte) []byte {
	for _, c := range token {
		if c < 'a' || c > 'z' {
			return token
		}
	}
	return porterStem(token)
}

// recallQueryTerms returns the terms a question is ranked by: its tokens
// without stopwords and single letters, stemmed, each once. Numbers stay,
// since they name pull requests, issues and dates.
func recallQueryTerms(query string) []string {
	var terms []string
	seen := make(map[string]struct{})
	recallTokens(query, nil, func(token []byte) {
		if len(terms) == recallMaxQueryTerms || len(token) > recallMaxTokenBytes {
			return
		}
		numeric := true
		for _, r := range string(token) {
			if !unicode.IsNumber(r) {
				numeric = false
				break
			}
		}
		if !numeric {
			if _, stop := recallStopwords[string(token)]; stop || utf8.RuneCount(token) < 2 {
				return
			}
		}
		term := string(recallStem(token))
		if _, ok := seen[term]; ok {
			return
		}
		seen[term] = struct{}{}
		terms = append(terms, term)
	})
	return terms
}

// truncateBytes cuts value to at most limit bytes at a rune boundary.
func truncateBytes(value string, limit int) string {
	if len(value) <= limit {
		return value
	}
	for limit > 0 && !utf8.RuneStart(value[limit]) {
		limit--
	}
	return value[:limit]
}

// recallBuildTerm holds one term's postings while the index is built. A
// posting is the document number, as the difference from the previous one,
// and the term's weighted frequency in the document, both as varints.
type recallBuildTerm struct {
	text     string
	postings [3][]byte
	last     [3]uint32
	count    [3]uint32
}

type recallBuilder struct {
	rawIDs  map[string]uint32 // token as written, lowercased -> term
	termIDs map[string]uint32 // stemmed token -> term
	terms   []recallBuildTerm
	// Weighted frequency of each term in the document being built at each
	// level, and the terms that have one.
	frequency [3][]uint32
	touched   [3][]uint32

	token, stem                   []byte
	userTerms, assistantTerms     []uint32
	promptTerms                   []uint32
	sessionIDs, sessionProjects   []string
	exchangeSession, turnExchange []uint32
	turnIndex                     []uint32
	// The first exchange of each session and the first turn of each exchange.
	sessionFirstExchange, exchangeFirstTurn []uint32
	turnFlags                               []byte
	lengths                                 [3][]uint32
}

func newRecallBuilder() *recallBuilder {
	return &recallBuilder{rawIDs: make(map[string]uint32), termIDs: make(map[string]uint32)}
}

// analyze appends the terms of text to terms and returns them with the number
// of tokens in text.
func (b *recallBuilder) analyze(text string, terms []uint32) ([]uint32, int) {
	tokens := 0
	b.token = recallTokens(text, b.token, func(token []byte) {
		tokens++
		if len(token) > recallMaxTokenBytes {
			return
		}
		id, ok := b.rawIDs[string(token)]
		if !ok {
			b.stem = recallStem(append(b.stem[:0], token...))
			id, ok = b.termIDs[string(b.stem)]
			if !ok {
				id = uint32(len(b.terms))
				text := string(b.stem)
				b.termIDs[text] = id
				b.terms = append(b.terms, recallBuildTerm{text: text})
				for level := range b.frequency {
					b.frequency[level] = append(b.frequency[level], 0)
				}
			}
			b.rawIDs[string(token)] = id
		}
		terms = append(terms, id)
	})
	return terms, tokens
}

// count adds terms, each weighing units, to the document being built at level.
func (b *recallBuilder) count(level int, terms []uint32, units uint32) {
	frequency := b.frequency[level]
	for _, id := range terms {
		if frequency[id] == 0 {
			b.touched[level] = append(b.touched[level], id)
		}
		frequency[id] += units
	}
}

// finish writes the postings of the document being built at level as document
// number doc with length tokens.
func (b *recallBuilder) finish(level int, doc uint32, tokens int) {
	frequency := b.frequency[level]
	for _, id := range b.touched[level] {
		term := &b.terms[id]
		term.postings[level] = binary.AppendUvarint(term.postings[level], uint64(doc-term.last[level]))
		term.postings[level] = binary.AppendUvarint(term.postings[level], uint64(frequency[id]))
		term.last[level] = doc
		term.count[level]++
		frequency[id] = 0
	}
	b.touched[level] = b.touched[level][:0]
	b.lengths[level] = append(b.lengths[level], uint32(min(tokens, math.MaxUint32)))
}

// addSession indexes one session's turns, which must be in turn order.
// Sessions must be added in the order of their IDs.
func (b *recallBuilder) addSession(id, project string, turns []Turn) {
	session := uint32(len(b.sessionIDs))
	b.sessionIDs = append(b.sessionIDs, id)
	b.sessionProjects = append(b.sessionProjects, project)
	b.sessionFirstExchange = append(b.sessionFirstExchange, uint32(len(b.exchangeSession)))
	sessionTokens := 0
	hasFirstPrompt := false
	for start := 0; start < len(turns); {
		_, end := exchangeBounds(turns, start)
		exchange := uint32(len(b.exchangeSession))
		b.exchangeSession = append(b.exchangeSession, session)
		b.exchangeFirstTurn = append(b.exchangeFirstTurn, uint32(len(b.turnExchange)))
		exchangeTokens := 0
		for position := start; position <= end; position++ {
			turn := turns[position]
			var userTokens, assistantTokens int
			b.userTerms, userTokens = b.analyze(turn.UserContent, b.userTerms[:0])
			b.assistantTerms, assistantTokens = b.analyze(turn.AssistContent, b.assistantTerms[:0])

			doc := uint32(len(b.turnExchange))
			b.turnExchange = append(b.turnExchange, exchange)
			b.turnIndex = append(b.turnIndex, uint32(turn.Index))
			prompt := strings.TrimSpace(turn.UserContent)
			var flags byte
			if prompt != "" {
				flags |= recallTurnHasPrompt
			}
			if strings.TrimSpace(turn.AssistContent) != "" {
				flags |= recallTurnHasAssistant
			}
			b.turnFlags = append(b.turnFlags, flags)
			b.count(recallLevelTurn, b.userTerms, 1)
			b.count(recallLevelTurn, b.assistantTerms, 1)
			b.finish(recallLevelTurn, doc, userTokens+assistantTokens)

			if position == start {
				b.count(recallLevelExchange, b.userTerms, recallPromptUnits)
				exchangeTokens += userTokens
			}
			units := uint32(recallMiddleUnits)
			if position == end {
				units = recallClosingUnits
			}
			b.count(recallLevelExchange, b.assistantTerms, units)
			exchangeTokens += assistantTokens

			if prompt != "" {
				if !hasFirstPrompt {
					hasFirstPrompt = true
					var tokens int
					b.promptTerms, tokens = b.analyze(truncateBytes(prompt, recallSessionFirstPromptBytes), b.promptTerms[:0])
					b.count(recallLevelSession, b.promptTerms, 1)
					sessionTokens += tokens
				}
				terms, tokens := b.userTerms, userTokens
				if len(prompt) > recallSessionPromptBytes {
					b.promptTerms, tokens = b.analyze(truncateBytes(prompt, recallSessionPromptBytes), b.promptTerms[:0])
					terms = b.promptTerms
				}
				b.count(recallLevelSession, terms, 1)
				sessionTokens += tokens
			}
		}
		b.finish(recallLevelExchange, exchange, exchangeTokens)
		start = end + 1
	}
	b.finish(recallLevelSession, session, sessionTokens)
}

// recallNorms returns, for each document length, BM25's length normalization
// k1 * (1 - b + b * length / average length).
func recallNorms(lengths []uint32) []float32 {
	var total float64
	for _, length := range lengths {
		total += float64(length)
	}
	average := 1.0
	if len(lengths) > 0 && total > 0 {
		average = total / float64(len(lengths))
	}
	norms := make([]float32, len(lengths))
	for i, length := range lengths {
		norms[i] = float32(recallBM25K1 * (1 - recallBM25B + recallBM25B*float64(length)/average))
	}
	return norms
}

// write stores the index at path for the given conversation generation.
func (b *recallBuilder) write(path string, generation int64) (err error) {
	order := make([]uint32, len(b.terms))
	for i := range order {
		order[i] = uint32(i)
	}
	slices.SortFunc(order, func(x, y uint32) int { return strings.Compare(b.terms[x].text, b.terms[y].text) })

	offsets := func(values []string) ([]uint32, error) {
		out := make([]uint32, len(values)+1)
		total := 0
		for i, value := range values {
			total += len(value)
			if total > math.MaxUint32 {
				return nil, fmt.Errorf("recall index text section exceeds 4 GiB")
			}
			out[i+1] = uint32(total)
		}
		return out, nil
	}
	termTexts := make([]string, len(order))
	for i, id := range order {
		termTexts[i] = b.terms[id].text
	}
	sessionIDOffsets, err := offsets(b.sessionIDs)
	if err != nil {
		return err
	}
	projectOffsets, err := offsets(b.sessionProjects)
	if err != nil {
		return err
	}
	termOffsets, err := offsets(termTexts)
	if err != nil {
		return err
	}

	var postingBytes uint64
	termMeta := make([]byte, 0, len(order)*recallTermMetaBytes)
	for _, id := range order {
		term := &b.terms[id]
		termMeta = binary.LittleEndian.AppendUint64(termMeta, postingBytes)
		for level := range term.postings {
			termMeta = binary.LittleEndian.AppendUint32(termMeta, term.count[level])
		}
		for level := range term.postings {
			if len(term.postings[level]) > math.MaxUint32 {
				return fmt.Errorf("recall index postings of one term exceed 4 GiB")
			}
			termMeta = binary.LittleEndian.AppendUint32(termMeta, uint32(len(term.postings[level])))
			postingBytes += uint64(len(term.postings[level]))
		}
	}

	file, err := os.CreateTemp(filepath.Dir(path), ".recall_index-*.bin")
	if err != nil {
		return fmt.Errorf("create recall index staging file: %w", err)
	}
	staging := file.Name()
	defer func() {
		if err != nil {
			_ = file.Close()
			_ = os.Remove(staging)
		}
	}()
	w := bufio.NewWriterSize(file, 1<<20)

	uint32Bytes := func(values []uint32) uint64 { return 4 * uint64(len(values)) }
	stringBytes := func(values []string) uint64 {
		var total uint64
		for _, value := range values {
			total += uint64(len(value))
		}
		return total
	}
	// Each list of first positions ends with the position after the last.
	sessionFirstExchange := append(slices.Clone(b.sessionFirstExchange), uint32(len(b.exchangeSession)))
	exchangeFirstTurn := append(slices.Clone(b.exchangeFirstTurn), uint32(len(b.turnExchange)))
	sizes := [recallSectionCount]uint64{
		recallSectionSessionIDOffsets:     uint32Bytes(sessionIDOffsets),
		recallSectionSessionIDs:           stringBytes(b.sessionIDs),
		recallSectionProjectOffsets:       uint32Bytes(projectOffsets),
		recallSectionProjects:             stringBytes(b.sessionProjects),
		recallSectionSessionFirstExchange: uint32Bytes(sessionFirstExchange),
		recallSectionExchangeSession:      uint32Bytes(b.exchangeSession),
		recallSectionExchangeFirstTurn:    uint32Bytes(exchangeFirstTurn),
		recallSectionTurnExchange:         uint32Bytes(b.turnExchange),
		recallSectionTurnIndex:            uint32Bytes(b.turnIndex),
		recallSectionTurnFlags:            uint64(len(b.turnFlags)),
		recallSectionTurnNorms:            uint32Bytes(b.lengths[recallLevelTurn]),
		recallSectionExchangeNorms:        uint32Bytes(b.lengths[recallLevelExchange]),
		recallSectionSessionNorms:         uint32Bytes(b.lengths[recallLevelSession]),
		recallSectionTermOffsets:          uint32Bytes(termOffsets),
		recallSectionTerms:                stringBytes(termTexts),
		recallSectionTermMeta:             uint64(len(termMeta)),
		recallSectionPostings:             postingBytes,
	}
	// Header, then the section table, then the sections, each starting at a
	// multiple of eight bytes so readers can use its numbers in place.
	header := make([]byte, 0, recallHeaderBytes+16*recallSectionCount)
	header = append(header, recallIndexMagic...)
	header = binary.LittleEndian.AppendUint32(header, recallIndexVersion)
	header = binary.LittleEndian.AppendUint32(header, recallSectionCount)
	header = binary.LittleEndian.AppendUint64(header, uint64(generation))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.sessionIDs)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.exchangeSession)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.turnExchange)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(order)))
	header = binary.LittleEndian.AppendUint64(header, 0)
	position := uint64(recallHeaderBytes + 16*recallSectionCount)
	for _, size := range sizes {
		header = binary.LittleEndian.AppendUint64(header, position)
		header = binary.LittleEndian.AppendUint64(header, size)
		position += (size + 7) &^ 7
	}
	if _, err = w.Write(header); err != nil {
		return err
	}

	var padding [8]byte
	pad := func(size uint64) error {
		_, err := w.Write(padding[:(8-size%8)%8])
		return err
	}
	writeUint32s := func(values []uint32) error {
		var buf [4]byte
		for _, value := range values {
			binary.LittleEndian.PutUint32(buf[:], value)
			if _, err := w.Write(buf[:]); err != nil {
				return err
			}
		}
		return pad(uint32Bytes(values))
	}
	writeFloat32s := func(values []float32) error {
		var buf [4]byte
		for _, value := range values {
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(value))
			if _, err := w.Write(buf[:]); err != nil {
				return err
			}
		}
		return pad(4 * uint64(len(values)))
	}
	writeStrings := func(values []string) error {
		for _, value := range values {
			if _, err := w.WriteString(value); err != nil {
				return err
			}
		}
		return pad(stringBytes(values))
	}
	steps := []func() error{
		func() error { return writeUint32s(sessionIDOffsets) },
		func() error { return writeStrings(b.sessionIDs) },
		func() error { return writeUint32s(projectOffsets) },
		func() error { return writeStrings(b.sessionProjects) },
		func() error { return writeUint32s(sessionFirstExchange) },
		func() error { return writeUint32s(b.exchangeSession) },
		func() error { return writeUint32s(exchangeFirstTurn) },
		func() error { return writeUint32s(b.turnExchange) },
		func() error { return writeUint32s(b.turnIndex) },
		func() error {
			if _, err := w.Write(b.turnFlags); err != nil {
				return err
			}
			return pad(uint64(len(b.turnFlags)))
		},
		func() error { return writeFloat32s(recallNorms(b.lengths[recallLevelTurn])) },
		func() error { return writeFloat32s(recallNorms(b.lengths[recallLevelExchange])) },
		func() error { return writeFloat32s(recallNorms(b.lengths[recallLevelSession])) },
		func() error { return writeUint32s(termOffsets) },
		func() error { return writeStrings(termTexts) },
		func() error {
			if _, err := w.Write(termMeta); err != nil {
				return err
			}
			return pad(uint64(len(termMeta)))
		},
		func() error {
			for _, id := range order {
				for _, postings := range b.terms[id].postings {
					if _, err := w.Write(postings); err != nil {
						return err
					}
				}
			}
			return pad(postingBytes)
		},
	}
	for _, step := range steps {
		if err = step(); err != nil {
			return err
		}
	}
	if err = w.Flush(); err != nil {
		return err
	}
	if err = file.Sync(); err != nil {
		return err
	}
	if err = file.Close(); err != nil {
		return err
	}
	if err = os.Rename(staging, path); err != nil {
		return fmt.Errorf("publish recall index: %w", err)
	}
	return nil
}

// recallIndex is a memory-mapped recall index file.
type recallIndex struct {
	data       []byte
	generation int64
	documents  [3]int // turns, exchanges, sessions

	sessionIDOffsets []uint32
	sessionIDs       []byte // sorted
	projectOffsets   []uint32
	projects         []byte
	// Sessions, exchanges and turns are numbered in file order, so a
	// session's exchanges and an exchange's turns are consecutive. Each list
	// of first positions has one more entry, the position after the last.
	sessionFirstExchange []uint32
	exchangeSession      []uint32
	exchangeFirstTurn    []uint32
	turnExchange         []uint32
	turnIndex            []uint32 // rising within a session
	turnFlags            []byte
	norms                [3][]float32
	termOffsets          []uint32
	terms                []byte
	termMeta             []byte
	postings             []byte
}

// openRecallIndex maps the index at path. It fails when the file is missing,
// has another version, or is not laid out as its header says.
func openRecallIndex(path string) (*recallIndex, error) {
	if binary.NativeEndian.Uint16([]byte{1, 0}) != 1 {
		return nil, fmt.Errorf("recall index needs a little-endian machine")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	stat, err := file.Stat()
	if err != nil {
		return nil, err
	}
	size := stat.Size()
	if size < recallHeaderBytes+16*recallSectionCount || size > math.MaxInt {
		return nil, errRecallIndexCorrupt
	}
	data, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("map recall index: %w", err)
	}
	index := &recallIndex{data: data}
	if err := index.parse(); err != nil {
		_ = index.close()
		return nil, err
	}
	return index, nil
}

func (x *recallIndex) close() error {
	if x.data == nil {
		return nil
	}
	data := x.data
	*x = recallIndex{}
	return syscall.Munmap(data)
}

func (x *recallIndex) parse() error {
	data := x.data
	if string(data[:8]) != recallIndexMagic ||
		binary.LittleEndian.Uint32(data[8:]) != recallIndexVersion ||
		binary.LittleEndian.Uint32(data[12:]) != recallSectionCount {
		return errRecallIndexCorrupt
	}
	x.generation = int64(binary.LittleEndian.Uint64(data[16:]))
	sessions := int(binary.LittleEndian.Uint32(data[24:]))
	exchanges := int(binary.LittleEndian.Uint32(data[28:]))
	turns := int(binary.LittleEndian.Uint32(data[32:]))
	terms := int(binary.LittleEndian.Uint32(data[36:]))
	x.documents = [3]int{turns, exchanges, sessions}

	var sections [recallSectionCount][]byte
	for i := range sections {
		entry := data[recallHeaderBytes+16*i:]
		offset, size := binary.LittleEndian.Uint64(entry), binary.LittleEndian.Uint64(entry[8:])
		if offset%8 != 0 || offset > uint64(len(data)) || size > uint64(len(data))-offset {
			return errRecallIndexCorrupt
		}
		sections[i] = data[offset : offset+size : offset+size]
	}
	uint32s := func(section, count int) ([]uint32, error) {
		raw := sections[section]
		if len(raw) != 4*count {
			return nil, errRecallIndexCorrupt
		}
		if count == 0 {
			return nil, nil
		}
		return unsafe.Slice((*uint32)(unsafe.Pointer(&raw[0])), count), nil
	}
	float32s := func(section, count int) ([]float32, error) {
		raw := sections[section]
		if len(raw) != 4*count {
			return nil, errRecallIndexCorrupt
		}
		if count == 0 {
			return nil, nil
		}
		return unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), count), nil
	}
	// offsetTable checks that offsets rise from zero to the length of text.
	offsetTable := func(section, count int, text []byte) ([]uint32, error) {
		offsets, err := uint32s(section, count+1)
		if err != nil {
			return nil, err
		}
		if offsets[0] != 0 || int(offsets[count]) != len(text) {
			return nil, errRecallIndexCorrupt
		}
		for i := 0; i < count; i++ {
			if offsets[i] > offsets[i+1] {
				return nil, errRecallIndexCorrupt
			}
		}
		return offsets, nil
	}

	var err error
	x.sessionIDs, x.projects, x.terms = sections[recallSectionSessionIDs], sections[recallSectionProjects], sections[recallSectionTerms]
	if x.sessionIDOffsets, err = offsetTable(recallSectionSessionIDOffsets, sessions, x.sessionIDs); err != nil {
		return err
	}
	if x.projectOffsets, err = offsetTable(recallSectionProjectOffsets, sessions, x.projects); err != nil {
		return err
	}
	if x.termOffsets, err = offsetTable(recallSectionTermOffsets, terms, x.terms); err != nil {
		return err
	}
	if x.sessionFirstExchange, err = uint32s(recallSectionSessionFirstExchange, sessions+1); err != nil {
		return err
	}
	if x.exchangeSession, err = uint32s(recallSectionExchangeSession, exchanges); err != nil {
		return err
	}
	if x.exchangeFirstTurn, err = uint32s(recallSectionExchangeFirstTurn, exchanges+1); err != nil {
		return err
	}
	if x.turnExchange, err = uint32s(recallSectionTurnExchange, turns); err != nil {
		return err
	}
	if x.turnIndex, err = uint32s(recallSectionTurnIndex, turns); err != nil {
		return err
	}
	if x.turnFlags = sections[recallSectionTurnFlags]; len(x.turnFlags) != turns {
		return errRecallIndexCorrupt
	}
	for level, section := range []int{recallSectionTurnNorms, recallSectionExchangeNorms, recallSectionSessionNorms} {
		if x.norms[level], err = float32s(section, x.documents[level]); err != nil {
			return err
		}
	}
	x.termMeta, x.postings = sections[recallSectionTermMeta], sections[recallSectionPostings]
	if len(x.termMeta) != terms*recallTermMetaBytes {
		return errRecallIndexCorrupt
	}
	// Searches follow these lists without further checks, so check them all
	// here: sessions sorted by ID, each holding consecutive exchanges, each
	// holding at least one consecutive turn, with rising turn indexes.
	if x.sessionFirstExchange[0] != 0 || int(x.sessionFirstExchange[sessions]) != exchanges ||
		x.exchangeFirstTurn[0] != 0 || int(x.exchangeFirstTurn[exchanges]) != turns {
		return errRecallIndexCorrupt
	}
	for session := 0; session < sessions; session++ {
		first, end := x.sessionFirstExchange[session], x.sessionFirstExchange[session+1]
		if first > end || int(end) > exchanges {
			return errRecallIndexCorrupt
		}
		if session > 0 && x.sessionID(uint32(session-1)) >= x.sessionID(uint32(session)) {
			return errRecallIndexCorrupt
		}
		for exchange := first; exchange < end; exchange++ {
			if int(x.exchangeSession[exchange]) != session {
				return errRecallIndexCorrupt
			}
		}
		firstTurn, endTurn := x.exchangeFirstTurn[first], x.exchangeFirstTurn[end]
		for turn := firstTurn + 1; turn < endTurn; turn++ {
			if x.turnIndex[turn-1] >= x.turnIndex[turn] {
				return errRecallIndexCorrupt
			}
		}
	}
	for exchange := 0; exchange < exchanges; exchange++ {
		first, end := x.exchangeFirstTurn[exchange], x.exchangeFirstTurn[exchange+1]
		if first >= end || int(end) > turns {
			return errRecallIndexCorrupt
		}
		for turn := first; turn < end; turn++ {
			if int(x.turnExchange[turn]) != exchange {
				return errRecallIndexCorrupt
			}
		}
	}
	return nil
}

func (x *recallIndex) sessionID(session uint32) string {
	return string(x.sessionIDs[x.sessionIDOffsets[session]:x.sessionIDOffsets[session+1]])
}

func (x *recallIndex) project(session uint32) string {
	return string(x.projects[x.projectOffsets[session]:x.projectOffsets[session+1]])
}

// sessionNumber finds a session by its ID.
func (x *recallIndex) sessionNumber(id string) (uint32, bool) {
	low, high := 0, x.documents[recallLevelSession]
	for low < high {
		middle := int(uint(low+high) >> 1)
		if x.sessionID(uint32(middle)) < id {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low < x.documents[recallLevelSession] && x.sessionID(uint32(low)) == id {
		return uint32(low), true
	}
	return 0, false
}

// sessionTurns returns the first turn of session and the turn after its last.
func (x *recallIndex) sessionTurns(session uint32) (first, end uint32) {
	return x.exchangeFirstTurn[x.sessionFirstExchange[session]], x.exchangeFirstTurn[x.sessionFirstExchange[session+1]]
}

// turnNumber finds the turn of session with the stored index turnIndex.
func (x *recallIndex) turnNumber(session uint32, turnIndex int) (uint32, bool) {
	first, end := x.sessionTurns(session)
	low, high := first, end
	for low < high {
		middle := low + (high-low)/2
		if int(x.turnIndex[middle]) < turnIndex {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low < end && int(x.turnIndex[low]) == turnIndex {
		return low, true
	}
	return 0, false
}

// frame appends the turns that frame a match on turn, with the match itself:
// the first and last turns of its exchange, and the first turn of the next
// exchange of the same session, which holds the next prompt.
func (x *recallIndex) frame(turn uint32, turns []uint32) []uint32 {
	exchange := x.turnExchange[turn]
	end := x.exchangeFirstTurn[exchange+1]
	turns = append(turns, x.exchangeFirstTurn[exchange], turn, end-1)
	if exchange+1 < x.sessionFirstExchange[x.exchangeSession[exchange]+1] {
		turns = append(turns, end)
	}
	return turns
}

// tail appends the last limit turns of session that have an assistant message.
func (x *recallIndex) tail(session uint32, limit int, turns []uint32) []uint32 {
	first, end := x.sessionTurns(session)
	for turn := end; turn > first && limit > 0; turn-- {
		if x.turnFlags[turn-1]&recallTurnHasAssistant != 0 {
			turns = append(turns, turn-1)
			limit--
		}
	}
	return turns
}

// term returns the number of term in the sorted dictionary.
func (x *recallIndex) term(term string) (int, bool) {
	low, high := 0, len(x.termOffsets)-1
	for low < high {
		middle := int(uint(low+high) >> 1)
		if string(x.terms[x.termOffsets[middle]:x.termOffsets[middle+1]]) < term {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low < len(x.termOffsets)-1 && string(x.terms[x.termOffsets[low]:x.termOffsets[low+1]]) == term {
		return low, true
	}
	return 0, false
}

// addScores adds one term's BM25 score at one level to scores: for each
// posting, idf * f * (k1 + 1) / (f + norm), where f is the weighted frequency.
func recallAddScores(postings []byte, count int, idf, unit float32, norms, scores []float32) error {
	doc := uint32(0)
	for ; count > 0; count-- {
		// Varints are almost always one byte; decode those in place.
		if len(postings) < 2 {
			return errRecallIndexCorrupt
		}
		delta := uint64(postings[0])
		if delta < 0x80 {
			postings = postings[1:]
		} else {
			var n int
			if delta, n = binary.Uvarint(postings); n <= 0 {
				return errRecallIndexCorrupt
			}
			postings = postings[n:]
		}
		if len(postings) == 0 {
			return errRecallIndexCorrupt
		}
		frequency := uint64(postings[0])
		if frequency < 0x80 {
			postings = postings[1:]
		} else {
			var n int
			if frequency, n = binary.Uvarint(postings); n <= 0 {
				return errRecallIndexCorrupt
			}
			postings = postings[n:]
		}
		if delta > uint64(len(scores)) || uint64(doc)+delta >= uint64(len(scores)) {
			return errRecallIndexCorrupt
		}
		doc += uint32(delta)
		f := float32(frequency) * unit
		scores[doc] += idf * f * (recallBM25K1 + 1) / (f + norms[doc])
	}
	return nil
}

var recallScorePool sync.Pool

// recallHit is a turn, by its number in the index, with its score.
type recallHit struct {
	turn  uint32
	score float32
}

// worse orders hits for the candidate heap: lower scores first, later turns
// first among equal scores.
func (h recallHit) worse(other recallHit) bool {
	if h.score != other.score {
		return h.score < other.score
	}
	return h.turn > other.turn
}

// search returns the limit best turns for terms, best first, among sessions
// whose project is within roots; no roots admits every session. A turn's
// score is its own BM25 score plus the weighted scores of its exchange and
// session, and only turns that match themselves are ranked.
func (x *recallIndex) search(terms []string, roots []string, limit int) ([]recallHit, error) {
	if limit <= 0 || x.documents[recallLevelTurn] == 0 {
		return nil, nil
	}
	// One score per turn, exchange and session, reused between searches.
	buffers, _ := recallScorePool.Get().(*[3][]float32)
	if buffers == nil {
		buffers = new([3][]float32)
	}
	defer recallScorePool.Put(buffers)
	var scores [3][]float32
	for level := range scores {
		if cap(buffers[level]) < x.documents[level] {
			buffers[level] = make([]float32, x.documents[level])
		}
		scores[level] = buffers[level][:x.documents[level]]
		clear(scores[level])
	}
	units := [3]float32{1, recallExchangeUnit, 1}
	matched := false
	for _, term := range terms {
		id, ok := x.term(term)
		if !ok {
			continue
		}
		meta := x.termMeta[id*recallTermMetaBytes:]
		offset := binary.LittleEndian.Uint64(meta)
		for level := range scores {
			count := int(binary.LittleEndian.Uint32(meta[8+4*level:]))
			size := uint64(binary.LittleEndian.Uint32(meta[20+4*level:]))
			if offset > uint64(len(x.postings)) || size > uint64(len(x.postings))-offset {
				return nil, errRecallIndexCorrupt
			}
			postings := x.postings[offset : offset+size]
			offset += size
			if count == 0 {
				continue
			}
			// FTS5's idf, floored so that a term in most documents still counts.
			documents := float64(x.documents[level])
			idf := math.Max(math.Log((documents-float64(count)+0.5)/(float64(count)+0.5)), 1e-6)
			if err := recallAddScores(postings, count, float32(idf), units[level], x.norms[level], scores[level]); err != nil {
				return nil, err
			}
			matched = matched || level == recallLevelTurn
		}
	}
	if !matched {
		return nil, nil
	}

	var allowed []bool
	if len(roots) > 0 {
		allowed = make([]bool, x.documents[recallLevelSession])
		for session := range allowed {
			allowed[session] = withinProjectRoots(x.project(uint32(session)), roots)
		}
	}
	// A min-heap of the best hits so far: its root is the worst of them.
	heap := make([]recallHit, 0, limit)
	for turn, own := range scores[recallLevelTurn] {
		if own <= 0 {
			continue
		}
		exchange := x.turnExchange[turn]
		session := x.exchangeSession[exchange]
		if allowed != nil && !allowed[session] {
			continue
		}
		hit := recallHit{
			turn:  uint32(turn),
			score: own + recallExchangeWeight*scores[recallLevelExchange][exchange] + recallSessionWeight*scores[recallLevelSession][session],
		}
		if len(heap) < limit {
			heap = append(heap, hit)
			for child := len(heap) - 1; child > 0; {
				parent := (child - 1) / 2
				if !heap[child].worse(heap[parent]) {
					break
				}
				heap[child], heap[parent] = heap[parent], heap[child]
				child = parent
			}
			continue
		}
		if !heap[0].worse(hit) {
			continue
		}
		heap[0] = hit
		for parent := 0; ; {
			child := 2*parent + 1
			if child >= len(heap) {
				break
			}
			if child+1 < len(heap) && heap[child+1].worse(heap[child]) {
				child++
			}
			if !heap[child].worse(heap[parent]) {
				break
			}
			heap[child], heap[parent] = heap[parent], heap[child]
			parent = child
		}
	}
	slices.SortFunc(heap, func(a, b recallHit) int {
		if b.worse(a) {
			return -1
		}
		return 1
	})
	return heap, nil
}

func (x *recallIndex) turnID(turn uint32) (sessionID string, turnIndex int, id string) {
	sessionID = x.sessionID(x.exchangeSession[x.turnExchange[turn]])
	turnIndex = int(x.turnIndex[turn])
	return sessionID, turnIndex, sessionID + ":" + strconv.Itoa(turnIndex)
}

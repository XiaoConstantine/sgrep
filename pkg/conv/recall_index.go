package conv

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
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
// The index is a set of read-only files next to the database, built from the
// stored turns without a model and memory-mapped by readers: segments, each
// holding some sessions, and a manifest that lists the segments which make up
// the index of one conversation generation. A segment holds the postings of
// the three levels, so a query reads a few byte ranges and adds numbers: no
// SQL, no model, and a cost that grows with the postings of the query's terms
// rather than with the text of the turns. It also holds where each exchange
// and session starts, so recall can tell which turns frame a match and read
// only those, and the text of its turns.
//
// When sessions change, they alone are indexed again, into a new segment,
// and the manifest marks their earlier copies dead. So bringing the index up
// to date costs what the changed sessions cost, not what the history costs.
// Scores are computed from the counts and lengths of the live sessions of all
// segments, which the manifest keeps exact, so they are the scores of a
// single index built from every stored turn, to the last bit.
const (
	convRecallIndexFileName = "recall_index.bin"
	convRecallLockFileName  = "recall_index.lock"
	recallIndexMagic        = "SGRECALL"
	recallSegmentMagic      = "SGRECSEG"
	// recallIndexVersion changes when the file layout or the indexed text
	// changes; readers ignore files of another version.
	recallIndexVersion = 3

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

	recallTermMetaBytes = 32
	// A segment starts with its magic, version, section count, ID, the
	// numbers of its sessions, exchanges, turns and terms, and the total
	// document length of each level, followed by the table of its sections.
	recallSegmentFixedBytes  = 64
	recallSegmentHeaderBytes = recallSegmentFixedBytes + 16*recallSectionCount
	// A manifest starts with its magic, version, segment count, generation,
	// and the numbers and total lengths of the live documents of each level.
	// It ends with a checksum of what precedes.
	recallManifestFixedBytes    = 72
	recallManifestSegmentBytes  = 32
	recallManifestChecksumBytes = 8

	// Turn flags: whether the turn has a prompt and an assistant message.
	recallTurnHasPrompt    = 1
	recallTurnHasAssistant = 2
)

// Sessions that change are indexed into a new segment, so small segments
// follow the first one, which holds most sessions. Each segment costs a query
// a lookup of its terms, and each dead session costs space, so segments are
// merged: the small ones into one when there are more than
// recallMaxSmallSegments of them, and all of them into one when the small
// ones hold more than recallSmallTurns turns and a quarter of the first
// one's live turns, or when the first one's dead turns outnumber half of its
// live ones. Merging indexes the text that the segments hold; it reads no
// database. Tests lower the numbers.
var (
	recallMaxSmallSegments = 8
	recallSmallTurns       = 4096
)

// Sections of a segment file, in file order. The text comes first because it
// is written as sessions are added.
const (
	recallSectionText = iota
	recallSectionTextOffsets
	recallSectionSessionIDOffsets
	recallSectionSessionIDs
	recallSectionProjectOffsets
	recallSectionProjects
	recallSectionSessionFirstExchange
	recallSectionExchangeSession
	recallSectionExchangeFirstTurn
	recallSectionTurnExchange
	recallSectionTurnIndex
	recallSectionTurnFlags
	recallSectionTurnLengths
	recallSectionExchangeLengths
	recallSectionSessionLengths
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

// recallBuildTerm holds one term's postings while a segment is built. A
// posting is the document number, as the difference from the previous one,
// and the term's weighted frequency in the document, both as varints.
type recallBuildTerm struct {
	text     string
	postings [3][]byte
	last     [3]uint32
	count    [3]uint32
}

// recallBuilder analyzes sessions into the tables of a segment and, when it
// has a file, writes the segment there.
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

	// The segment file, when the builder writes one. The text of each turn
	// goes to it as the turn is added, so a builder holds postings and
	// tables, not text. textOffsets holds where each turn's prompt and then
	// its assistant message start, and err the first error of writing text.
	file        *os.File
	w           *bufio.Writer
	textOffsets []uint64
	textBytes   uint64
	err         error
}

// newRecallBuilder returns a builder that analyzes sessions without writing
// a segment.
func newRecallBuilder() *recallBuilder {
	return &recallBuilder{rawIDs: make(map[string]uint32), termIDs: make(map[string]uint32)}
}

// newRecallSegmentBuilder returns a builder that writes a segment to a
// staging file in dir. The caller ends it with writeSegment or discard.
func newRecallSegmentBuilder(dir string) (*recallBuilder, error) {
	file, err := os.CreateTemp(dir, ".recall_index-*.seg.tmp")
	if err != nil {
		return nil, fmt.Errorf("create recall index staging file: %w", err)
	}
	b := newRecallBuilder()
	b.file = file
	b.w = bufio.NewWriterSize(file, 1<<20)
	// The header is written last, over this placeholder.
	_, b.err = b.w.Write(make([]byte, recallSegmentHeaderBytes))
	return b, nil
}

// discard removes the staging file of a builder that writes one.
func (b *recallBuilder) discard() {
	if b.file != nil {
		_ = b.file.Close()
		_ = os.Remove(b.file.Name())
		b.file, b.w = nil, nil
	}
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

// writeText appends text to the segment file.
func (b *recallBuilder) writeText(text string) {
	b.textOffsets = append(b.textOffsets, b.textBytes)
	if b.err == nil {
		_, b.err = b.w.WriteString(text)
	}
	b.textBytes += uint64(len(text))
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
			if b.w != nil {
				b.writeText(turn.UserContent)
				b.writeText(turn.AssistContent)
			}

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

// recallNorm returns BM25's length normalization of a document,
// k1 * (1 - b + b * length / average length).
func recallNorm(length uint32, average float64) float32 {
	return float32(recallBM25K1 * (1 - recallBM25B + recallBM25B*float64(length)/average))
}

// recallAverage returns the average length of documents that number count
// and are total long together, and 1 when there is nothing to average.
func recallAverage(total uint64, count int) float64 {
	if count > 0 && total > 0 {
		return float64(total) / float64(count)
	}
	return 1.0
}

// recallSegmentFile describes a segment file that a builder wrote.
type recallSegmentFile struct {
	id        uint64
	path      string // where the file is
	size      uint64
	documents [3]int    // turns, exchanges, sessions
	totals    [3]uint64 // total document length of each level
}

// recallSegmentName returns the file name of the segment with the given ID.
func recallSegmentName(id uint64) string {
	return fmt.Sprintf("recall_index.%016x.seg", id)
}

// writeSegment completes the builder's segment file and returns it. The file
// stays at its staging path.
func (b *recallBuilder) writeSegment() (segment *recallSegmentFile, err error) {
	defer func() {
		if err != nil {
			b.discard()
		}
	}()
	if b.err != nil {
		return nil, b.err
	}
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
		return nil, err
	}
	projectOffsets, err := offsets(b.sessionProjects)
	if err != nil {
		return nil, err
	}
	termOffsets, err := offsets(termTexts)
	if err != nil {
		return nil, err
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
				return nil, fmt.Errorf("recall index postings of one term exceed 4 GiB")
			}
			termMeta = binary.LittleEndian.AppendUint32(termMeta, uint32(len(term.postings[level])))
			postingBytes += uint64(len(term.postings[level]))
		}
	}

	uint32Bytes := func(values []uint32) uint64 { return 4 * uint64(len(values)) }
	stringBytes := func(values []string) uint64 {
		var total uint64
		for _, value := range values {
			total += uint64(len(value))
		}
		return total
	}
	// Each list of first positions ends with the position after the last.
	textOffsets := append(b.textOffsets, b.textBytes)
	sessionFirstExchange := append(slices.Clone(b.sessionFirstExchange), uint32(len(b.exchangeSession)))
	exchangeFirstTurn := append(slices.Clone(b.exchangeFirstTurn), uint32(len(b.turnExchange)))
	sizes := [recallSectionCount]uint64{
		recallSectionText:                 b.textBytes,
		recallSectionTextOffsets:          8 * uint64(len(textOffsets)),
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
		recallSectionTurnLengths:          uint32Bytes(b.lengths[recallLevelTurn]),
		recallSectionExchangeLengths:      uint32Bytes(b.lengths[recallLevelExchange]),
		recallSectionSessionLengths:       uint32Bytes(b.lengths[recallLevelSession]),
		recallSectionTermOffsets:          uint32Bytes(termOffsets),
		recallSectionTerms:                stringBytes(termTexts),
		recallSectionTermMeta:             uint64(len(termMeta)),
		recallSectionPostings:             postingBytes,
	}

	var idBytes [8]byte
	if _, err = rand.Read(idBytes[:]); err != nil {
		return nil, err
	}
	segment = &recallSegmentFile{
		id:        binary.LittleEndian.Uint64(idBytes[:]),
		path:      b.file.Name(),
		documents: [3]int{len(b.turnExchange), len(b.exchangeSession), len(b.sessionIDs)},
	}
	for level, lengths := range b.lengths {
		for _, length := range lengths {
			segment.totals[level] += uint64(length)
		}
	}
	// Header, then the section table, then the sections, each starting at a
	// multiple of eight bytes so readers can use its numbers in place.
	header := make([]byte, 0, recallSegmentHeaderBytes)
	header = append(header, recallSegmentMagic...)
	header = binary.LittleEndian.AppendUint32(header, recallIndexVersion)
	header = binary.LittleEndian.AppendUint32(header, recallSectionCount)
	header = binary.LittleEndian.AppendUint64(header, segment.id)
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.sessionIDs)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.exchangeSession)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(b.turnExchange)))
	header = binary.LittleEndian.AppendUint32(header, uint32(len(order)))
	for _, total := range segment.totals {
		header = binary.LittleEndian.AppendUint64(header, total)
	}
	position := uint64(recallSegmentHeaderBytes)
	for _, size := range sizes {
		header = binary.LittleEndian.AppendUint64(header, position)
		header = binary.LittleEndian.AppendUint64(header, size)
		position += (size + 7) &^ 7
	}
	segment.size = position

	w := b.w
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
	writeStrings := func(values []string) error {
		for _, value := range values {
			if _, err := w.WriteString(value); err != nil {
				return err
			}
		}
		return pad(stringBytes(values))
	}
	// The text is in the file already.
	steps := []func() error{
		func() error { return pad(b.textBytes) },
		func() error {
			var buf [8]byte
			for _, value := range textOffsets {
				binary.LittleEndian.PutUint64(buf[:], value)
				if _, err := w.Write(buf[:]); err != nil {
					return err
				}
			}
			return nil
		},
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
		func() error { return writeUint32s(b.lengths[recallLevelTurn]) },
		func() error { return writeUint32s(b.lengths[recallLevelExchange]) },
		func() error { return writeUint32s(b.lengths[recallLevelSession]) },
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
			return nil, err
		}
	}
	if err = w.Flush(); err != nil {
		return nil, err
	}
	if _, err = b.file.WriteAt(header, 0); err != nil {
		return nil, err
	}
	if err = recallSyncSegment(b.file); err != nil {
		return nil, err
	}
	if err = b.file.Close(); err != nil {
		return nil, err
	}
	b.file, b.w = nil, nil
	return segment, nil
}

// recallSegment is a memory-mapped segment file, with what the manifest says
// of it.
type recallSegment struct {
	data      []byte
	id        uint64
	documents [3]int    // turns, exchanges, sessions
	totals    [3]uint64 // total document length of each level

	// The prompt of turn t is the text between textOffsets[2t] and
	// textOffsets[2t+1], and its assistant message the text from there to
	// textOffsets[2t+2].
	text             []byte
	textOffsets      []uint64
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
	lengths              [3][]uint32
	termOffsets          []uint32
	terms                []byte
	termMeta             []byte
	postings             []byte

	// dead has a bit for each session that is no longer part of the index:
	// a later segment holds it as it is now, or it is not stored any more.
	// It is nil when every session is live. corrections holds, for each
	// term of the dead sessions, its number in the dictionary and how many
	// turns, exchanges and sessions among them hold it: four numbers a
	// term, in term order.
	dead        []byte
	deadCount   int
	corrections []uint32
}

// openRecallSegment maps the segment file at path. It fails when the file is
// missing, has another version, or is not laid out as its header says.
func openRecallSegment(path string) (*recallSegment, error) {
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
	if size < recallSegmentHeaderBytes || size > math.MaxInt {
		return nil, errRecallIndexCorrupt
	}
	data, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("map recall index segment: %w", err)
	}
	segment := &recallSegment{data: data}
	if err := segment.parse(); err != nil {
		_ = segment.close()
		return nil, err
	}
	return segment, nil
}

func (x *recallSegment) close() error {
	if x.data == nil {
		return nil
	}
	data := x.data
	*x = recallSegment{}
	return syscall.Munmap(data)
}

func (x *recallSegment) parse() error {
	data := x.data
	if string(data[:8]) != recallSegmentMagic ||
		binary.LittleEndian.Uint32(data[8:]) != recallIndexVersion ||
		binary.LittleEndian.Uint32(data[12:]) != recallSectionCount {
		return errRecallIndexCorrupt
	}
	x.id = binary.LittleEndian.Uint64(data[16:])
	sessions := int(binary.LittleEndian.Uint32(data[24:]))
	exchanges := int(binary.LittleEndian.Uint32(data[28:]))
	turns := int(binary.LittleEndian.Uint32(data[32:]))
	terms := int(binary.LittleEndian.Uint32(data[36:]))
	x.documents = [3]int{turns, exchanges, sessions}
	for level := range x.totals {
		x.totals[level] = binary.LittleEndian.Uint64(data[40+8*level:])
	}

	var sections [recallSectionCount][]byte
	for i := range sections {
		entry := data[recallSegmentFixedBytes+16*i:]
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
	x.text = sections[recallSectionText]
	if raw := sections[recallSectionTextOffsets]; len(raw) != 8*(2*turns+1) {
		return errRecallIndexCorrupt
	} else {
		// The offsets are checked where a turn's text is read.
		x.textOffsets = unsafe.Slice((*uint64)(unsafe.Pointer(&raw[0])), 2*turns+1)
	}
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
	for level, section := range []int{recallSectionTurnLengths, recallSectionExchangeLengths, recallSectionSessionLengths} {
		if x.lengths[level], err = uint32s(section, x.documents[level]); err != nil {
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
		if session > 0 && bytes.Compare(x.sessionIDBytes(uint32(session-1)), x.sessionIDBytes(uint32(session))) >= 0 {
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

func (x *recallSegment) sessionIDBytes(session uint32) []byte {
	return x.sessionIDs[x.sessionIDOffsets[session]:x.sessionIDOffsets[session+1]]
}

func (x *recallSegment) sessionID(session uint32) string {
	return string(x.sessionIDBytes(session))
}

func (x *recallSegment) project(session uint32) string {
	return string(x.projects[x.projectOffsets[session]:x.projectOffsets[session+1]])
}

// isDead reports whether session is no longer part of the index.
func (x *recallSegment) isDead(session uint32) bool {
	return x.dead != nil && x.dead[session>>3]&(1<<(session&7)) != 0
}

// sessionNumber finds a session by its ID, dead or live.
func (x *recallSegment) sessionNumber(id string) (uint32, bool) {
	low, high := 0, x.documents[recallLevelSession]
	for low < high {
		middle := int(uint(low+high) >> 1)
		if string(x.sessionIDBytes(uint32(middle))) < id {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low < x.documents[recallLevelSession] && string(x.sessionIDBytes(uint32(low))) == id {
		return uint32(low), true
	}
	return 0, false
}

// sessionTurns returns the first turn of session and the turn after its last.
func (x *recallSegment) sessionTurns(session uint32) (first, end uint32) {
	return x.exchangeFirstTurn[x.sessionFirstExchange[session]], x.exchangeFirstTurn[x.sessionFirstExchange[session+1]]
}

// turnNumber finds the turn of session with the stored index turnIndex.
func (x *recallSegment) turnNumber(session uint32, turnIndex int) (uint32, bool) {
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
func (x *recallSegment) frame(turn uint32, turns []uint32) []uint32 {
	exchange := x.turnExchange[turn]
	end := x.exchangeFirstTurn[exchange+1]
	turns = append(turns, x.exchangeFirstTurn[exchange], turn, end-1)
	if exchange+1 < x.sessionFirstExchange[x.exchangeSession[exchange]+1] {
		turns = append(turns, end)
	}
	return turns
}

// tail appends the last limit turns of session that have an assistant message.
func (x *recallSegment) tail(session uint32, limit int, turns []uint32) []uint32 {
	first, end := x.sessionTurns(session)
	for turn := end; turn > first && limit > 0; turn-- {
		if x.turnFlags[turn-1]&recallTurnHasAssistant != 0 {
			turns = append(turns, turn-1)
			limit--
		}
	}
	return turns
}

// turnText returns the prompt and the assistant message of turn as they are
// in the mapped file: they are valid until the segment is closed.
func (x *recallSegment) turnText(turn uint32) (user, assistant []byte, err error) {
	start, middle, end := x.textOffsets[2*turn], x.textOffsets[2*turn+1], x.textOffsets[2*turn+2]
	if start > middle || middle > end || end > uint64(len(x.text)) {
		return nil, nil, errRecallIndexCorrupt
	}
	return x.text[start:middle], x.text[middle:end], nil
}

// sessionInput returns a session as the builder takes it: its ID, project
// path and turns, appended to turns. The text of the turns is the mapped
// file's, so the turns are valid until the segment is closed.
func (x *recallSegment) sessionInput(session uint32, turns []Turn) (id, project string, _ []Turn, err error) {
	first, end := x.sessionTurns(session)
	for turn := first; turn < end; turn++ {
		user, assistant, err := x.turnText(turn)
		if err != nil {
			return "", "", nil, err
		}
		turns = append(turns, Turn{
			Index:         int(x.turnIndex[turn]),
			UserContent:   unsafe.String(unsafe.SliceData(user), len(user)),
			AssistContent: unsafe.String(unsafe.SliceData(assistant), len(assistant)),
		})
	}
	return x.sessionID(session), x.project(session), turns, nil
}

// sessionSize returns how many documents session has at each level and how
// long they are together.
func (x *recallSegment) sessionSize(session uint32) (documents [3]int, totals [3]uint64) {
	firstExchange, endExchange := x.sessionFirstExchange[session], x.sessionFirstExchange[session+1]
	firstTurn, endTurn := x.exchangeFirstTurn[firstExchange], x.exchangeFirstTurn[endExchange]
	documents = [3]int{int(endTurn - firstTurn), int(endExchange - firstExchange), 1}
	for _, length := range x.lengths[recallLevelTurn][firstTurn:endTurn] {
		totals[recallLevelTurn] += uint64(length)
	}
	for _, length := range x.lengths[recallLevelExchange][firstExchange:endExchange] {
		totals[recallLevelExchange] += uint64(length)
	}
	totals[recallLevelSession] = uint64(x.lengths[recallLevelSession][session])
	return documents, totals
}

// term returns the number of term in the sorted dictionary.
func (x *recallSegment) term(term string) (int, bool) {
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

// recallTermPostings is a term's postings in one segment.
type recallTermPostings struct {
	postings [3][]byte
	count    [3]int // documents that hold the term
	live     [3]int // those among them that belong to live sessions
}

// termPostings returns the postings of term, which are empty when the
// segment does not hold it.
func (x *recallSegment) termPostings(term string) (found recallTermPostings, err error) {
	id, ok := x.term(term)
	if !ok {
		return found, nil
	}
	meta := x.termMeta[id*recallTermMetaBytes:]
	offset := binary.LittleEndian.Uint64(meta)
	for level := range found.postings {
		count := int(binary.LittleEndian.Uint32(meta[8+4*level:]))
		size := uint64(binary.LittleEndian.Uint32(meta[20+4*level:]))
		if offset > uint64(len(x.postings)) || size > uint64(len(x.postings))-offset {
			return found, errRecallIndexCorrupt
		}
		found.postings[level] = x.postings[offset : offset+size]
		found.count[level], found.live[level] = count, count
		offset += size
	}
	// Take away the documents of dead sessions.
	low, high := 0, len(x.corrections)/4
	for low < high {
		middle := int(uint(low+high) >> 1)
		if x.corrections[4*middle] < uint32(id) {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low < len(x.corrections)/4 && x.corrections[4*low] == uint32(id) {
		for level := range found.live {
			dead := int(x.corrections[4*low+1+level])
			if dead > found.live[level] {
				return found, errRecallIndexCorrupt
			}
			found.live[level] -= dead
		}
	}
	return found, nil
}

// recallManifestSegment is what a manifest says of one segment.
type recallManifestSegment struct {
	id          uint64
	size        uint64 // of the file
	sessions    int
	dead        []byte // as recallSegment.dead
	deadCount   int
	corrections []uint32 // as recallSegment.corrections
}

// recallManifest lists the segments that make up the index of one
// conversation generation, with the numbers and total lengths of the live
// documents of each level across them.
type recallManifest struct {
	generation int64
	documents  [3]uint64
	totals     [3]uint64
	segments   []recallManifestSegment
}

func (m *recallManifest) encode() []byte {
	out := make([]byte, 0, recallManifestFixedBytes+len(m.segments)*recallManifestSegmentBytes)
	out = append(out, recallIndexMagic...)
	out = binary.LittleEndian.AppendUint32(out, recallIndexVersion)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(m.segments)))
	out = binary.LittleEndian.AppendUint64(out, uint64(m.generation))
	for _, documents := range m.documents {
		out = binary.LittleEndian.AppendUint64(out, documents)
	}
	for _, total := range m.totals {
		out = binary.LittleEndian.AppendUint64(out, total)
	}
	for i := range m.segments {
		segment := &m.segments[i]
		out = binary.LittleEndian.AppendUint64(out, segment.id)
		out = binary.LittleEndian.AppendUint64(out, segment.size)
		out = binary.LittleEndian.AppendUint32(out, uint32(segment.sessions))
		out = binary.LittleEndian.AppendUint32(out, uint32(segment.deadCount))
		out = binary.LittleEndian.AppendUint32(out, uint32(len(segment.corrections)/4))
		out = binary.LittleEndian.AppendUint32(out, 0)
		if segment.deadCount > 0 {
			out = append(out, segment.dead[:(segment.sessions+7)/8]...)
			for len(out)%8 != 0 {
				out = append(out, 0)
			}
		}
		for _, value := range segment.corrections {
			out = binary.LittleEndian.AppendUint32(out, value)
		}
	}
	return binary.LittleEndian.AppendUint64(out, uint64(crc32.Checksum(out, recallChecksumTable)))
}

var recallChecksumTable = crc32.MakeTable(crc32.Castagnoli)

// decodeRecallManifest reads a manifest. It fails on one of another version
// and on one that is not whole: the manifest is published without waiting for
// the disk, so after a power failure it may be cut short, which its checksum
// tells.
func decodeRecallManifest(data []byte) (*recallManifest, error) {
	if len(data) < recallManifestFixedBytes+recallManifestChecksumBytes || string(data[:8]) != recallIndexMagic ||
		binary.LittleEndian.Uint32(data[8:]) != recallIndexVersion {
		return nil, errRecallIndexCorrupt
	}
	data, checksum := data[:len(data)-recallManifestChecksumBytes], binary.LittleEndian.Uint64(data[len(data)-recallManifestChecksumBytes:])
	if checksum != uint64(crc32.Checksum(data, recallChecksumTable)) {
		return nil, errRecallIndexCorrupt
	}
	count := int(binary.LittleEndian.Uint32(data[12:]))
	manifest := &recallManifest{generation: int64(binary.LittleEndian.Uint64(data[16:]))}
	for level := range manifest.documents {
		manifest.documents[level] = binary.LittleEndian.Uint64(data[24+8*level:])
		manifest.totals[level] = binary.LittleEndian.Uint64(data[48+8*level:])
		if manifest.documents[level] > math.MaxInt32 {
			return nil, errRecallIndexCorrupt
		}
	}
	rest := data[recallManifestFixedBytes:]
	for ; count > 0; count-- {
		if len(rest) < recallManifestSegmentBytes {
			return nil, errRecallIndexCorrupt
		}
		segment := recallManifestSegment{
			id:        binary.LittleEndian.Uint64(rest),
			size:      binary.LittleEndian.Uint64(rest[8:]),
			sessions:  int(binary.LittleEndian.Uint32(rest[16:])),
			deadCount: int(binary.LittleEndian.Uint32(rest[20:])),
		}
		corrections := int(binary.LittleEndian.Uint32(rest[24:]))
		rest = rest[recallManifestSegmentBytes:]
		if segment.deadCount > segment.sessions {
			return nil, errRecallIndexCorrupt
		}
		if segment.deadCount > 0 {
			size := (segment.sessions + 7) / 8
			padded := (size + 7) &^ 7
			if len(rest) < padded {
				return nil, errRecallIndexCorrupt
			}
			segment.dead = rest[:size:size]
			rest = rest[padded:]
			dead := 0
			for session := 0; session < segment.sessions; session++ {
				if segment.dead[session>>3]&(1<<(session&7)) != 0 {
					dead++
				}
			}
			if dead != segment.deadCount {
				return nil, errRecallIndexCorrupt
			}
		}
		if corrections > len(rest)/16 {
			return nil, errRecallIndexCorrupt
		}
		segment.corrections = make([]uint32, 4*corrections)
		for i := range segment.corrections {
			segment.corrections[i] = binary.LittleEndian.Uint32(rest[4*i:])
		}
		for i := 4; i < len(segment.corrections); i += 4 {
			if segment.corrections[i-4] >= segment.corrections[i] {
				return nil, errRecallIndexCorrupt
			}
		}
		rest = rest[16*corrections:]
		manifest.segments = append(manifest.segments, segment)
	}
	if len(rest) != 0 {
		return nil, errRecallIndexCorrupt
	}
	return manifest, nil
}

// recallIndex is the recall index of one conversation generation: the
// segments its manifest lists, mapped.
type recallIndex struct {
	generation int64
	documents  [3]int     // live turns, exchanges and sessions
	averages   [3]float64 // average length of the live documents of each level
	segments   []*recallSegment
}

// openRecallIndex reads the manifest at path and maps its segments. It fails
// when the manifest is missing or has another version, or when a file is not
// laid out as it says.
func openRecallIndex(path string) (*recallIndex, error) {
	if binary.NativeEndian.Uint16([]byte{1, 0}) != 1 {
		return nil, fmt.Errorf("recall index needs a little-endian machine")
	}
	var err error
	// A writer may replace the manifest and remove the segments it no longer
	// lists between reading the manifest and opening them; then the new
	// manifest is read.
	for attempt := 0; attempt < 3; attempt++ {
		var data []byte
		if data, err = os.ReadFile(path); err != nil {
			return nil, err
		}
		var manifest *recallManifest
		if manifest, err = decodeRecallManifest(data); err != nil {
			return nil, err
		}
		var index *recallIndex
		if index, err = openRecallManifest(filepath.Dir(path), manifest); err == nil {
			return index, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	}
	return nil, err
}

// openRecallManifest maps the segments of manifest, which are in dir.
func openRecallManifest(dir string, manifest *recallManifest) (_ *recallIndex, err error) {
	index := &recallIndex{generation: manifest.generation}
	defer func() {
		if err != nil {
			_ = index.close()
		}
	}()
	for i := range manifest.segments {
		listed := &manifest.segments[i]
		segment, err := openRecallSegment(filepath.Join(dir, recallSegmentName(listed.id)))
		if err != nil {
			return nil, err
		}
		index.segments = append(index.segments, segment)
		if segment.id != listed.id || uint64(len(segment.data)) != listed.size || segment.documents[recallLevelSession] != listed.sessions {
			return nil, errRecallIndexCorrupt
		}
		segment.dead, segment.deadCount, segment.corrections = listed.dead, listed.deadCount, listed.corrections
		if n := len(segment.corrections); n > 0 && int(segment.corrections[n-4]) >= len(segment.termOffsets)-1 {
			return nil, errRecallIndexCorrupt
		}
	}
	for level := range index.documents {
		index.documents[level] = int(manifest.documents[level])
		index.averages[level] = recallAverage(manifest.totals[level], index.documents[level])
	}
	return index, nil
}

func (x *recallIndex) close() error {
	var err error
	for _, segment := range x.segments {
		if closeErr := segment.close(); err == nil {
			err = closeErr
		}
	}
	x.segments = nil
	return err
}

// recallSessionRef names a session of the index.
type recallSessionRef struct {
	segment int
	session uint32
}

// session finds a live session by its ID.
func (x *recallIndex) session(id string) (recallSessionRef, bool) {
	// A session that changed is in a later segment.
	for i := len(x.segments) - 1; i >= 0; i-- {
		if session, ok := x.segments[i].sessionNumber(id); ok && !x.segments[i].isDead(session) {
			return recallSessionRef{segment: i, session: session}, true
		}
	}
	return recallSessionRef{}, false
}

// addScores adds one term's BM25 score at one level to scores: for each
// posting, idf * f * (k1 + 1) / (f + norm), where f is the weighted frequency
// and norm the length normalization of the document, whose length is in
// lengths, among documents of the given average length.
func recallAddScores(postings []byte, count int, idf, unit float32, lengths []uint32, average float64, scores []float32) error {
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
		scores[doc] += idf * f * (recallBM25K1 + 1) / (f + recallNorm(lengths[doc], average))
	}
	return nil
}

var recallScorePool sync.Pool

// recallHit is a turn, by its segment and its number there, with its score.
type recallHit struct {
	segment int
	turn    uint32
	score   float32
}

// after reports whether hit a comes after hit b in the order of the index:
// sessions by their IDs, and the turns of a session as they follow each other.
func (x *recallIndex) after(a, b recallHit) bool {
	if a.segment == b.segment {
		return a.turn > b.turn
	}
	first, second := x.segments[a.segment], x.segments[b.segment]
	order := bytes.Compare(
		first.sessionIDBytes(first.exchangeSession[first.turnExchange[a.turn]]),
		second.sessionIDBytes(second.exchangeSession[second.turnExchange[b.turn]]))
	if order != 0 {
		return order > 0
	}
	// Two segments hold no live session in common.
	return a.segment > b.segment
}

// worse orders hits for the candidate heap: lower scores first, later turns
// first among equal scores.
func (x *recallIndex) worse(a, b recallHit) bool {
	if a.score != b.score {
		return a.score < b.score
	}
	return x.after(a, b)
}

// search returns the limit best turns for terms, best first, among sessions
// whose project is within roots; no roots admits every session. A turn's
// score is its own BM25 score plus the weighted scores of its exchange and
// session, and only turns that match themselves are ranked.
func (x *recallIndex) search(terms []string, roots []string, limit int) ([]recallHit, error) {
	if limit <= 0 || x.documents[recallLevelTurn] == 0 {
		return nil, nil
	}
	// One score per turn, exchange and session of every segment, reused
	// between searches.
	var total [3]int
	for _, segment := range x.segments {
		for level := range total {
			total[level] += segment.documents[level]
		}
	}
	buffers, _ := recallScorePool.Get().(*[3][]float32)
	if buffers == nil {
		buffers = new([3][]float32)
	}
	defer recallScorePool.Put(buffers)
	for level := range buffers {
		if cap(buffers[level]) < total[level] {
			buffers[level] = make([]float32, total[level])
		}
		clear(buffers[level][:total[level]])
	}
	scores := make([][3][]float32, len(x.segments))
	var offset [3]int
	for i, segment := range x.segments {
		for level := range offset {
			scores[i][level] = buffers[level][offset[level] : offset[level]+segment.documents[level]]
			offset[level] += segment.documents[level]
		}
	}

	units := [3]float32{1, recallExchangeUnit, 1}
	matched := false
	found := make([]recallTermPostings, len(x.segments))
	for _, term := range terms {
		for i, segment := range x.segments {
			var err error
			if found[i], err = segment.termPostings(term); err != nil {
				return nil, err
			}
		}
		for level := range total {
			// The documents that hold the term among the live ones.
			count := 0
			for i := range found {
				count += found[i].live[level]
			}
			if count == 0 {
				continue
			}
			if count > x.documents[level] {
				return nil, errRecallIndexCorrupt
			}
			// FTS5's idf, floored so that a term in most documents still counts.
			documents := float64(x.documents[level])
			idf := math.Max(math.Log((documents-float64(count)+0.5)/(float64(count)+0.5)), 1e-6)
			for i, segment := range x.segments {
				if found[i].count[level] == 0 {
					continue
				}
				if err := recallAddScores(found[i].postings[level], found[i].count[level], float32(idf), units[level], segment.lengths[level], x.averages[level], scores[i][level]); err != nil {
					return nil, err
				}
			}
			matched = matched || level == recallLevelTurn
		}
	}
	if !matched {
		return nil, nil
	}

	// A min-heap of the best hits so far: its root is the worst of them.
	heap := make([]recallHit, 0, limit)
	for i, segment := range x.segments {
		var allowed []bool
		if len(roots) > 0 {
			allowed = make([]bool, segment.documents[recallLevelSession])
			for session := range allowed {
				allowed[session] = !segment.isDead(uint32(session)) && withinProjectRoots(segment.project(uint32(session)), roots)
			}
		}
		for turn, own := range scores[i][recallLevelTurn] {
			if own <= 0 {
				continue
			}
			exchange := segment.turnExchange[turn]
			session := segment.exchangeSession[exchange]
			if allowed != nil {
				if !allowed[session] {
					continue
				}
			} else if segment.isDead(session) {
				continue
			}
			hit := recallHit{
				segment: i,
				turn:    uint32(turn),
				score:   own + recallExchangeWeight*scores[i][recallLevelExchange][exchange] + recallSessionWeight*scores[i][recallLevelSession][session],
			}
			if len(heap) < limit {
				heap = append(heap, hit)
				for child := len(heap) - 1; child > 0; {
					parent := (child - 1) / 2
					if !x.worse(heap[child], heap[parent]) {
						break
					}
					heap[child], heap[parent] = heap[parent], heap[child]
					child = parent
				}
				continue
			}
			if !x.worse(heap[0], hit) {
				continue
			}
			heap[0] = hit
			for parent := 0; ; {
				child := 2*parent + 1
				if child >= len(heap) {
					break
				}
				if child+1 < len(heap) && x.worse(heap[child+1], heap[child]) {
					child++
				}
				if !x.worse(heap[child], heap[parent]) {
					break
				}
				heap[child], heap[parent] = heap[parent], heap[child]
				parent = child
			}
		}
	}
	slices.SortFunc(heap, func(a, b recallHit) int {
		if x.worse(b, a) {
			return -1
		}
		return 1
	})
	return heap, nil
}

// turnID returns the session, the stored index and the ID of a hit's turn.
func (x *recallIndex) turnID(hit recallHit) (sessionID string, turnIndex int, id string) {
	segment := x.segments[hit.segment]
	sessionID = segment.sessionID(segment.exchangeSession[segment.turnExchange[hit.turn]])
	turnIndex = int(segment.turnIndex[hit.turn])
	return sessionID, turnIndex, sessionID + ":" + strconv.Itoa(turnIndex)
}

// exchange identifies the exchange of a hit's turn within the index.
func (x *recallIndex) exchange(hit recallHit) uint64 {
	return uint64(hit.segment)<<32 | uint64(x.segments[hit.segment].turnExchange[hit.turn])
}

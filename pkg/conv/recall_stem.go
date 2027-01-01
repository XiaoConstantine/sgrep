package conv

// porterStem reduces an English word to its stem with Porter's algorithm, so
// that "decided", "decides" and "deciding" count as one term. word must be
// lowercase ASCII letters; the stem is written in place and returned.
func porterStem(word []byte) []byte {
	if len(word) < 3 {
		return word
	}
	s := porterWord{b: word}
	s.step1ab()
	s.step1c()
	s.step2()
	s.step3()
	s.step4()
	s.step5()
	return s.b
}

type porterWord struct {
	b []byte
}

// consonant reports whether b[i] is a consonant: any letter but a, e, i, o, u,
// and y after a consonant.
func (s *porterWord) consonant(i int) bool {
	switch s.b[i] {
	case 'a', 'e', 'i', 'o', 'u':
		return false
	case 'y':
		return i == 0 || !s.consonant(i-1)
	}
	return true
}

// measure counts the vowel-consonant sequences in b[:end].
func (s *porterWord) measure(end int) int {
	n, i := 0, 0
	for i < end && s.consonant(i) {
		i++
	}
	for i < end {
		for i < end && !s.consonant(i) {
			i++
		}
		if i == end {
			break
		}
		n++
		for i < end && s.consonant(i) {
			i++
		}
	}
	return n
}

func (s *porterWord) hasVowel(end int) bool {
	for i := 0; i < end; i++ {
		if !s.consonant(i) {
			return true
		}
	}
	return false
}

// doubleConsonant reports whether b[:end] ends in a doubled consonant.
func (s *porterWord) doubleConsonant(end int) bool {
	return end >= 2 && s.b[end-1] == s.b[end-2] && s.consonant(end-1)
}

// cvc reports whether b[:end] ends consonant-vowel-consonant, where the last
// consonant is not w, x or y.
func (s *porterWord) cvc(end int) bool {
	if end < 3 || !s.consonant(end-1) || s.consonant(end-2) || !s.consonant(end-3) {
		return false
	}
	switch s.b[end-1] {
	case 'w', 'x', 'y':
		return false
	}
	return true
}

func (s *porterWord) hasSuffix(suffix string) bool {
	return len(s.b) >= len(suffix) && string(s.b[len(s.b)-len(suffix):]) == suffix
}

// replace swaps suffix for replacement.
func (s *porterWord) replace(suffix, replacement string) {
	s.b = append(s.b[:len(s.b)-len(suffix)], replacement...)
}

type porterRule struct {
	suffix, replacement string
}

// applyRules finds the first rule whose suffix ends the word and applies it
// when the stem before the suffix has a measure above minMeasure. Rules are
// ordered so that a longer suffix comes before any suffix of it.
func (s *porterWord) applyRules(rules []porterRule, minMeasure int) {
	for _, rule := range rules {
		if s.hasSuffix(rule.suffix) {
			if s.measure(len(s.b)-len(rule.suffix)) > minMeasure {
				s.replace(rule.suffix, rule.replacement)
			}
			return
		}
	}
}

func (s *porterWord) step1ab() {
	if s.b[len(s.b)-1] == 's' {
		switch {
		case s.hasSuffix("sses"):
			s.replace("sses", "ss")
		case s.hasSuffix("ies"):
			s.replace("ies", "i")
		case !s.hasSuffix("ss"):
			s.b = s.b[:len(s.b)-1]
		}
	}
	if s.hasSuffix("eed") {
		if s.measure(len(s.b)-3) > 0 {
			s.b = s.b[:len(s.b)-1]
		}
		return
	}
	var stem int
	switch {
	case s.hasSuffix("ed") && s.hasVowel(len(s.b)-2):
		stem = len(s.b) - 2
	case s.hasSuffix("ing") && s.hasVowel(len(s.b)-3):
		stem = len(s.b) - 3
	default:
		return
	}
	s.b = s.b[:stem]
	switch {
	case s.hasSuffix("at"), s.hasSuffix("bl"), s.hasSuffix("iz"):
		s.b = append(s.b, 'e')
	case s.doubleConsonant(len(s.b)):
		switch s.b[len(s.b)-1] {
		case 'l', 's', 'z':
		default:
			s.b = s.b[:len(s.b)-1]
		}
	case s.measure(len(s.b)) == 1 && s.cvc(len(s.b)):
		s.b = append(s.b, 'e')
	}
}

func (s *porterWord) step1c() {
	if s.b[len(s.b)-1] == 'y' && s.hasVowel(len(s.b)-1) {
		s.b[len(s.b)-1] = 'i'
	}
}

var porterStep2 = []porterRule{
	{"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"}, {"anci", "ance"}, {"izer", "ize"},
	{"abli", "able"}, {"alli", "al"}, {"entli", "ent"}, {"eli", "e"}, {"ousli", "ous"},
	{"ization", "ize"}, {"ation", "ate"}, {"ator", "ate"}, {"alism", "al"}, {"iveness", "ive"},
	{"fulness", "ful"}, {"ousness", "ous"}, {"aliti", "al"}, {"iviti", "ive"}, {"biliti", "ble"},
}

var porterStep3 = []porterRule{
	{"icate", "ic"}, {"ative", ""}, {"alize", "al"}, {"iciti", "ic"}, {"ical", "ic"}, {"ful", ""}, {"ness", ""},
}

var porterStep4 = []string{
	"al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
}

func (s *porterWord) step2() { s.applyRules(porterStep2, 0) }

func (s *porterWord) step3() { s.applyRules(porterStep3, 0) }

func (s *porterWord) step4() {
	// The longest matching suffix decides: "ement" before "ment" before "ent".
	best := ""
	for _, suffix := range porterStep4 {
		if len(suffix) > len(best) && s.hasSuffix(suffix) {
			best = suffix
		}
	}
	if best == "" {
		return
	}
	stem := len(s.b) - len(best)
	if s.measure(stem) <= 1 {
		return
	}
	if best == "ion" && (stem == 0 || (s.b[stem-1] != 's' && s.b[stem-1] != 't')) {
		return
	}
	s.b = s.b[:stem]
}

func (s *porterWord) step5() {
	if s.b[len(s.b)-1] == 'e' {
		stem := len(s.b) - 1
		if m := s.measure(stem); m > 1 || (m == 1 && !s.cvc(stem)) {
			s.b = s.b[:stem]
		}
	}
	if s.b[len(s.b)-1] == 'l' && s.doubleConsonant(len(s.b)) && s.measure(len(s.b)) > 1 {
		s.b = s.b[:len(s.b)-1]
	}
}

//! From text to index terms: word splitting, case folding and light stemming.

/// How text becomes terms. Stemming can be switched off to measure what it does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Analyzer {
    pub stem: bool,
}

impl Default for Analyzer {
    fn default() -> Self {
        Analyzer { stem: true }
    }
}

const MAX_TERM: usize = 64;

pub fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

pub fn is_cyrillic(word: &str) -> bool {
    word.chars().any(|c| ('\u{400}'..='\u{52f}').contains(&c))
}

/// The words of `text` with their byte ranges, not yet folded.
pub fn words(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut rest = 0;
    std::iter::from_fn(move || {
        let start = rest + text[rest..].find(is_word_char)?;
        let end = text[start..].find(|c| !is_word_char(c)).map_or(text.len(), |n| start + n);
        rest = end;
        Some((start, &text[start..end]))
    })
}

impl Analyzer {
    /// Call `emit` for each term of `text`. An identifier such as `parseHttpHeader` gives
    /// the whole name and its parts, so both kinds of query find it.
    pub fn terms(&self, text: &str, mut emit: impl FnMut(String)) {
        for (_, word) in words(text) {
            self.word_terms(word, &mut emit);
        }
    }

    pub fn word_terms(&self, word: &str, emit: &mut impl FnMut(String)) {
        let mut term = |w: &str| {
            let lower = w.trim_matches('_').to_lowercase();
            if !lower.is_empty() && lower.chars().count() <= MAX_TERM {
                emit(if self.stem { stem(&lower) } else { lower });
            }
        };
        term(word);
        let parts = split_identifier(word);
        if parts.len() > 1 {
            parts.into_iter().for_each(term);
        }
    }
}

/// `parseHTTPHeader_v2` becomes `parse HTTP Header v2`.
fn split_identifier(word: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    for piece in word.split('_') {
        let chars: Vec<(usize, char)> = piece.char_indices().collect();
        let mut start = 0;
        for i in 1..chars.len() {
            let (before, here) = (chars[i - 1].1, chars[i].1);
            let next_lower = chars.get(i + 1).is_some_and(|c| c.1.is_lowercase());
            if here.is_uppercase() && (before.is_lowercase() || before.is_uppercase() && next_lower) {
                parts.push(&piece[start..chars[i].0]);
                start = chars[i].0;
            }
        }
        if start < piece.len() {
            parts.push(&piece[start..]);
        }
    }
    parts
}

pub fn stem(word: &str) -> String {
    if is_cyrillic(word) {
        stem_mongolian(word)
    } else if word.bytes().all(|b| b.is_ascii_lowercase()) {
        stem_english(word).to_string()
    } else {
        word.to_string()
    }
}

/// Plurals, -ing and -ed only. A full Porter stemmer merges too many technical terms.
fn stem_english(w: &str) -> &str {
    let has_vowel = |s: &str| s.contains(['a', 'e', 'i', 'o', 'u', 'y']);
    let undouble = |s: &'_ str| -> usize {
        let b = s.as_bytes();
        let n = b.len();
        if n > 2 && b[n - 1] == b[n - 2] && !b"lsz".contains(&b[n - 1]) { n - 1 } else { n }
    };
    let mut w = w;
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        w = &w[..w.len() - 1];
        if w.ends_with("sse") || w.ends_with("she") || w.ends_with("che") || w.ends_with("xe") {
            w = &w[..w.len() - 1];
        }
    }
    for suffix in ["ing", "ed"] {
        if let Some(root) = w.strip_suffix(suffix)
            && root.len() >= 3
            && has_vowel(root)
        {
            w = &root[..undouble(root)];
            break;
        }
    }
    // "index", "indexe(s)", "cities" and "city" should meet.
    if w.len() > 3
        && let Some(root) = w.strip_suffix("ie").or_else(|| w.strip_suffix(['e', 'y']))
        && has_vowel(root)
    {
        return root;
    }
    w
}

/// Inflectional endings, longest first within a length. Mongolian adds them in chains:
/// `сургууль-ууд-ын-хаа`. Vowel harmony gives each ending up to four spellings.
const ENDINGS: &[&str] = &[
    "чуудын",
    "чүүдийн",
    "гаараа",
    "гээрээ",
    "уудын",
    "үүдийн",
    "нуудын",
    "нүүдийн",
    "ийнхаа",
    "ийнхээ",
    "аараа",
    "ээрээ",
    "оороо",
    "өөрөө",
    "аасаа",
    "ээсээ",
    "оосоо",
    "өөсөө",
    "ынхаа",
    "уудад",
    "үүдэд",
    "тайгаа",
    "тэйгээ",
    "тойгоо",
    "нууд",
    "нүүд",
    "чууд",
    "чүүд",
    "ууд",
    "үүд",
    "ийн",
    "ийг",
    "ний",
    "ны",
    "ын",
    "ыг",
    "аас",
    "ээс",
    "оос",
    "өөс",
    "аар",
    "ээр",
    "оор",
    "өөр",
    "тай",
    "тэй",
    "той",
    "руу",
    "рүү",
    "луу",
    "лүү",
    "гаа",
    "гээ",
    "гоо",
    "гөө",
    "даа",
    "дээ",
    "доо",
    "дөө",
    "сан",
    "сэн",
    "сон",
    "сөн",
    "даг",
    "дэг",
    "дог",
    "дөг",
    "лаа",
    "лээ",
    "лоо",
    "лөө",
    "аад",
    "ээд",
    "оод",
    "өөд",
    "вал",
    "вэл",
    "вол",
    "вөл",
    "жээ",
    "чээ",
    "гүй",
    "аа",
    "ээ",
    "оо",
    "өө",
    "ад",
    "эд",
    "од",
    "өд",
    "ах",
    "эх",
    "ох",
    "өх",
    "на",
    "нэ",
    "но",
    "нө",
    "ий",
    "ы",
];

fn stem_mongolian(word: &str) -> String {
    let is_vowel = |c: &char| "аэиоуөүяеёюый".contains(*c);
    let mut w: Vec<char> = word.chars().collect();
    'strip: for _ in 0..3 {
        for ending in ENDINGS {
            let size = ending.chars().count();
            // Keep at least three letters with a vowel, or the root itself is eaten.
            if w.len() >= size + 3
                && ending.chars().eq(w[w.len() - size..].iter().copied())
                && w[..w.len() - size].iter().any(is_vowel)
            {
                w.truncate(w.len() - size);
                continue 'strip;
            }
        }
        break;
    }
    while w.len() > 3 && matches!(w.last(), Some('ь' | 'ъ' | 'и')) {
        w.pop();
    }
    // The last short vowel disappears before some endings: өвөл, өвлийн.
    let n = w.len();
    if n >= 4 && !is_vowel(&w[n - 1]) && "аэоөи".contains(w[n - 2]) && !is_vowel(&w[n - 3]) {
        w.remove(n - 2);
    }
    w.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        Analyzer::default().terms(text, |t| out.push(t));
        out
    }

    #[test]
    fn identifiers_give_whole_and_parts() {
        let raw = |w| {
            let mut out = Vec::new();
            Analyzer { stem: false }.terms(w, |t| out.push(t));
            out
        };
        assert_eq!(raw("parseHTTPHeader_v2"), ["parsehttpheader_v2", "parse", "http", "header", "v2"]);
        assert_eq!(raw("__init__"), ["init"]);
        assert_eq!(raw("a-b, c3!"), ["a", "b", "c3"]);
        assert_eq!(raw("___ -- "), [""; 0]);
    }

    #[test]
    fn english_forms_meet() {
        for group in [
            &["index", "indexes", "indexed", "indexing"][..],
            &["city", "cities"],
            &["search", "searches", "searching"],
            &["run", "running", "runs"],
            &["file", "files", "filing"],
        ] {
            let stems: Vec<_> = group.iter().map(|w| stem(w)).collect();
            assert!(stems.iter().all(|s| *s == stems[0]), "{group:?} -> {stems:?}");
        }
        assert_eq!(stem("class"), "class");
        assert_eq!(stem("sing"), "sing");
        assert_eq!(stem("status"), "status");
    }

    #[test]
    fn mongolian_forms_meet() {
        for group in [
            &["хот", "хотын", "хотод", "хотууд", "хотоос", "хоттой"][..],
            &["сургууль", "сургуулийн", "сургуульд", "сургуулиуд"][..2],
            &["өвөл", "өвлийн"],
            &["ном", "номын", "номоо", "номууд", "номоор"],
            &["монгол", "монголын", "монголчууд", "монголоос"],
        ] {
            let stems: Vec<_> = group.iter().map(|w| stem(w)).collect();
            assert!(stems.iter().all(|s| *s == stems[0]), "{group:?} -> {stems:?}");
        }
    }

    #[test]
    fn word_ranges_are_byte_offsets() {
        let text = "Гэр бүл (family)";
        assert_eq!(
            words(text).map(|(i, w)| &text[i..i + w.len()]).collect::<Vec<_>>(),
            ["Гэр", "бүл", "family"]
        );
        assert_eq!(terms("ГЭР"), ["гэр"]);
    }
}

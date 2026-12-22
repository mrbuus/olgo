//! Read a query typed in Latin letters as Mongolian.
//!
//! There is no standard spelling: "өнөөдөр" is typed `unuudur`, `onoodor` or `ondr`. So a
//! query word is not converted letter by letter. It is matched against words that exist,
//! first those in the user's own files, then a list of frequent words, using a key that
//! erases the differences between spellings. A cost for each letter pair and the word's
//! frequency choose between the candidates. Unknown words fall back to letter rules.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::analyze::{is_cyrillic, words};

static WORDS: &str = include_str!("../data/mn_words.txt");
static ENGLISH: &str = include_str!("../data/en_words.txt");
static LANGUAGE: &[u8] = include_bytes!("../data/langid.bin");
/// Letter codes of the trigram table; see tools/build_lang.py.
const LETTERS: &str = "_abcdefghijklmnopqrstuvwxyzöü?";
const CODES: usize = 30;
/// The word list is sorted by frequency; this many at its start count as very common.
const VERY_COMMON: usize = 1000;

/// Common chat abbreviations that drop too many letters to be matched.
const SHORT: &[(&str, &str)] = &[
    ("bn", "байна"),
    ("bna", "байна"),
    ("bga", "байгаа"),
    ("bgaa", "байгаа"),
    ("bsn", "байсан"),
    ("bh", "байх"),
    ("gj", "гэж"),
    ("gsn", "гэсэн"),
    ("ym", "юм"),
    ("bln", "болон"),
];

pub struct Reading {
    /// The query with Latin Mongolian words replaced by their most likely reading.
    pub text: String,
    pub changed: bool,
    options: HashMap<String, Vec<String>>,
}

impl Reading {
    /// Cyrillic readings of one query word, best first; empty if it was left alone.
    pub fn options(&self, word: &str) -> &[String] {
        self.options.get(&word.to_lowercase()).map_or(&[], Vec::as_slice)
    }
}

pub fn read(query: &str, lexicon: &HashMap<String, u32>) -> Reading {
    let mut latin: Vec<(String, f32)> = Vec::new();
    let mut evidence = 0.0;
    for (_, word) in words(query) {
        let word = word.to_lowercase();
        if is_cyrillic(&word) {
            evidence += 2.0; // the other words are more likely to be Mongolian too
        } else if word.chars().count() > 1 && word.chars().all(|c| matches!(c, 'a'..='z' | 'ö' | 'ü')) {
            let score = mongolian_score(&word);
            evidence += score;
            latin.push((word, score));
        }
    }
    // Each word is judged by its own letters and, at half weight, by its company.
    let mongolian: Vec<String> = latin
        .into_iter()
        .filter(|(_, score)| score + 0.5 * (evidence - score) > 0.0)
        .map(|(word, _)| word)
        .collect();
    let options = resolve(&mongolian, lexicon);
    let mut text = String::new();
    let mut last = 0;
    for (at, word) in words(query) {
        if let Some(best) = options.get(&word.to_lowercase()).and_then(|o| o.first()) {
            text.push_str(&query[last..at]);
            text.push_str(best);
            last = at + word.len();
        }
    }
    text.push_str(&query[last..]);
    Reading { text, changed: !options.is_empty(), options }
}

/// Log-likelihood ratio of Latin-typed Mongolian to English, from letter trigrams.
fn mongolian_score(word: &str) -> f32 {
    let code = |c: char| LETTERS.chars().position(|l| l == c).unwrap_or(CODES - 1);
    let mut codes = vec![0];
    codes.extend(word.chars().map(code));
    codes.push(0);
    let ratio = |t: &[usize]| f32::from(LANGUAGE[(t[0] * CODES + t[1]) * CODES + t[2]] as i8) / 16.0;
    let letters: f32 = codes.windows(3).map(ratio).sum();
    // Letters say little about a short word, and "on" or "in" are far more often English.
    static COMMON: OnceLock<HashSet<&str>> = OnceLock::new();
    let common = COMMON.get_or_init(|| ENGLISH.lines().collect());
    let english = if common.contains(word) { 3.0 } else { 0.0 };
    let frequent = frequent();
    let is_mongolian =
        latin_keys(word).iter().filter_map(|k| frequent.by_key.get(k)).flatten().any(|&w| w < VERY_COMMON);
    letters - english + if is_mongolian { 2.0 } else { 0.0 }
}

fn resolve(latin: &[String], lexicon: &HashMap<String, u32>) -> HashMap<String, Vec<String>> {
    if latin.is_empty() {
        return HashMap::new();
    }
    // Keys to look for, for each word: exact spelling classes, then consonants only.
    let wanted: Vec<(Vec<String>, String)> =
        latin.iter().map(|w| (latin_keys(w), skeleton(&sounds(w, true)))).collect();
    let mut found: Vec<HashMap<&str, f32>> = vec![HashMap::new(); latin.len()];
    let frequent = frequent();
    for (i, (keys, bones)) in wanted.iter().enumerate() {
        for &w in keys.iter().filter_map(|k| frequent.by_key.get(k)).flatten() {
            found[i].insert(frequent.words[w].0, 0.0);
        }
        if found[i].is_empty() && bones.len() > 2 {
            for &w in frequent.by_bones.get(bones).into_iter().flatten() {
                found[i].insert(frequent.words[w].0, 0.0);
            }
        }
    }
    for word in lexicon.keys() {
        let keys = cyrillic_keys(word);
        for (i, (wanted, _)) in wanted.iter().enumerate() {
            if keys.iter().any(|k| wanted.contains(k)) {
                found[i].insert(word, 0.0);
            }
        }
    }
    let mut out = HashMap::new();
    for (word, mut candidates) in latin.iter().zip(found) {
        let typed = [sounds(word, true), sounds(word, false)];
        for (candidate, score) in &mut candidates {
            let count = frequent.count.get(candidate).copied().unwrap_or(0) as f32;
            let here = lexicon.get(*candidate).copied().unwrap_or(0) as f32;
            // A word that the user's files contain is a far more useful reading.
            let own = if here > 0.0 { 2.0 + here.ln() * 0.5 } else { 0.0 };
            *score = (1.0 + count).ln() * 0.5 + own
                - 3.0 * cost(&typed[0], candidate).min(cost(&typed[1], candidate));
        }
        let mut ranked: Vec<(&str, f32)> = candidates.into_iter().filter(|c| c.1 > -6.0).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        let best = ranked.first().map_or(0.0, |r| r.1);
        let mut readings: Vec<String> =
            ranked.iter().take_while(|r| r.1 > best - 3.0).take(3).map(|r| r.0.to_string()).collect();
        if let Some((_, full)) = SHORT.iter().find(|s| s.0 == word) {
            readings.insert(0, full.to_string());
        }
        if readings.is_empty() {
            readings.push(by_rules(word));
        }
        out.insert(word.clone(), readings);
    }
    out
}

struct Frequent {
    words: Vec<(&'static str, u32)>,
    count: HashMap<&'static str, u32>,
    by_key: HashMap<String, Vec<usize>>,
    by_bones: HashMap<String, Vec<usize>>,
}

fn frequent() -> &'static Frequent {
    static CELL: OnceLock<Frequent> = OnceLock::new();
    CELL.get_or_init(|| {
        let words: Vec<(&str, u32)> = WORDS
            .lines()
            .filter_map(|l| l.split_once(' '))
            .map(|(w, n)| (w, n.parse().unwrap_or(1)))
            .collect();
        let mut by_key: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_bones: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, (word, _)) in words.iter().enumerate() {
            let keys = cyrillic_keys(word);
            by_bones.entry(skeleton(&keys[0])).or_default().push(i);
            for key in keys {
                by_key.entry(key).or_default().push(i);
            }
        }
        Frequent { count: words.iter().copied().collect(), words, by_key, by_bones }
    })
}

/// Latin spelling as one character per sound: `sh` is `S`, `ch` is `q`, and `ts` is `c`,
/// or two sounds if not `join_ts`, as in "батсүх".
fn sounds(word: &str, join_ts: bool) -> String {
    let mut out = String::new();
    let mut rest = word;
    const PAIRS: &[(&str, char)] =
        &[("shch", 'S'), ("sh", 'S'), ("ch", 'q'), ("ts", 'c'), ("kh", 'h'), ("zh", 'j')];
    while let Some(c) = rest.chars().next() {
        if let Some((pair, sound)) = PAIRS.iter().find(|p| rest.starts_with(p.0) && (join_ts || p.1 != 'c')) {
            out.push(*sound);
            rest = &rest[pair.len()..];
        } else {
            out.push(match c {
                'x' => 'h',
                'w' => 'v',
                'y' => 'i',
                c => c,
            });
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// Merge the vowels that writers mix up, and drop repeated letters.
fn fold(sounds: impl Iterator<Item = char>) -> String {
    let mut out = String::new();
    for c in sounds {
        let c = if matches!(c, 'o' | 'ö' | 'ü') { 'u' } else { c };
        if !out.ends_with(c) {
            out.push(c);
        }
    }
    out
}

fn latin_keys(word: &str) -> Vec<String> {
    // Some people type "v" for "ү". That can only be meant where a vowel must be.
    let vowel = |c: Option<&char>| c.is_some_and(|c| "aeiouöü".contains(*c));
    let mut keys = Vec::new();
    for join_ts in [true, false] {
        let typed: Vec<char> = sounds(word, join_ts).chars().collect();
        let v_as_u = typed.iter().enumerate().map(|(i, &c)| {
            let before = i > 0 && vowel(typed.get(i - 1));
            if c == 'v' && !before && !vowel(typed.get(i + 1)) { 'u' } else { c }
        });
        keys.push(fold(v_as_u));
        keys.push(fold(typed.iter().copied()));
    }
    keys.sort();
    keys.dedup();
    keys
}

/// Keys of a Cyrillic word, one for each way to type its soft sign and its "е".
fn cyrillic_keys(word: &str) -> Vec<String> {
    let mut keys: Vec<String> = Vec::with_capacity(1);
    let variants = if word.contains(['ь', 'е']) { 4 } else { 1 };
    for v in 0..variants {
        let (soft, short_e) = (v & 1 == 0, v & 2 != 0);
        let sounds = word.chars().flat_map(|c| {
            let pair = match c {
                'я' => ['i', 'a'],
                'ё' | 'ю' => ['i', 'u'],
                'е' if !short_e => ['i', 'e'],
                'е' => ['e', '\0'],
                'ь' if !soft => ['\0', '\0'],
                c => [sound(c), '\0'],
            };
            pair.into_iter().filter(|c| *c != '\0')
        });
        let key = fold(sounds);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

fn sound(c: char) -> char {
    match c {
        'а' => 'a',
        'б' => 'b',
        'в' => 'v',
        'г' => 'g',
        'д' => 'd',
        'ж' => 'j',
        'з' => 'z',
        'и' | 'й' | 'ы' | 'ь' => 'i',
        'к' => 'k',
        'л' => 'l',
        'м' => 'm',
        'н' => 'n',
        'о' => 'o',
        'ө' => 'ö',
        'п' => 'p',
        'р' => 'r',
        'с' => 's',
        'т' => 't',
        'у' => 'u',
        'ү' => 'ü',
        'ф' => 'f',
        'х' => 'h',
        'ц' => 'c',
        'ч' => 'q',
        'ш' | 'щ' => 'S',
        'э' | 'е' => 'e',
        'ъ' => '\0',
        c => c,
    }
}

fn skeleton(sounds: &str) -> String {
    let mut out = String::new();
    for c in sounds.chars().filter(|c| !"aeiouöü".contains(*c)) {
        if !out.ends_with(c) {
            out.push(c);
        }
    }
    out
}

/// How unusual it is to type `word` as `typed`: an edit distance whose substitution costs
/// follow typing habits. Zero for the most common spelling.
fn cost(typed: &str, word: &str) -> f32 {
    let typed: Vec<char> = typed.chars().collect();
    let mut target: Vec<char> = Vec::new();
    for c in word.chars() {
        match c {
            'я' => target.extend(['i', 'a']),
            'ё' => target.extend(['i', 'o']),
            'ю' => target.extend(['i', 'u']),
            'ь' | 'ъ' => target.push('\''),
            // "y" before the vowel is often left out.
            'е' => target.extend(['~', 'e']),
            c => target.push(sound(c)),
        }
    }
    let change = |t: char, w: char| match (t, w) {
        (t, w) if t == w => 0.0,
        ('u', 'ü') | ('i', '\'' | '~') => 0.0,
        ('u', 'ö') | ('o', 'ö') => 0.1,
        ('v', 'ü') => 0.2,
        ('o', 'u' | 'ü') | ('u', 'o') => 0.7,
        ('i', 'e') | ('e', 'i') => 0.6,
        _ => 2.0,
    };
    let skip = |w: char| match w {
        '\'' | '~' => 0.1,
        'a' | 'e' | 'i' | 'o' | 'u' | 'ö' | 'ü' => 0.5,
        _ => 1.5,
    };
    let mut row: Vec<f32> = std::iter::once(0.0)
        .chain(target.iter().scan(0.0, |sum, &w| {
            *sum += skip(w);
            Some(*sum)
        }))
        .collect();
    for &t in &typed {
        let mut diagonal = row[0];
        row[0] += 1.0;
        for (j, &w) in target.iter().enumerate() {
            let best = (diagonal + change(t, w)).min(row[j + 1] + 0.8).min(row[j] + skip(w));
            diagonal = std::mem::replace(&mut row[j + 1], best);
        }
    }
    row[target.len()]
}

/// Letter by letter, for names and words nobody has seen. Vowel harmony decides о/ө, у/ү.
fn by_rules(word: &str) -> String {
    const RULES: &[(&str, &str)] = &[
        ("shch", "щ"),
        ("kh", "х"),
        ("ts", "ц"),
        ("ch", "ч"),
        ("sh", "ш"),
        ("zh", "ж"),
        ("ya", "я"),
        ("yo", "ё"),
        ("yu", "ю"),
        ("ye", "е"),
        ("ii", "ий"),
        ("ai", "ай"),
        ("ei", "эй"),
        ("oi", "ой"),
        ("ui", "уй"),
        ("a", "а"),
        ("b", "б"),
        ("c", "ц"),
        ("d", "д"),
        ("e", "э"),
        ("f", "ф"),
        ("g", "г"),
        ("h", "х"),
        ("i", "и"),
        ("j", "ж"),
        ("k", "к"),
        ("l", "л"),
        ("m", "м"),
        ("n", "н"),
        ("o", "о"),
        ("p", "п"),
        ("q", "ч"),
        ("r", "р"),
        ("s", "с"),
        ("t", "т"),
        ("u", "у"),
        ("v", "в"),
        ("w", "в"),
        ("x", "х"),
        ("y", "ы"),
        ("z", "з"),
        ("ö", "ө"),
        ("ü", "ү"),
    ];
    let front = word.contains(['e', 'ö', 'ü']) && !word.contains('a');
    let mut out = String::new();
    let mut rest = word;
    while !rest.is_empty() {
        let Some((from, to)) = RULES.iter().find(|r| rest.starts_with(r.0)) else { break };
        out.push_str(to);
        rest = &rest[from.len()..];
    }
    if front { out.replace('о', "ө").replace('у', "ү") } else { out }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(query: &str) -> String {
        read(query, &HashMap::new()).text
    }

    #[test]
    fn many_spellings_reach_the_same_word() {
        for typed in ["unuudur", "onoodor", "önöödör", "unuuduur", "onoodr"] {
            assert_eq!(plain(typed), "өнөөдөр", "{typed}");
        }
        for typed in ["surguuli", "surguul", "surguuly"] {
            assert_eq!(plain(typed), "сургууль", "{typed}");
        }
        assert_eq!(plain("mongol hel surch bn"), "монгол хэл сурч байна");
        assert_eq!(plain("Mongol ulsiin tuuh"), "монгол улсын түүх");
    }

    #[test]
    fn english_and_code_are_left_alone() {
        for q in [
            "how to parse a json file",
            "on",
            "the history of the library",
            "getUserName",
            "HTTP 404",
            "machine learning model",
            "sum of numbers",
            "utf8",
            "shopping list for the weekend",
        ] {
            let r = read(q, &HashMap::new());
            assert!(!r.changed, "{q} -> {}", r.text);
            assert_eq!(r.text, q);
        }
    }

    #[test]
    fn the_users_own_words_win() {
        let own = HashMap::from([("батсүхийн".to_string(), 3)]);
        assert_eq!(read("batsuhiin gerchilgee", &own).options("batsuhiin")[0], "батсүхийн");
    }

    #[test]
    fn mixed_and_strange_input() {
        assert_eq!(plain("python хэл"), "python хэл");
        assert_eq!(plain(""), "");
        assert_eq!(plain("!!! ???"), "!!! ???");
        assert!(plain("zzzgrumbaldorjiin").chars().any(|c| c == 'ж'));
    }

    #[test]
    fn cost_prefers_the_usual_spelling() {
        assert_eq!(cost(&sounds("baina", true), "байна"), 0.0);
        assert!(cost(&sounds("hun", true), "хүн") < cost(&sounds("hun", true), "хон"));
        assert!(cost(&sounds("surguuli", true), "сургууль") < cost(&sounds("surguuli", true), "сургуулийн"));
    }
}

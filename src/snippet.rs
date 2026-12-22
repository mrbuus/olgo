//! The part of a passage to show, with the matching words marked.

use std::collections::HashSet;

use serde::Serialize;

use crate::analyze::{Analyzer, words};

const WIDTH: usize = 280;

/// A run of text and whether it matches the query. Keeping marks as data, not as markup,
/// means that nothing in a file can be mistaken for HTML or terminal codes.
#[derive(Serialize, Debug, PartialEq, Clone)]
pub struct Span {
    pub text: String,
    pub hit: bool,
}

pub fn make(text: &str, terms: &HashSet<String>, analyzer: Analyzer) -> Vec<Span> {
    let hits: Vec<(usize, usize)> = words(text)
        .filter(|(_, w)| {
            let mut hit = false;
            analyzer.word_terms(w, &mut |t| hit |= terms.contains(&t));
            hit
        })
        .map(|(at, w)| (at, at + w.len()))
        .collect();
    // Start near the window with the most hits.
    let reach = |start: usize| text[start..].char_indices().nth(WIDTH).map_or(text.len(), |c| start + c.0);
    let best = (0..hits.len())
        .max_by_key(|&i| {
            let end = reach(hits[i].0);
            (hits[i..].iter().take_while(|h| h.1 <= end).count(), std::cmp::Reverse(i))
        })
        .map_or(0, |i| hits[i].0);
    let mut start = text[..best].char_indices().rev().nth(39).map_or(0, |c| c.0);
    if start > 0 {
        // Begin after a whole white space character: a no-break space is two bytes long.
        let space = text[start..best].char_indices().find(|c| c.1.is_whitespace());
        start += space.map_or(0, |(n, c)| n + c.len_utf8());
    }
    let end = reach(start);
    let mut out: Vec<Span> = Vec::new();
    let mut push = |raw: &str, hit: bool| {
        let clean = flatten(raw);
        if !clean.is_empty() {
            out.push(Span { text: clean, hit });
        }
    };
    if start > 0 {
        push("… ", false);
    }
    let mut at = start;
    for (from, to) in hits.into_iter().filter(|h| h.0 >= start && h.1 <= end) {
        push(&text[at..from], false);
        push(&text[from..to], true);
        at = to;
    }
    push(&text[at..end], false);
    if end < text.len() {
        push(" …", false);
    }
    out
}

/// Whitespace runs become one space; control and direction-override characters disappear.
pub fn flatten(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_whitespace() {
            if !out.ends_with(' ') {
                out.push(' ');
            }
        } else if !c.is_control() && !matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}') {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(list: &[&str]) -> HashSet<String> {
        list.iter().map(|s| crate::analyze::stem(s)).collect()
    }

    #[test]
    fn marks_inflected_words() {
        let got = make("Хотын төв", &terms(&["хот"]), Analyzer::default());
        assert_eq!(got[0], Span { text: "Хотын".into(), hit: true });
        assert_eq!(got[1], Span { text: " төв".into(), hit: false });
    }

    #[test]
    fn window_follows_the_hits() {
        let text = format!("{} target word {}", "а б ".repeat(300), "в г ".repeat(300));
        let got = make(&text, &terms(&["target"]), Analyzer::default());
        assert!(got.iter().any(|s| s.hit && s.text == "target"));
        assert!(got[0].text.starts_with('…') && got.last().unwrap().text.ends_with('…'));
        let size: usize = got.iter().map(|s| s.text.chars().count()).sum();
        assert!(size <= WIDTH + 4);
    }

    #[test]
    fn may_start_at_a_wide_space() {
        for space in ['\u{a0}', '\u{3000}'] {
            let text = format!("{}{space}дунд үг target", "а".repeat(60));
            let got = make(&text, &terms(&["target"]), Analyzer::default());
            assert_eq!(got[1].text, "дунд үг ");
        }
    }

    #[test]
    fn removes_terminal_codes() {
        assert_eq!(flatten("a\x1b[31mred\x07\n\n b\u{202e}c"), "a[31mred bc");
    }
}

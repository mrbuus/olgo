//! Unigram (SentencePiece) tokenizer: the segmentation with the highest total score.
//! Same result as the original XLM-RoBERTa tokenizer, except that trailing space is ignored.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

pub const BOS: u32 = 0;
pub const EOS: u32 = 2;
pub const UNK: u32 = 3;
const SPACE: char = '\u{2581}';

pub struct Tokenizer {
    pieces: HashMap<String, (u32, f64)>,
    longest: usize,
    unknown: f64,
}

impl Tokenizer {
    /// Piece ids are positions in `pieces`; the first four are special.
    pub fn new(pieces: Vec<(String, f64)>) -> Self {
        let lowest = pieces.iter().map(|p| p.1).fold(0.0, f64::min);
        let longest = pieces.iter().map(|p| p.0.chars().count()).max().unwrap_or(1);
        let pieces = pieces
            .into_iter()
            .enumerate()
            .skip(4)
            .map(|(i, (piece, score))| (piece, (i as u32, score)))
            .collect();
        Tokenizer { pieces, longest, unknown: lowest - 10.0 }
    }

    /// Ids for `text` between BOS and EOS, at most `limit` in total.
    pub fn encode(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut ids = vec![BOS];
        // Compatibility normalisation first, so that "ﬁ" or full-width letters are ordinary.
        let clean: String = text
            .nfkc()
            .map(|c| if c.is_whitespace() { ' ' } else { c })
            .filter(|c| !c.is_control() && !matches!(c, '\u{200b}'..='\u{200f}' | '\u{feff}'))
            .collect();
        for word in clean.split(' ').filter(|w| !w.is_empty()) {
            if ids.len() + 1 >= limit {
                break;
            }
            // A very long "word" (base64, minified code) is cut, which bounds the work.
            let mut chars = vec![SPACE];
            chars.extend(word.chars().take(4 * limit));
            self.segment(&chars, &mut ids);
        }
        ids.truncate(limit.max(2) - 1);
        ids.push(EOS);
        ids
    }

    /// Viterbi search over all ways to cut `chars` into known pieces.
    fn segment(&self, chars: &[char], ids: &mut Vec<u32>) {
        let n = chars.len();
        // best[i] = (score, start of last piece, its id) for the prefix of length i.
        let mut best = vec![(f64::NEG_INFINITY, 0usize, UNK); n + 1];
        best[0].0 = 0.0;
        let mut piece = String::new();
        for start in 0..n {
            let base = best[start].0;
            piece.clear();
            let mut single = false;
            for end in start + 1..=n.min(start + self.longest) {
                piece.push(chars[end - 1]);
                if let Some(&(id, score)) = self.pieces.get(&piece) {
                    single |= end == start + 1;
                    if base + score > best[end].0 {
                        best[end] = (base + score, start, id);
                    }
                }
            }
            if !single && base + self.unknown > best[start + 1].0 {
                best[start + 1] = (base + self.unknown, start, UNK);
            }
        }
        let first = ids.len();
        let mut end = n;
        while end > 0 {
            let (_, start, id) = best[end];
            // Neighbouring unknown characters count as one unknown token.
            if id != UNK || ids.len() == first || ids.last() != Some(&UNK) {
                ids.push(id);
            }
            end = start;
        }
        ids[first..].reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tokenizer {
        let mut pieces: Vec<(String, f64)> =
            ["<s>", "<pad>", "</s>", "<unk>"].map(|s| (s.to_string(), 0.0)).to_vec();
        for (p, s) in [("\u{2581}", -3.0), ("a", -4.0), ("b", -4.0), ("ab", -5.0), ("\u{2581}ab", -5.5)] {
            pieces.push((p.to_string(), s));
        }
        Tokenizer::new(pieces)
    }

    #[test]
    fn picks_the_best_segmentation() {
        assert_eq!(tiny().encode("ab  abab", 64), [0, 8, 8, 7, 2]);
        assert_eq!(tiny().encode("", 64), [0, 2]);
    }

    #[test]
    fn merges_unknowns_and_respects_the_limit() {
        assert_eq!(tiny().encode("a??b", 64), [0, 4, 5, 3, 6, 2]);
        assert_eq!(tiny().encode("ab ab ab ab", 4), [0, 8, 8, 2]);
    }
}

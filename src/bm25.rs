//! Inverted index with BM25 ranking, updated in place.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;

use crate::analyze::{Analyzer, is_cyrillic, words};
use crate::codec::{Reader, Writer, corrupt};

const K1: f32 = 1.2;
const B: f32 = 0.75;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Posting {
    doc: u32,
    count: u32,
}

#[derive(Default)]
pub struct Bm25 {
    analyzer: Analyzer,
    /// Term to its documents, sorted by document id.
    postings: HashMap<String, Vec<Posting>>,
    /// Number of terms in each document; `None` for an unused id.
    lengths: Vec<Option<u32>>,
    docs: usize,
    total: u64,
    /// Cyrillic words as written, with the number of documents they occur in. A query
    /// typed in Latin letters is resolved against these.
    lexicon: HashMap<String, u32>,
}

impl Bm25 {
    pub fn new(analyzer: Analyzer) -> Self {
        Bm25 { analyzer, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.docs
    }

    pub fn is_empty(&self) -> bool {
        self.docs == 0
    }

    pub fn analyzer(&self) -> Analyzer {
        self.analyzer
    }

    pub fn lexicon(&self) -> &HashMap<String, u32> {
        &self.lexicon
    }

    fn count(&self, text: &str) -> (HashMap<String, u32>, u32) {
        let mut counts = HashMap::new();
        let mut length = 0;
        self.analyzer.terms(text, |t| {
            *counts.entry(t).or_insert(0) += 1;
            length += 1;
        });
        (counts, length)
    }

    fn cyrillic(text: &str) -> HashSet<String> {
        words(text).filter(|w| is_cyrillic(w.1)).map(|w| w.1.to_lowercase()).collect()
    }

    /// Add a document under an unused id.
    pub fn insert(&mut self, doc: u32, text: &str) {
        let at = doc as usize;
        self.lengths.resize(self.lengths.len().max(at + 1), None);
        assert!(self.lengths[at].is_none(), "document {doc} exists");
        let (counts, length) = self.count(text);
        for (term, count) in counts {
            let list = self.postings.entry(term).or_default();
            let place = list.partition_point(|p| p.doc < doc);
            list.insert(place, Posting { doc, count });
        }
        for word in Self::cyrillic(text) {
            *self.lexicon.entry(word).or_insert(0) += 1;
        }
        self.lengths[at] = Some(length);
        self.docs += 1;
        self.total += u64::from(length);
    }

    /// Remove a document. `text` must be what it was inserted with.
    pub fn remove(&mut self, doc: u32, text: &str) {
        let Some(length) = self.lengths.get_mut(doc as usize).and_then(Option::take) else { return };
        for term in self.count(text).0.into_keys() {
            if let Some(list) = self.postings.get_mut(&term) {
                if let Ok(at) = list.binary_search_by_key(&doc, |p| p.doc) {
                    list.remove(at);
                }
                if list.is_empty() {
                    self.postings.remove(&term);
                }
            }
        }
        for word in Self::cyrillic(text) {
            if let Some(n) = self.lexicon.get_mut(&word) {
                *n -= 1;
                if *n == 0 {
                    self.lexicon.remove(&word);
                }
            }
        }
        self.docs -= 1;
        self.total -= u64::from(length);
    }

    /// The best `k` documents. Each group holds spellings of one query word: together they
    /// act as a single term, so a word with many spellings does not count several times.
    pub fn search(&self, groups: &[Vec<String>], k: usize) -> Vec<(u32, f32)> {
        let average = self.total as f32 / self.docs.max(1) as f32;
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for group in groups {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            let unique: HashSet<&String> = group.iter().collect();
            for p in unique.into_iter().filter_map(|t| self.postings.get(t)).flatten() {
                *counts.entry(p.doc).or_insert(0) += p.count;
            }
            let df = counts.len() as f32;
            let idf = (1.0 + (self.docs as f32 - df + 0.5) / (df + 0.5)).ln();
            for (doc, count) in counts {
                let length = self.lengths[doc as usize].unwrap_or(0) as f32;
                let tf = count as f32;
                let norm = K1 * (1.0 - B + B * length / average);
                *scores.entry(doc).or_insert(0.0) += idf * tf * (K1 + 1.0) / (tf + norm);
            }
        }
        // Scores are positive, so their bits sort like the numbers. Ties go to the lower id.
        let mut heap: BinaryHeap<(u32, std::cmp::Reverse<u32>)> =
            scores.into_iter().map(|(d, s)| (s.to_bits(), std::cmp::Reverse(d))).collect();
        let best = std::iter::from_fn(|| heap.pop());
        best.take(k).map(|(s, d)| (d.0, f32::from_bits(s))).collect()
    }

    pub fn write(&self, w: &mut Writer) {
        w.u8(u8::from(self.analyzer.stem));
        w.var(self.lengths.len() as u64);
        for length in &self.lengths {
            w.var(length.map_or(0, |n| u64::from(n) + 1));
        }
        let mut terms: Vec<_> = self.postings.iter().collect();
        terms.sort_unstable_by_key(|t| t.0);
        w.var(terms.len() as u64);
        for (term, list) in terms {
            w.str(term);
            w.var(list.len() as u64);
            let mut last = 0;
            for p in list {
                w.var(u64::from(p.doc - last));
                w.var(u64::from(p.count));
                last = p.doc;
            }
        }
        let mut lexicon: Vec<_> = self.lexicon.iter().collect();
        lexicon.sort_unstable();
        w.var(lexicon.len() as u64);
        for (word, n) in lexicon {
            w.str(word);
            w.var(u64::from(*n));
        }
    }

    pub fn read(r: &mut Reader) -> io::Result<Self> {
        let mut index = Bm25::new(Analyzer { stem: r.u8()? != 0 });
        for _ in 0..r.count()? {
            let length = r.var32()?.checked_sub(1);
            index.docs += usize::from(length.is_some());
            index.total += u64::from(length.unwrap_or(0));
            index.lengths.push(length);
        }
        for _ in 0..r.count()? {
            let term = r.str()?.to_string();
            let n = r.count()?;
            let mut list = Vec::with_capacity(n);
            let mut doc = 0u32;
            for i in 0..n {
                let step = r.var32()?;
                doc = doc.checked_add(step).ok_or_else(|| corrupt("document id"))?;
                let known = index.lengths.get(doc as usize).is_some_and(Option::is_some);
                if !known || i > 0 && step == 0 {
                    return Err(corrupt("posting list"));
                }
                list.push(Posting { doc, count: r.var32()? });
            }
            index.postings.insert(term, list);
        }
        for _ in 0..r.count()? {
            let word = r.str()?.to_string();
            index.lexicon.insert(word, r.var32()?.max(1));
        }
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups(query: &str) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        Analyzer::default().terms(query, |t| out.push(vec![t]));
        out
    }

    fn index(texts: &[&str]) -> Bm25 {
        let mut b = Bm25::new(Analyzer::default());
        for (i, t) in texts.iter().enumerate() {
            b.insert(i as u32, t);
        }
        b
    }

    fn bytes(b: &Bm25) -> Vec<u8> {
        let mut w = Writer::default();
        b.write(&mut w);
        w.0
    }

    #[test]
    fn scores_follow_the_formula() {
        let b = index(&["apple banana", "apple apple cherry cherry", "banana"]);
        let got = b.search(&groups("apple"), 10);
        // N = 3, df = 2, average length = 7/3.
        let idf = (1.0f32 + 1.5 / 2.5).ln();
        let score = |tf: f32, len: f32| idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / (7.0 / 3.0)));
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [1, 0]);
        assert!((got[0].1 - score(2.0, 4.0)).abs() < 1e-6);
        assert!((got[1].1 - score(1.0, 2.0)).abs() < 1e-6);
    }

    #[test]
    fn a_group_is_one_term() {
        let b = index(&["хот town", "хот", "other"]);
        let both = b.search(&[vec!["хот".into(), "town".into(), "хот".into()]], 10);
        let idf = (1.0f32 + 1.5 / 2.5).ln();
        assert!(both[0].1 < idf * 2.2, "one group cannot exceed one saturated term");
        assert_eq!(both.len(), 2);
    }

    #[test]
    fn removing_restores_the_previous_index() {
        let mut b = index(&["хот суурин газар", "running tests in городе"]);
        let before = bytes(&b);
        b.insert(2, "хот running parseHttp шинэ үг");
        assert_ne!(bytes(&b), before);
        b.remove(2, "хот running parseHttp шинэ үг");
        b.lengths.pop();
        assert_eq!(bytes(&b), before);
        b.remove(7, "never there");
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn round_trip_and_damage() {
        let b = index(&["one two three", "", "two сайн байна уу"]);
        let raw = bytes(&b);
        let back = Bm25::read(&mut Reader(&raw)).unwrap();
        assert_eq!(bytes(&back), raw);
        assert_eq!(b.search(&groups("two"), 5), back.search(&groups("two"), 5));
        for cut in 0..raw.len() {
            assert!(Bm25::read(&mut Reader(&raw[..cut])).is_err());
        }
    }

    #[test]
    fn empty_index_and_query() {
        assert!(Bm25::default().search(&groups("x"), 5).is_empty());
        assert!(index(&["a"]).search(&[], 5).is_empty());
    }
}

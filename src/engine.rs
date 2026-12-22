//! The searchable state: files, passages, both indexes, and how their results combine.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::Arc;

use serde::Serialize;

use crate::analyze::{Analyzer, words};
use crate::bm25::Bm25;
use crate::chunk::Piece;
use crate::codec::{Reader, Writer, corrupt};
use crate::hnsw::{Hnsw, Params, quantize};
use crate::model::{self, DIM};
use crate::scan::Stamp;
use crate::snippet::{self, Span};
use crate::translit;

/// Passages taken from each index before the two rankings are combined.
const DEPTH: usize = 200;
const EF_SEARCH: usize = 256;
/// Below this size comparing with everything is as fast as the graph, and exact.
const EXACT_BELOW: usize = 2000;
/// The constant from Cormack et al. (2009), not tuned here.
const RRF: f32 = 60.0;

/// What is known about a file, whether or not its text is indexed.
#[derive(Clone, Debug, PartialEq)]
pub struct FileInfo {
    pub stamp: Stamp,
    /// When the file was read, in nanoseconds since 1970.
    pub seen_ns: i64,
    pub hash: u128,
    /// Why the text is not indexed; empty if it is.
    pub note: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    pub piece: Piece,
    pub vector: Vec<i8>,
}

/// One step of an update. The log on disk is a list of these.
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    Put {
        path: String,
        info: FileInfo,
        passages: Vec<Passage>,
    },
    /// The content is the same but the file was touched.
    Touch {
        path: String,
        info: FileInfo,
    },
    Delete {
        path: String,
    },
}

struct Chunk {
    path: Arc<str>,
    first: bool,
    piece: Piece,
}

pub struct FileEntry {
    pub info: FileInfo,
    chunks: Vec<u32>,
}

pub struct Index {
    files: BTreeMap<Arc<str>, FileEntry>,
    chunks: Vec<Option<Chunk>>,
    words: Bm25,
    vectors: Hnsw,
    /// No passage id below this is free.
    first_free: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Hybrid,
    Keyword,
    Vector,
}

impl Mode {
    pub fn parse(name: &str) -> Option<Mode> {
        match name {
            "hybrid" => Some(Mode::Hybrid),
            "keyword" => Some(Mode::Keyword),
            "vector" => Some(Mode::Vector),
            _ => None,
        }
    }
}

#[derive(Serialize, Debug, Clone)]
pub struct Hit {
    pub path: String,
    /// Line number, or page number for a PDF.
    pub line: u32,
    pub page: bool,
    pub snippet: Vec<Span>,
    /// Place in each ranking, from 1.
    pub keyword_rank: Option<usize>,
    pub vector_rank: Option<usize>,
}

#[derive(Serialize, Debug, Default)]
pub struct Answer {
    pub hits: Vec<Hit>,
    /// The Cyrillic reading, if the query was Mongolian in Latin letters.
    pub read_as: Option<String>,
}

impl Default for Index {
    fn default() -> Self {
        Self::new(Analyzer::default())
    }
}

/// File name first, so that a file can be found by its name.
fn searchable(chunk: &Chunk) -> String {
    let name = Path::new(&*chunk.path).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if chunk.first { format!("{name}\n{}", chunk.piece.text) } else { chunk.piece.text.clone() }
}

/// The parts of a query in quotation marks.
fn phrases(query: &str) -> Vec<String> {
    let parts: Vec<&str> = query.split(['"', '“', '”', '«', '»']).collect();
    // A quote that is never closed is not a phrase, so the last part never counts.
    let inside = parts[..parts.len() - 1].iter().skip(1).step_by(2);
    inside.map(|p| fold(p)).filter(|p| !p.is_empty()).collect()
}

/// Lower case, with every run of white space as one space.
fn fold(text: &str) -> String {
    text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Index {
    pub fn new(analyzer: Analyzer) -> Self {
        Index {
            files: BTreeMap::new(),
            chunks: Vec::new(),
            words: Bm25::new(analyzer),
            vectors: Hnsw::new(DIM, Params::default()),
            first_free: 0,
        }
    }

    pub fn files(&self) -> impl Iterator<Item = (&str, &FileEntry)> {
        self.files.iter().map(|(p, f)| (&**p, f))
    }

    pub fn file(&self, path: &str) -> Option<&FileInfo> {
        self.files.get(path).map(|f| &f.info)
    }

    pub fn passages(&self) -> usize {
        self.words.len()
    }

    pub fn vectors(&self) -> &Hnsw {
        &self.vectors
    }

    pub fn apply(&mut self, change: Change) {
        match change {
            Change::Delete { path } => self.delete(&path),
            Change::Touch { path, info } => {
                if let Some(file) = self.files.get_mut(path.as_str()) {
                    file.info = info;
                }
            }
            Change::Put { path, info, passages } => {
                self.delete(&path);
                let path: Arc<str> = path.into();
                let mut ids = Vec::with_capacity(passages.len());
                let mut free = self.first_free;
                for passage in passages {
                    // Ids of deleted passages return only after `consolidate`.
                    while self.chunks.get(free).is_some_and(Option::is_some)
                        || !self.vectors.is_free(free as u32)
                    {
                        free += 1;
                    }
                    let chunk = Chunk { path: path.clone(), first: ids.is_empty(), piece: passage.piece };
                    self.words.insert(free as u32, &searchable(&chunk));
                    self.vectors.insert(free as u32, &passage.vector);
                    if free >= self.chunks.len() {
                        self.chunks.resize_with(free + 1, || None);
                    }
                    self.chunks[free] = Some(chunk);
                    ids.push(free as u32);
                }
                self.first_free = free;
                self.files.insert(path, FileEntry { info, chunks: ids });
            }
        }
    }

    fn delete(&mut self, path: &str) {
        let Some(file) = self.files.remove(path) else { return };
        for id in file.chunks {
            if let Some(chunk) = self.chunks[id as usize].take() {
                self.words.remove(id, &searchable(&chunk));
                self.vectors.delete(id);
            }
        }
    }

    /// Finish a series of changes: repair the graph and forget deleted vectors.
    pub fn consolidate(&mut self) {
        self.vectors.consolidate();
        self.first_free = 0;
    }

    pub fn search(&self, query: &str, mode: Mode, count: usize) -> Answer {
        let analyzer = self.words.analyzer();
        let reading = translit::read(query, self.words.lexicon());
        let mut groups: Vec<Vec<String>> = Vec::new();
        for (_, word) in words(query) {
            let mut group = Vec::new();
            analyzer.word_terms(word, &mut |t| group.push(t));
            // The parts of an identifier are words of their own.
            let parts = if group.len() > 1 { group.split_off(1) } else { Vec::new() };
            for option in reading.options(word) {
                analyzer.word_terms(option, &mut |t| group.push(t));
            }
            groups.push(group);
            groups.extend(parts.into_iter().map(|p| vec![p]));
        }
        groups.retain(|g| !g.is_empty());
        groups.sort();
        groups.dedup();
        if groups.is_empty() || self.words.is_empty() {
            return Answer::default();
        }

        // With a quoted phrase only passages that contain it count, however low they rank.
        let phrases = phrases(query);
        let depth = if phrases.is_empty() { DEPTH } else { usize::MAX };
        let pick = |mut found: Vec<(u32, f32)>| {
            if !phrases.is_empty() {
                found.retain(|f| {
                    let text =
                        self.chunks[f.0 as usize].as_ref().map_or(String::new(), |c| fold(&c.piece.text));
                    phrases.iter().all(|p| text.contains(p))
                });
                found.truncate(DEPTH);
            }
            found
        };
        let keyword = if mode == Mode::Vector { Vec::new() } else { pick(self.words.search(&groups, depth)) };
        let vector = if mode == Mode::Keyword {
            Vec::new()
        } else {
            let q = quantize(&model::shared().query(&reading.text));
            if self.vectors.len() < EXACT_BELOW || !phrases.is_empty() {
                pick(self.vectors.search_exact(&q, depth))
            } else {
                self.vectors.search(&q, DEPTH, EF_SEARCH)
            }
        };

        let terms: HashSet<String> = groups.into_iter().flatten().collect();
        let hits = self
            .fuse(&keyword, &vector)
            .into_iter()
            .take(count)
            .filter_map(|(id, keyword_rank, vector_rank)| {
                let chunk = self.chunks[id as usize].as_ref()?;
                Some(Hit {
                    path: chunk.path.to_string(),
                    line: chunk.piece.line,
                    page: crate::extract::is_pdf(&chunk.path),
                    snippet: snippet::make(&chunk.piece.text, &terms, analyzer),
                    keyword_rank,
                    vector_rank,
                })
            })
            .collect();
        Answer { hits, read_as: reading.changed.then_some(reading.text) }
    }

    /// Reciprocal rank fusion of files, each represented by its best passage. BM25 scores and
    /// cosines have unrelated scales; ranks need no calibration.
    fn fuse(
        &self,
        keyword: &[(u32, f32)],
        vector: &[(u32, f32)],
    ) -> Vec<(u32, Option<usize>, Option<usize>)> {
        #[derive(Default)]
        struct Both {
            places: [Option<(usize, u32)>; 2],
        }
        let mut files: HashMap<&str, Both> = HashMap::new();
        for (side, list) in [keyword, vector].into_iter().enumerate() {
            let mut rank = 0;
            for &(id, _) in list {
                let Some(chunk) = &self.chunks[id as usize] else { continue };
                let place = &mut files.entry(&chunk.path).or_default().places[side];
                if place.is_none() {
                    rank += 1;
                    *place = Some((rank, id));
                }
            }
        }
        let mut order: Vec<_> = files
            .into_iter()
            .map(|(path, both)| {
                let score: f32 = both.places.iter().flatten().map(|p| 1.0 / (RRF + p.0 as f32)).sum();
                let (_, id) = *both.places.iter().flatten().min().expect("a file has a rank");
                (score, path, id, both.places.map(|p| p.map(|p| p.0)))
            })
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        order.into_iter().map(|(_, _, id, [k, v])| (id, k, v)).collect()
    }

    pub fn write(&self, w: &mut Writer) {
        w.var(self.chunks.len() as u64);
        w.var(self.files.len() as u64);
        for (path, file) in &self.files {
            w.str(path);
            write_info(w, &file.info);
            w.var(file.chunks.len() as u64);
            for &id in &file.chunks {
                let chunk = self.chunks[id as usize].as_ref().expect("a file's passage exists");
                w.var(u64::from(id));
                w.var(u64::from(chunk.piece.line));
                w.str(&chunk.piece.text);
            }
        }
        self.words.write(w);
        self.vectors.write(w);
    }

    pub fn read(r: &mut Reader) -> io::Result<Index> {
        let slots = r.count()?;
        let mut chunks: Vec<Option<Chunk>> = Vec::new();
        chunks.resize_with(slots, || None);
        let mut files = BTreeMap::new();
        for _ in 0..r.count()? {
            let path: Arc<str> = r.str()?.into();
            let info = read_info(r)?;
            let mut ids = Vec::new();
            for _ in 0..r.count()? {
                let (id, line) = (r.var32()?, r.var32()?);
                let piece = Piece { line, text: r.str()?.to_string() };
                match chunks.get_mut(id as usize) {
                    Some(slot @ None) => {
                        *slot = Some(Chunk { path: path.clone(), first: ids.is_empty(), piece });
                    }
                    _ => return Err(corrupt("passage id")),
                }
                ids.push(id);
            }
            files.insert(path, FileEntry { info, chunks: ids });
        }
        let index = Index { files, chunks, words: Bm25::read(r)?, vectors: Hnsw::read(r)?, first_free: 0 };
        let count = index.chunks.iter().flatten().count();
        let linked =
            (0..slots as u32).all(|i| index.chunks[i as usize].is_some() == index.vectors.contains(i));
        if !r.0.is_empty() || !linked || index.words.len() != count || index.vectors.len() != count {
            return Err(corrupt("parts disagree"));
        }
        Ok(index)
    }
}

fn write_info(w: &mut Writer, info: &FileInfo) {
    w.u64(info.stamp.modified_ns as u64);
    w.var(info.stamp.size);
    w.u64(info.seen_ns as u64);
    w.u128(info.hash);
    w.str(&info.note);
}

fn read_info(r: &mut Reader) -> io::Result<FileInfo> {
    let modified_ns = r.u64()? as i64;
    let stamp = Stamp { modified_ns, size: r.var()? };
    Ok(FileInfo { stamp, seen_ns: r.u64()? as i64, hash: r.u128()?, note: r.str()?.to_string() })
}

impl Change {
    pub fn write(&self, w: &mut Writer) {
        match self {
            Change::Delete { path } => {
                w.u8(0);
                w.str(path);
            }
            Change::Touch { path, info } => {
                w.u8(1);
                w.str(path);
                write_info(w, info);
            }
            Change::Put { path, info, passages } => {
                w.u8(2);
                w.str(path);
                write_info(w, info);
                w.var(passages.len() as u64);
                for p in passages {
                    w.var(u64::from(p.piece.line));
                    w.str(&p.piece.text);
                    w.i8s(&p.vector);
                }
            }
        }
    }

    pub fn read(r: &mut Reader) -> io::Result<Change> {
        let kind = r.u8()?;
        let path = r.str()?.to_string();
        let change = match kind {
            0 => Change::Delete { path },
            1 => Change::Touch { path, info: read_info(r)? },
            2 => {
                let info = read_info(r)?;
                let mut passages = Vec::new();
                for _ in 0..r.count()? {
                    let piece = Piece { line: r.var32()?, text: r.str()?.to_string() };
                    passages.push(Passage { piece, vector: r.i8s(DIM)? });
                }
                Change::Put { path, info, passages }
            }
            _ => return Err(corrupt("unknown change")),
        };
        if r.0.is_empty() { Ok(change) } else { Err(corrupt("extra data in a change")) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(texts: &[(&str, &str)]) -> Index {
        let mut index = Index::default();
        let bodies: Vec<String> = texts.iter().map(|t| t.1.to_string()).collect();
        for ((path, text), v) in texts.iter().zip(model::shared().passages(&bodies, 2)) {
            let passage = Passage { piece: Piece { line: 1, text: text.to_string() }, vector: quantize(&v) };
            index.apply(Change::Put { path: path.to_string(), info: info(), passages: vec![passage] });
        }
        index
    }

    fn info() -> FileInfo {
        FileInfo { stamp: Stamp { modified_ns: 1, size: 2 }, seen_ns: 3, hash: 4, note: String::new() }
    }

    fn paths(index: &Index, query: &str, mode: Mode) -> Vec<String> {
        index.search(query, mode, 10).hits.into_iter().map(|h| h.path).collect()
    }

    fn sample() -> Index {
        index(&[
            ("/d/cat.txt", "A cat is a small animal that people keep at home."),
            ("/d/tax.txt", "The deadline for the income tax return is the end of April."),
            ("/d/өвөл.txt", "Өвөл бол жилийн хамгийн хүйтэн улирал юм."),
            ("/d/номын сан.txt", "Оюутнууд номын санд суудаг."),
        ])
    }

    #[test]
    fn latin_query_finds_cyrillic_text() {
        let index = sample();
        for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
            assert_eq!(paths(&index, "huiten uliral", mode)[0], "/d/өвөл.txt", "{mode:?}");
        }
        assert_eq!(index.search("huiten uliral", Mode::Hybrid, 1).read_as.unwrap(), "хүйтэн улирал");
        assert!(index.search("income tax", Mode::Hybrid, 1).read_as.is_none());
    }

    #[test]
    fn meaning_is_found_without_shared_words() {
        let index = sample();
        assert_eq!(paths(&index, "domestic pets", Mode::Vector)[0], "/d/cat.txt");
        assert!(paths(&index, "domestic pets", Mode::Keyword).is_empty());
        assert_eq!(paths(&index, "cold season", Mode::Vector)[0], "/d/өвөл.txt", "across languages");
    }

    #[test]
    fn file_names_count_as_words() {
        assert_eq!(paths(&sample(), "tax.txt", Mode::Keyword)[0], "/d/tax.txt");
    }

    #[test]
    fn quoted_phrases_must_occur() {
        let index = sample();
        assert_eq!(paths(&index, "\"income  TAX\" home", Mode::Hybrid), ["/d/tax.txt"]);
        assert!(paths(&index, "\"tax income\"", Mode::Hybrid).is_empty());
        assert_eq!(paths(&index, "«номын санд»", Mode::Vector), ["/d/номын сан.txt"]);
        assert_eq!(phrases("a \"b"), [""; 0]);
    }

    #[test]
    fn empty_queries_and_indexes() {
        assert!(sample().search("", Mode::Hybrid, 5).hits.is_empty());
        assert!(sample().search("?!", Mode::Hybrid, 5).hits.is_empty());
        assert!(Index::default().search("cat", Mode::Hybrid, 5).hits.is_empty());
    }

    #[test]
    fn replace_and_delete() {
        let mut index = sample();
        index.apply(Change::Delete { path: "/d/cat.txt".into() });
        index.apply(Change::Delete { path: "/not/there".into() });
        index.apply(Change::Put { path: "/d/tax.txt".into(), info: info(), passages: Vec::new() });
        index.consolidate();
        assert_eq!(index.passages(), 2);
        assert!(
            !paths(&index, "cat tax", Mode::Hybrid).iter().any(|p| p.contains("cat") || p.contains("tax"))
        );
        let mut w = Writer::default();
        index.write(&mut w);
        let back = Index::read(&mut Reader(&w.0)).unwrap();
        assert_eq!(paths(&back, "өвөл", Mode::Hybrid), paths(&index, "өвөл", Mode::Hybrid));
        assert!(!String::from_utf8_lossy(&w.0).contains("small animal"), "deleted text is gone");
    }
}

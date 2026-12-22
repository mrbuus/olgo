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

        let keyword = if mode == Mode::Vector { Vec::new() } else { self.words.search(&groups, DEPTH) };
        let vector = if mode == Mode::Keyword {
            Vec::new()
        } else {
            let q = quantize(&model::shared().query(&reading.text));
            if self.vectors.len() < EXACT_BELOW {
                self.vectors.search_exact(&q, DEPTH)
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

//! Bring the index up to date with the chosen folders, reading only what changed.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::chunk::Piece;
use crate::engine::{Change, FileInfo, Passage};
use crate::extract::{self, Limits, is_pdf};
use crate::hnsw::quantize;
use crate::model;
use crate::scan::{self, Stamp};
use crate::store::{Writing, create_dir, write_atomic};

/// Embed this many passages at a time. Work done before a crash is lost at most this far.
const BATCH: usize = 64;
/// A file changed this recently may change again without its time stamp moving.
const RACY_NS: i64 = 2_000_000_000;

#[derive(Serialize, Deserialize, Default)]
pub struct Config {
    pub folders: Vec<PathBuf>,
}

impl Config {
    pub fn load(dir: &Path) -> io::Result<Config> {
        match std::fs::read(dir.join("config.json")) {
            Ok(data) => serde_json::from_slice(&data)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("config.json: {e}"))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e),
        }
    }

    pub fn save(&self, dir: &Path) -> io::Result<()> {
        create_dir(dir)?;
        write_atomic(&dir.join("config.json"), &[&serde_json::to_vec_pretty(self)?])
    }
}

pub struct Options {
    /// The olgo executable, started again to read PDFs in isolation.
    pub program: PathBuf,
    pub threads: usize,
    pub limits: Limits,
    /// Ignore the existing index and start over.
    pub rebuild: bool,
}

#[derive(Default, Debug)]
pub struct Report {
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub passages: usize,
    /// Files left out by name, and places that could not be read.
    pub skipped: Vec<(PathBuf, String)>,
    pub unreadable: Vec<PathBuf>,
}

struct Pending {
    path: String,
    info: FileInfo,
    pieces: Vec<Piece>,
}

pub fn update(
    dir: &Path,
    folders: &[PathBuf],
    options: &Options,
    progress: &mut dyn FnMut(usize, usize),
) -> io::Result<Report> {
    let mut store = Writing::open(dir, options.rebuild)?;
    let scan = scan::walk(folders, &dir.canonicalize()?);
    let mut report = Report {
        skipped: scan.skipped.into_iter().map(|(p, why)| (p, why.to_string())).collect(),
        unreadable: scan.unreadable,
        ..Report::default()
    };

    let present: HashSet<&str> = scan.files.iter().filter_map(|p| p.to_str()).collect();
    let gone: Vec<String> = store
        .index
        .files()
        .map(|f| f.0)
        // An unplugged disk or a locked folder is not the same as deleted files.
        .filter(|p| !present.contains(p) && !report.unreadable.iter().any(|u| Path::new(p).starts_with(u)))
        .map(str::to_string)
        .collect();
    for path in gone {
        store.apply(Change::Delete { path })?;
        report.removed += 1;
    }

    let total = scan.files.len();
    let mut batch: Vec<Pending> = Vec::new();
    let mut waiting = 0;
    for (done, path) in scan.files.iter().enumerate() {
        progress(done, total);
        let name = path.to_str().expect("scan returns UTF-8 paths");
        let known = store.index.file(name).cloned();
        if let (Some(old), Ok(stamp)) = (&known, Stamp::read(path))
            && old.stamp == stamp
            && old.seen_ns.saturating_sub(stamp.modified_ns) > RACY_NS
        {
            report.unchanged += 1;
            continue;
        }
        let seen_ns = now_ns();
        let limit = if is_pdf(name) { options.limits.pdf_bytes } else { options.limits.text_bytes };
        let read = scan::open(path).and_then(|(file, stamp)| Ok((scan::read_up_to(file, limit)?, stamp)));
        let (data, stamp) = match read {
            Ok(read) => read,
            Err(error) => {
                // Deleted since the scan, or no permission: do not keep old text around.
                report.skipped.push((path.clone(), error.to_string()));
                if known.is_some() {
                    store.apply(Change::Delete { path: name.to_string() })?;
                    report.removed += 1;
                }
                continue;
            }
        };
        let hash = data.as_deref().map_or(0, fingerprint);
        let mut info = FileInfo { stamp, seen_ns, hash, note: String::new() };
        if let Some(old) = &known
            && old.hash == hash
            && data.is_some()
        {
            info.note.clone_from(&old.note);
            store.apply(Change::Touch { path: name.to_string(), info })?;
            report.unchanged += 1;
            continue;
        }
        let pieces = match data {
            None => Err("too large"),
            Some(data) if is_pdf(name) => extract::pdf(data, &options.program, options.limits.text_bytes),
            Some(data) => extract::text(&data),
        };
        let pieces = pieces.unwrap_or_else(|why| {
            info.note = why.to_string();
            Vec::new()
        });
        if known.is_some() {
            report.updated += 1;
        } else {
            report.added += 1;
        }
        report.passages += pieces.len();
        waiting += pieces.len();
        batch.push(Pending { path: name.to_string(), info, pieces });
        if waiting >= BATCH || batch.len() >= 1000 {
            embed(&mut store, std::mem::take(&mut batch), options.threads)?;
            waiting = 0;
        }
    }
    embed(&mut store, batch, options.threads)?;
    progress(total, total);
    store.commit()?;
    Ok(report)
}

fn embed(store: &mut Writing, batch: Vec<Pending>, threads: usize) -> io::Result<()> {
    let texts: Vec<String> = batch.iter().flat_map(|f| f.pieces.iter().map(|p| p.text.clone())).collect();
    let vectors = if texts.is_empty() { Vec::new() } else { model::shared().passages(&texts, threads) };
    let mut vectors = vectors.into_iter();
    for file in batch {
        let passages = file
            .pieces
            .into_iter()
            .zip(vectors.by_ref())
            .map(|(piece, v)| Passage { piece, vector: quantize(&v) })
            .collect();
        store.apply(Change::Put { path: file.path, info: file.info, passages })?;
    }
    Ok(())
}

fn now_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i64)
}

/// FNV-1a with 128 bits: enough to notice edits, not meant to resist an attacker.
fn fingerprint(data: &[u8]) -> u128 {
    data.iter().fold(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d, |hash, &b| {
        (hash ^ u128::from(b)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013B)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_test_vectors() {
        assert_eq!(fingerprint(b""), 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d);
        assert_eq!(fingerprint(b"a"), 0xd228_cb69_6f1a_8caf_7891_2b70_4e4a_8964);
    }
}

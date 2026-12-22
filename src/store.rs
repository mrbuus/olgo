//! Crash-safe storage.
//!
//! `index.olgo` is a complete snapshot, only ever replaced by an atomic rename. `log.olgo`
//! holds the changes made since, one checksummed record at a time, each synced before the
//! next step. Both carry a generation number: a log only applies to the snapshot with the
//! same number, so a crash between writing a snapshot and clearing the log is harmless.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::codec::{Reader, Writer, corrupt, crc32};
use crate::engine::{Change, Index};

const SNAPSHOT_MAGIC: &[u8; 8] = b"OLGOIDX1";
const LOG_MAGIC: &[u8; 8] = b"OLGOLOG1";
const SNAPSHOT_HEADER: usize = 28;
const LOG_HEADER: usize = 20;

/// Identifies a state on disk, to notice that another process changed it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Version {
    pub generation: u64,
    pub log_bytes: u64,
}

pub struct Loaded {
    pub index: Index,
    pub version: Version,
    /// Bytes at the end of the log that were not a complete record.
    pub dropped: u64,
}

fn snapshot_path(dir: &Path) -> PathBuf {
    dir.join("index.olgo")
}

fn log_path(dir: &Path) -> PathBuf {
    dir.join("log.olgo")
}

fn read_optional(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Create the data folder, readable by its owner only.
pub fn create_dir(dir: &Path) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(dir)
}

/// Replace `path` so that a crash leaves either the old or the new content.
pub fn write_atomic(path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    let mut file = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&temporary)?;
    for part in parts {
        file.write_all(part)?;
    }
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    File::open(path.parent().expect("a file has a folder"))?.sync_all()
}

/// Read the current state without changing anything on disk.
pub fn load(dir: &Path) -> io::Result<Loaded> {
    // A writer may replace the snapshot and then the log while we read, so check again.
    for _ in 0..20 {
        let snapshot = read_optional(&snapshot_path(dir))?;
        let log = read_optional(&log_path(dir))?;
        let (index, generation) = match &snapshot {
            Some(data) => read_snapshot(data)?,
            None => (Index::default(), 0),
        };
        if snapshot_generation(dir)? != generation {
            continue;
        }
        return Ok(replay(index, generation, log.as_deref().unwrap_or(&[])));
    }
    Err(io::Error::other("the index is changing too quickly to read"))
}

/// The version on disk, without loading the index.
pub fn current(dir: &Path) -> io::Result<Version> {
    let log_bytes = fs::metadata(log_path(dir)).map_or(0, |m| m.len());
    Ok(Version { generation: snapshot_generation(dir)?, log_bytes })
}

fn snapshot_generation(dir: &Path) -> io::Result<u64> {
    let mut header = [0; 16];
    match File::open(snapshot_path(dir)) {
        Ok(mut f) => f.read_exact(&mut header).map_err(|_| corrupt("snapshot header"))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    }
    Ok(u64::from_le_bytes(header[8..].try_into().expect("eight bytes")))
}

/// Header: magic, generation, body length, CRC of the first 24 bytes and the body.
fn snapshot_header(generation: u64, body: &[u8]) -> Vec<u8> {
    let mut w = Writer(SNAPSHOT_MAGIC.to_vec());
    w.u64(generation);
    w.u64(body.len() as u64);
    let check = crc32(&w.0) ^ crc32(body).rotate_left(1);
    w.u32(check);
    w.0
}

fn read_snapshot(data: &[u8]) -> io::Result<(Index, u64)> {
    if data.len() < SNAPSHOT_HEADER {
        return Err(corrupt("snapshot header"));
    }
    let (header, body) = data.split_at(SNAPSHOT_HEADER);
    if header[..7] == SNAPSHOT_MAGIC[..7] && header[7] != SNAPSHOT_MAGIC[7] {
        return Err(corrupt("made by another version of olgo"));
    }
    let generation = u64::from_le_bytes(header[8..16].try_into().expect("eight bytes"));
    if snapshot_header(generation, body) != header {
        return Err(corrupt("snapshot checksum"));
    }
    Ok((Index::read(&mut Reader(body))?, generation))
}

fn log_header(generation: u64) -> Vec<u8> {
    let mut w = Writer(LOG_MAGIC.to_vec());
    w.u64(generation);
    let check = crc32(&w.0);
    w.u32(check);
    w.0
}

/// Apply every intact record. Reading stops at the first bad one: after a crash that is
/// the unfinished last record, and after other damage the lost files are simply missing
/// from the index, so the next `olgo index` reads them again.
fn replay(mut index: Index, generation: u64, log: &[u8]) -> Loaded {
    let mut good = 0;
    if log.starts_with(&log_header(generation)) {
        good = LOG_HEADER;
        while let Some((change, size)) = read_record(&log[good..]) {
            index.apply(change);
            good += size;
        }
    }
    let stale = log.len() >= LOG_HEADER && good == 0;
    Loaded {
        index,
        version: Version { generation, log_bytes: log.len() as u64 },
        dropped: if stale { 0 } else { (log.len() - good) as u64 },
    }
}

fn read_record(data: &[u8]) -> Option<(Change, usize)> {
    let mut r = Reader(data);
    let (size, check) = (r.u32().ok()?, r.u32().ok()?);
    let body = r.take(size as usize).ok()?;
    if crc32(body) ^ size != check {
        return None;
    }
    Some((Change::read(&mut Reader(body)).ok()?, 8 + body.len()))
}

/// Exclusive access to the index. The lock is released when this is dropped or the
/// process dies.
pub struct Writing {
    dir: PathBuf,
    pub index: Index,
    generation: u64,
    log: File,
    changed: bool,
    _lock: File,
}

impl Writing {
    /// `fresh` starts from an empty index instead of the one on disk.
    pub fn open(dir: &Path, fresh: bool) -> io::Result<Writing> {
        create_dir(dir)?;
        let lock =
            OpenOptions::new().create(true).truncate(false).write(true).mode(0o600).open(dir.join("lock"))?;
        lock.try_lock().map_err(|e| match e {
            fs::TryLockError::WouldBlock => {
                io::Error::new(io::ErrorKind::WouldBlock, "another olgo process is updating the index")
            }
            fs::TryLockError::Error(e) => e,
        })?;
        let (index, generation) = if fresh {
            // Continue the numbering so that an old log can never match.
            (Index::default(), snapshot_generation(dir).unwrap_or(0))
        } else {
            let loaded = load(dir)?;
            (loaded.index, loaded.version.generation)
        };
        let log = OpenOptions::new().append(true).create(true).mode(0o600).open(log_path(dir))?;
        let mut writing =
            Writing { dir: dir.to_path_buf(), index, generation, log, changed: false, _lock: lock };
        // Fold what the log held into a snapshot, so that new records follow a clean start.
        if fresh || writing.log.metadata()?.len() != LOG_HEADER as u64 {
            writing.changed = true;
            writing.commit()?;
        }
        Ok(writing)
    }

    /// Record a change durably, then make it.
    pub fn apply(&mut self, change: Change) -> io::Result<()> {
        let mut body = Writer::default();
        change.write(&mut body);
        let size = u32::try_from(body.0.len()).map_err(|_| io::Error::other("file is too large"))?;
        let mut record = Writer::default();
        record.u32(size);
        record.u32(crc32(&body.0) ^ size);
        record.0.extend(&body.0);
        self.log.write_all(&record.0)?;
        self.log.sync_data()?;
        self.index.apply(change);
        self.changed = true;
        Ok(())
    }

    /// Write a new snapshot and start an empty log. Afterwards nothing that was deleted
    /// remains in the files.
    pub fn commit(&mut self) -> io::Result<()> {
        if !self.changed {
            return Ok(());
        }
        self.index.consolidate();
        let mut body = Writer::default();
        self.index.write(&mut body);
        let next = self.generation + 1;
        write_atomic(&snapshot_path(&self.dir), &[&snapshot_header(next, &body.0), &body.0])?;
        self.generation = next;
        write_atomic(&log_path(&self.dir), &[&log_header(next)])?;
        self.log = OpenOptions::new().append(true).open(log_path(&self.dir))?;
        self.changed = false;
        Ok(())
    }
}

//! What survives crashes and damage. Works on the store directly, with made-up vectors,
//! so that thousands of cases stay fast.

use std::fs;
use std::path::Path;

use olgo::chunk::Piece;
use olgo::codec::Writer;
use olgo::engine::{Change, FileInfo, Index, Mode, Passage};
use olgo::model::DIM;
use olgo::scan::Stamp;
use olgo::store::{self, Writing};

fn put(n: usize) -> Change {
    let passages = (0..2)
        .map(|k| Passage {
            piece: Piece { line: k + 1, text: format!("document{n} хэсэг{k} common words") },
            vector: (0..DIM).map(|i| ((i * (n * 2 + k as usize + 3)) % 251) as i8).collect(),
        })
        .collect();
    let stamp = Stamp { modified_ns: n as i64, size: n as u64 };
    let info = FileInfo { stamp, seen_ns: 5, hash: n as u128, note: String::new() };
    Change::Put { path: format!("/files/{n}.txt"), info, passages }
}

fn bytes(index: &Index) -> Vec<u8> {
    let mut w = Writer::default();
    index.write(&mut w);
    w.0
}

/// The state after the first `n` changes, in a comparable form.
fn state(index: &Index) -> Vec<String> {
    index.files().map(|f| f.0.to_string()).collect()
}

fn finds(index: &Index, word: &str) -> bool {
    !index.search(word, Mode::Keyword, 5).hits.is_empty()
}

fn log(dir: &Path) -> std::path::PathBuf {
    dir.join("log.olgo")
}

#[test]
fn every_change_is_durable_before_the_commit() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    for n in 0..5 {
        w.apply(put(n)).unwrap();
    }
    w.apply(Change::Delete { path: "/files/2.txt".into() }).unwrap();
    // As if the process was killed: nothing is written on drop.
    drop(w);
    let loaded = store::load(dir.path()).unwrap();
    assert_eq!(loaded.dropped, 0);
    assert_eq!(state(&loaded.index), ["/files/0.txt", "/files/1.txt", "/files/3.txt", "/files/4.txt"]);
    assert!(finds(&loaded.index, "document3") && !finds(&loaded.index, "document2"));

    let mut w = Writing::open(dir.path(), false).unwrap();
    assert_eq!(state(&w.index).len(), 4);
    w.apply(put(2)).unwrap();
    w.commit().unwrap();
    assert_eq!(bytes(&store::load(dir.path()).unwrap().index), bytes(&w.index));
}

/// Cut the log at every byte: the result is always a prefix of the changes.
#[test]
fn a_log_cut_anywhere_gives_a_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    let mut ends = vec![fs::metadata(log(dir.path())).unwrap().len()];
    for n in 0..4 {
        w.apply(put(n)).unwrap();
        ends.push(fs::metadata(log(dir.path())).unwrap().len());
    }
    drop(w);
    let whole = fs::read(log(dir.path())).unwrap();
    for cut in 0..=whole.len() {
        fs::write(log(dir.path()), &whole[..cut]).unwrap();
        let loaded = store::load(dir.path()).unwrap();
        let complete = ends.iter().filter(|e| **e <= cut as u64).count().saturating_sub(1);
        assert_eq!(loaded.index.files().count(), complete, "cut at {cut}");
        let clean = cut == 0 || ends.contains(&(cut as u64));
        assert_eq!(loaded.dropped == 0, clean, "cut at {cut}");
    }
    // A writer continues from such a log, and what it adds is not lost behind the damage.
    fs::write(log(dir.path()), &whole[..whole.len() - 3]).unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    w.apply(put(9)).unwrap();
    drop(w);
    assert_eq!(store::load(dir.path()).unwrap().index.files().count(), 4);
}

#[test]
fn a_flipped_bit_in_the_log_never_gives_wrong_data() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    (0..3).for_each(|n| w.apply(put(n)).unwrap());
    drop(w);
    let whole = fs::read(log(dir.path())).unwrap();
    for at in 0..whole.len() {
        let mut bad = whole.clone();
        bad[at] ^= 1 << (at % 8);
        fs::write(log(dir.path()), &bad).unwrap();
        let files = state(&store::load(dir.path()).unwrap().index);
        assert!(files.len() < 3, "damage at {at} went unnoticed");
        assert_eq!(files, ["/files/0.txt", "/files/1.txt"][..files.len()]);
    }
}

#[test]
fn a_damaged_snapshot_is_an_error_and_never_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    (0..3).for_each(|n| w.apply(put(n)).unwrap());
    w.commit().unwrap();
    drop(w);
    let path = dir.path().join("index.olgo");
    let whole = fs::read(&path).unwrap();
    for at in 0..whole.len() {
        let mut bad = whole.clone();
        bad[at] ^= 1 << (at % 8);
        fs::write(&path, &bad).unwrap();
        assert!(store::load(dir.path()).is_err(), "damage at {at} went unnoticed");
    }
    for cut in 0..whole.len() {
        fs::write(&path, &whole[..cut]).unwrap();
        assert!(store::load(dir.path()).is_err(), "cut at {cut} went unnoticed");
    }
    // The way out: start over. It works even though the old file is unreadable.
    assert!(Writing::open(dir.path(), false).is_err());
    let mut w = Writing::open(dir.path(), true).unwrap();
    w.apply(put(1)).unwrap();
    w.commit().unwrap();
    drop(w);
    assert_eq!(store::load(dir.path()).unwrap().index.files().count(), 1);
}

/// The parser itself, without the checksum in front of it.
#[test]
fn the_index_parser_tolerates_any_bytes() {
    let mut index = Index::default();
    (0..3).for_each(|n| index.apply(put(n)));
    let whole = bytes(&index);
    let mut accepted = 0;
    for at in 0..whole.len() {
        for flip in [1, 0x80, 0xFF] {
            let mut bad = whole.clone();
            bad[at] ^= flip;
            if let Ok(index) = Index::read(&mut olgo::codec::Reader(&bad)) {
                accepted += 1; // for example, another letter in the text
                index.search("common", Mode::Keyword, 5);
                let q = vec![1i8; DIM];
                index.vectors().search(&q, 5, 50);
            }
        }
    }
    assert!(accepted > 0);
}

/// A crash between the two steps of a commit leaves a new snapshot and the old log.
#[test]
fn an_old_log_is_not_applied_twice() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    w.apply(put(1)).unwrap();
    w.apply(Change::Delete { path: "/files/1.txt".into() }).unwrap();
    w.apply(put(2)).unwrap();
    let old_log = fs::read(log(dir.path())).unwrap();
    w.commit().unwrap();
    w.apply(put(1)).unwrap();
    w.commit().unwrap();
    drop(w);
    fs::write(log(dir.path()), &old_log).unwrap();
    let loaded = store::load(dir.path()).unwrap();
    assert_eq!(state(&loaded.index), ["/files/1.txt", "/files/2.txt"]);
    assert_eq!(loaded.dropped, 0);
    fs::write(dir.path().join("index.tmp"), "half a snapshot").unwrap();
    assert_eq!(Writing::open(dir.path(), false).unwrap().index.files().count(), 2);
}

#[test]
fn only_one_writer_and_private_files() {
    use std::os::unix::fs::PermissionsExt;
    let base = tempfile::tempdir().unwrap();
    let dir = base.path().join("data");
    let mut w = Writing::open(&dir, false).unwrap();
    w.apply(put(1)).unwrap();
    let error = Writing::open(&dir, false).err().unwrap();
    assert!(error.to_string().contains("another olgo process"));
    // Readers are not blocked.
    assert_eq!(store::load(&dir).unwrap().index.files().count(), 1);
    w.commit().unwrap();
    drop(w);
    assert!(Writing::open(&dir, false).is_ok());
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir), 0o700);
    for entry in fs::read_dir(&dir).unwrap() {
        assert_eq!(mode(&entry.unwrap().path()), 0o600);
    }
}

#[test]
fn deleted_text_leaves_the_disk() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writing::open(dir.path(), false).unwrap();
    w.apply(put(7)).unwrap();
    w.apply(put(8)).unwrap();
    w.commit().unwrap();
    w.apply(Change::Delete { path: "/files/7.txt".into() }).unwrap();
    w.commit().unwrap();
    for entry in fs::read_dir(dir.path()).unwrap() {
        let data = fs::read(entry.unwrap().path()).unwrap();
        assert!(!data.windows(9).any(|w| w == b"document7"));
    }
}

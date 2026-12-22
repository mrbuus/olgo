//! The program as a user runs it, including kills, secrets, links and PDFs.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

struct Home {
    _dir: tempfile::TempDir,
    data: PathBuf,
    files: PathBuf,
}

impl Home {
    fn new() -> Home {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        fs::create_dir(base.join("files")).unwrap();
        Home { data: base.join("data"), files: base.join("files"), _dir: dir }
    }

    fn write(&self, name: &str, text: impl AsRef<[u8]>) -> PathBuf {
        let path = self.files.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_olgo"));
        c.env("OLGO_DATA", &self.data).args(args);
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    }

    fn add(&self) -> String {
        self.ok(&["add", self.files.to_str().unwrap()])
    }

    fn hits(&self, query: &str, mode: &str) -> Vec<String> {
        let out: serde_json::Value =
            serde_json::from_str(&self.ok(&["search", "--json", "--mode", mode, query])).unwrap();
        let name = |h: &serde_json::Value| {
            let path = Path::new(h["path"].as_str().unwrap()).to_path_buf();
            path.strip_prefix(&self.files).unwrap().to_str().unwrap().to_string()
        };
        out["hits"].as_array().unwrap().iter().map(name).collect()
    }

    fn all_bytes(&self) -> Vec<u8> {
        fs::read_dir(&self.data).unwrap().flat_map(|e| fs::read(e.unwrap().path()).unwrap()).collect()
    }
}

/// Make a file look old, so that the "changed a moment ago" rule does not apply to it.
fn age(path: &Path, seconds: u64) {
    let time = std::time::SystemTime::now() - Duration::from_secs(seconds);
    fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

#[test]
fn only_changed_files_are_read_again() {
    let home = Home::new();
    let a = home.write("a.md", "Recipe for apple cake");
    let b = home.write("b.md", "Notes about bicycles");
    let c = home.write("c.md", "Notes about trains");
    [&a, &b, &c].iter().for_each(|p| age(p, 100));
    assert!(home.add().starts_with("3 new, 0 changed, 0 unchanged, 0 removed; 3 passages"));
    assert!(home.ok(&["update"]).starts_with("0 new, 0 changed, 3 unchanged, 0 removed; 0 passages"));

    age(&a, 50); // touched, same content
    fs::write(&b, "Notes about sailing boats").unwrap();
    fs::remove_file(&c).unwrap();
    home.write("d.md", "A new page on gardening");
    assert!(home.ok(&["update"]).starts_with("1 new, 1 changed, 1 unchanged, 1 removed; 2 passages"));
    assert_eq!(home.hits("sailing", "keyword"), ["b.md"]);
    assert!(home.hits("bicycles", "keyword").is_empty());
    assert!(home.hits("trains", "keyword").is_empty());
}

#[test]
fn an_edit_that_keeps_size_and_time_is_noticed_when_recent() {
    let home = Home::new();
    let path = home.write("a.txt", "word alpha");
    home.add();
    let time = fs::metadata(&path).unwrap().modified().unwrap();
    fs::write(&path, "word omega").unwrap();
    fs::File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
    home.ok(&["update"]);
    assert_eq!(home.hits("omega", "keyword"), ["a.txt"]);
}

#[test]
fn secrets_links_and_ignored_files_stay_out() {
    let home = Home::new();
    let outside = home.files.parent().unwrap().join("outside.txt");
    fs::write(&outside, "zebraoutside").unwrap();
    symlink(&outside, home.files.join("link.txt")).unwrap();
    home.write("note.txt", "ordinary note");
    home.write(".env", "PASSWORD=zebraenv");
    home.write("prod.env", "PASSWORD=zebraprod");
    home.write("deploy/id_rsa", "zebrakey");
    let key = format!("zebrapem\n-----BEGIN {} KEY-----\nabc", "RSA PRIVATE");
    home.write("notes-with-key.md", key);
    home.write(".gitignore", "private/\n");
    home.write("private/diary.txt", "zebradiary");
    home.write("image.bin", b"zebra\0binary");
    let fifo = home.files.join("pipe");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    home.add();
    let data = home.all_bytes();
    for word in ["zebraoutside", "zebraenv", "zebraprod", "zebrakey", "zebrapem", "zebradiary", "zebra\0"] {
        assert!(!data.windows(word.len()).any(|w| w == word.as_bytes()), "{word} was stored");
    }
    assert_eq!(home.hits("ordinary", "hybrid"), ["note.txt"]);
    let status = home.ok(&["status", "--skipped"]);
    assert!(status.contains("notes-with-key.md: contains a key or access token"));
    assert!(status.contains("prod.env: looks like a secret"));

    // A file that becomes private disappears, text included.
    home.write(".gitignore", "private/\nnote.txt\n");
    home.ok(&["update"]);
    assert!(!home.all_bytes().windows(13).any(|w| w == b"ordinary note"));
}

#[test]
fn removing_a_folder_erases_it_but_a_missing_disk_does_not() {
    let home = Home::new();
    home.write("a.txt", "walrus");
    home.add();
    let away = home.files.with_extension("away");
    fs::rename(&home.files, &away).unwrap();
    assert!(home.ok(&["update"]).contains("kept what was indexed before"));
    assert_eq!(home.hits("walrus", "keyword"), ["a.txt"]);
    home.ok(&["remove", home.files.to_str().unwrap()]);
    assert!(!home.all_bytes().windows(6).any(|w| w == b"walrus"));
    assert!(!home.run(&["remove", "/nowhere"]).status.success());
}

/// Kill the indexer again and again while it writes. Each time the index must load with
/// what was finished, later runs must continue from there, and nothing may be missing.
#[test]
fn killing_the_indexer_loses_nothing() {
    let home = Home::new();
    for i in 0..400 {
        let path = home.write(&format!("{i:03}.txt"), format!("file number {i} unique{i}"));
        age(&path, 100);
    }
    let folder = home.files.to_str().unwrap().to_string();
    let indexed = || {
        let status = home.ok(&["status"]);
        status.lines().find_map(|l| l.split_once(" files, ")?.0.parse::<usize>().ok()).unwrap()
    };
    let mut progress = vec![0];
    for round in 0..4 {
        let mut child = home
            .command(&["add", &folder, "--threads", "1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        // Wait for this run to log some work, then kill it at a varying point after that.
        let size = || fs::metadata(home.data.join("log.olgo")).map_or(0, |m| m.len());
        while size() < 3000 * (round + 1) && child.try_wait().unwrap().is_none() {
            std::thread::sleep(Duration::from_micros(200));
        }
        child.kill().unwrap(); // SIGKILL
        child.wait().unwrap();
        progress.push(indexed());
    }
    println!("indexed after each kill: {progress:?}");
    assert!(progress.is_sorted() && progress[1] > 0 && progress[1] < 400, "{progress:?}");
    home.add();
    assert!(home.ok(&["status"]).contains("400 files, 400 passages"));
    for i in [0, 177, 399] {
        assert_eq!(home.hits(&format!("unique{i}"), "keyword"), [format!("{i:03}.txt")]);
    }
}

#[test]
fn a_damaged_index_is_explained_and_rebuilt() {
    let home = Home::new();
    home.write("a.txt", "pelican");
    home.add();
    let path = home.data.join("index.olgo");
    let mut data = fs::read(&path).unwrap();
    let middle = data.len() / 2;
    data[middle] ^= 4;
    fs::write(&path, data).unwrap();
    for args in [&["search", "pelican"][..], &["update"], &["status"]] {
        let out = home.run(args);
        assert_eq!(out.status.code(), Some(1));
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(error.contains("damaged") && error.contains("--rebuild"), "{error}");
    }
    home.ok(&["update", "--rebuild"]);
    assert_eq!(home.hits("pelican", "hybrid"), ["a.txt"]);
}

#[test]
fn pdf_text_is_found_with_its_page() {
    let home = Home::new();
    home.write("report.pdf", include_bytes!("data/two-pages.pdf"));
    home.write("broken.pdf", b"%PDF-1.7\nthis is not really a pdf");
    home.add();
    let out: serde_json::Value =
        serde_json::from_str(&home.ok(&["search", "--json", "--mode", "keyword", "huiten uliral"])).unwrap();
    assert_eq!(out["read_as"], "хүйтэн улирал");
    assert_eq!(out["hits"][0]["line"], 2);
    assert_eq!(out["hits"][0]["page"], true);
    assert_eq!(home.hits("glacier", "keyword"), ["report.pdf"]);
    assert!(home.ok(&["status", "--skipped"]).contains("broken.pdf: PDF could not be read"));
}

#[test]
fn output_carries_no_terminal_codes_from_files() {
    let home = Home::new();
    home.write("evil\x1b[31m.txt", "tiger \x1b]0;owned\x07 \x1b[2J end");
    home.add();
    let out = home.ok(&["search", "tiger"]);
    assert!(out.contains("tiger") && !out.contains('\x1b') && !out.contains('\x07'));
}

#[test]
fn mistakes_get_clear_errors() {
    let home = Home::new();
    for args in [
        &["update"][..],
        &["search", "x"],
        &["search"],
        &["add"],
        &["add", "/no/such/folder"],
        &["dance"],
        &["search", "x", "--mode", "psychic"],
        &["serve", "--port", "99999999"],
        &["search", "--loud"],
        &["search", "-n"],
    ] {
        let out = home.run(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(String::from_utf8(out.stderr).unwrap().starts_with("olgo: "), "{args:?}");
    }
    assert!(home.ok(&["--help"]).contains("Usage"));
    assert!(home.ok(&["--version"]).starts_with("olgo 0."));
}

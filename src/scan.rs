//! Find the files to index, and read them without leaving the chosen folders.

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use ignore::WalkBuilder;

use crate::secrets::is_secret_name;

/// Generated files that would fill the results with noise.
const NOISE_DIRS: &[&str] = &["node_modules", "__pycache__", "venv", "site-packages"];
const NOISE_FILES: &[&str] = &[".min.js", ".min.css", ".map", ".lock", "package-lock.json", "go.sum", ".svg"];

#[derive(Default)]
pub struct Scan {
    pub files: Vec<PathBuf>,
    /// Files left out because of their name, with the reason.
    pub skipped: Vec<(PathBuf, &'static str)>,
    /// Places that could not be read. What is indexed below them is kept.
    pub unreadable: Vec<PathBuf>,
}

/// Walk `roots`, which must be canonical. `private` (the index itself) is never entered.
pub fn walk(roots: &[PathBuf], private: &Path) -> Scan {
    let mut scan = Scan::default();
    for root in roots {
        if !root.is_dir() {
            scan.unreadable.push(root.clone());
            continue;
        }
        let private = private.to_path_buf();
        let walker = WalkBuilder::new(root)
            .follow_links(false)
            .require_git(false)
            .add_custom_ignore_filename(".olgoignore")
            .filter_entry(move |e| {
                let noise = e.depth() > 0 && e.file_name().to_str().is_some_and(|n| NOISE_DIRS.contains(&n));
                !noise && e.path() != private
            })
            .build();
        for entry in walker {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    scan.unreadable.push(error_path(&error).unwrap_or(root).to_path_buf());
                    continue;
                }
            };
            // Only regular files: links, sockets and pipes are never opened.
            if !entry.file_type().is_some_and(|t| t.is_file()) {
                continue;
            }
            let path = entry.into_path();
            let Some(name) = path.to_str().and_then(|_| path.file_name()?.to_str()) else {
                scan.skipped.push((path, "file name is not UTF-8"));
                continue;
            };
            if is_secret_name(name) {
                scan.skipped.push((path, "looks like a secret"));
            } else if NOISE_FILES.iter().any(|n| name.ends_with(n)) {
                scan.skipped.push((path, "generated file"));
            } else {
                scan.files.push(path);
            }
        }
    }
    scan.files.sort_unstable();
    scan.files.dedup();
    scan
}

fn error_path(error: &ignore::Error) -> Option<&Path> {
    match error {
        ignore::Error::WithPath { path, .. } => Some(path),
        ignore::Error::WithDepth { err, .. } | ignore::Error::WithLineNumber { err, .. } => error_path(err),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stamp {
    pub modified_ns: i64,
    pub size: u64,
}

impl Stamp {
    fn of(meta: &std::fs::Metadata) -> Self {
        let ns = meta.mtime().saturating_mul(1_000_000_000).saturating_add(meta.mtime_nsec());
        Stamp { modified_ns: ns, size: meta.size() }
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        Ok(Self::of(&std::fs::symlink_metadata(path)?))
    }
}

/// Open a file found by `walk`. If a folder on the way was swapped for a link in the
/// meantime, the opened file is somewhere else, and this refuses it.
pub fn open(path: &Path) -> io::Result<(File, Stamp)> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || real_path(&file, path)? != path {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, "not a plain file in a chosen folder"));
    }
    Ok((file, Stamp::of(&meta)))
}

#[cfg(target_os = "linux")]
fn real_path(file: &File, _: &Path) -> io::Result<PathBuf> {
    use std::os::fd::AsRawFd;
    std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

#[cfg(not(target_os = "linux"))]
fn real_path(_: &File, path: &Path) -> io::Result<PathBuf> {
    path.canonicalize()
}

/// Read at most `limit` bytes; `None` if there is more.
pub fn read_up_to(file: File, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    Ok((data.len() as u64 <= limit).then_some(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn respects_ignore_files_links_and_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let (root, outside) = (base.join("root"), base.join("outside"));
        for d in ["root/sub", "root/build", "root/node_modules/x", "root/.hidden", "root/index", "outside"] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        for f in [
            "root/a.md",
            "root/sub/b.txt",
            "root/sub/skip.log",
            "root/build/c.txt",
            "root/.env",
            "root/server.key",
            "root/prod.env",
            "root/node_modules/x/i.js",
            "root/.hidden/h.txt",
            "root/index/data",
            "outside/secret.txt",
            "root/private.md",
        ] {
            fs::write(base.join(f), "x").unwrap();
        }
        fs::write(root.join(".gitignore"), "*.log\nbuild/\n").unwrap();
        fs::write(root.join(".olgoignore"), "private.md\n").unwrap();
        symlink(&outside, root.join("link_dir")).unwrap();
        symlink(outside.join("secret.txt"), root.join("link.txt")).unwrap();
        symlink(&root, root.join("sub/loop")).unwrap();

        let scan = walk(std::slice::from_ref(&root), &root.join("index"));
        assert_eq!(scan.files, [root.join("a.md"), root.join("sub/b.txt")]);
        let mut skipped: Vec<_> = scan.skipped.iter().map(|s| s.0.file_name().unwrap()).collect();
        skipped.sort();
        assert_eq!(skipped, ["prod.env", "server.key"]);
        assert!(scan.unreadable.is_empty());

        assert!(open(&root.join("a.md")).is_ok());
        assert!(open(&root.join("link.txt")).is_err());
        assert!(open(&root.join("link_dir/secret.txt")).is_err(), "folder replaced by a link");
        assert!(open(&root.join("sub")).is_err());
    }

    #[test]
    fn missing_root_is_reported() {
        let scan = walk(&[PathBuf::from("/no/such/folder")], Path::new("/none"));
        assert_eq!(scan.unreadable.len(), 1);
    }

    #[test]
    fn size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("f");
        fs::write(&path, [7; 10]).unwrap();
        assert_eq!(read_up_to(open(&path).unwrap().0, 10).unwrap().unwrap().len(), 10);
        assert!(read_up_to(open(&path).unwrap().0, 9).unwrap().is_none());
    }
}

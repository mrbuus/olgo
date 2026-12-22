//! File bytes to plain text.
//!
//! PDF parsing is complex code that sees untrusted input, so it runs in a separate process
//! with a time and a memory limit. A malicious or broken PDF costs one skipped file.

use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::chunk::{Piece, split};
use crate::secrets::find_secret;

pub const PDF_COMMAND: &str = "__pdf-text";
const PDF_SECONDS: u64 = 20;
const PDF_MEMORY: u64 = 2 << 30;
const PAGE_BREAK: char = '\u{c}';

pub struct Limits {
    pub text_bytes: u64,
    pub pdf_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { text_bytes: 2 << 20, pdf_bytes: 64 << 20 }
    }
}

pub fn is_pdf(path: &str) -> bool {
    path.len() > 4 && path.as_bytes()[path.len() - 4..].eq_ignore_ascii_case(b".pdf")
}

/// Passages of a text file, or the reason it is left out.
pub fn text(data: &[u8]) -> Result<Vec<Piece>, &'static str> {
    let text = decode(data).ok_or("not a text file")?;
    if find_secret(&text).is_some() {
        return Err("contains a key or access token");
    }
    Ok(split(&text))
}

fn decode(data: &[u8]) -> Option<String> {
    let utf16 = |rest: &[u8], unit: fn([u8; 2]) -> u16| {
        String::from_utf16(&rest.as_chunks().0.iter().map(|b| unit(*b)).collect::<Vec<_>>()).ok()
    };
    match data {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ if data.contains(&0) => None,
        _ => {
            let data = data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data);
            std::str::from_utf8(data).ok().map(str::to_string)
        }
    }
}

/// Passages of a PDF, whose `line` is the page number. `program` is the olgo executable.
pub fn pdf(data: Vec<u8>, program: &PathBuf, limit: u64) -> Result<Vec<Piece>, &'static str> {
    let text = run(data, program, limit).map_err(|_| "PDF could not be read")?;
    if find_secret(&text).is_some() {
        return Err("contains a key or access token");
    }
    let mut out = Vec::new();
    for (page, body) in text.split(PAGE_BREAK).enumerate() {
        out.extend(split(body).into_iter().map(|p| Piece { line: page as u32 + 1, text: p.text }));
    }
    if out.is_empty() { Err("PDF has no text (scanned pages?)") } else { Ok(out) }
}

fn run(data: Vec<u8>, program: &PathBuf, limit: u64) -> io::Result<String> {
    let mut child = Command::new(program)
        .arg(PDF_COMMAND)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut input = child.stdin.take().expect("stdin is piped");
    let output = child.stdout.take().expect("stdout is piped");
    std::thread::spawn(move || input.write_all(&data));
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        output.take(limit).read_to_end(&mut text).map(|_| text)
    });
    let deadline = Instant::now() + Duration::from_secs(PDF_SECONDS);
    while !reader.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let complete = reader.is_finished();
    if !complete {
        child.kill()?;
    }
    let text = reader.join().map_err(|_| io::Error::other("reader failed"))??;
    // Past the limit the child may block on a full pipe, so do not wait for it forever.
    let cut = text.len() as u64 == limit;
    if cut {
        let _ = child.kill();
    }
    let status = child.wait()?;
    if !complete || !(status.success() || cut) {
        return Err(io::Error::other("extraction failed"));
    }
    Ok(String::from_utf8_lossy(&text).into_owned())
}

/// The child side: PDF on stdin, text on stdout, one form feed between pages.
pub fn pdf_child() -> io::Result<()> {
    limit(libc::RLIMIT_AS, PDF_MEMORY);
    limit(libc::RLIMIT_CPU, PDF_SECONDS);
    limit(libc::RLIMIT_FSIZE, 0);
    std::panic::set_hook(Box::new(|_| {}));
    let mut data = Vec::new();
    io::stdin().read_to_end(&mut data)?;
    // The library recurses into nested objects, so give it room.
    let work = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || pdf_extract::extract_text_from_mem_by_pages(&data).map_err(io::Error::other))?;
    let pages = work.join().map_err(|_| io::Error::other("the PDF parser failed"))??;
    let clean: Vec<String> = pages.iter().map(|p| p.replace(PAGE_BREAK, " ")).collect();
    io::stdout().write_all(clean.join(&PAGE_BREAK.to_string()).as_bytes())
}

#[cfg(target_os = "linux")]
type Resource = libc::__rlimit_resource_t;
#[cfg(not(target_os = "linux"))]
type Resource = libc::c_int;

fn limit(what: Resource, value: u64) {
    let limit = libc::rlimit { rlim_cur: value as libc::rlim_t, rlim_max: value as libc::rlim_t };
    // SAFETY: `limit` is a valid struct, and the call only affects this process.
    unsafe { libc::setrlimit(what, &limit) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings() {
        let utf16: Vec<u8> = "\u{feff}сайн".encode_utf16().flat_map(u16::to_le_bytes).collect();
        for data in [utf16, "сайн".into(), "\u{feff}сайн".into()] {
            assert_eq!(text(&data).unwrap()[0].text, "сайн");
        }
        assert!(text(b"a\0b").is_err());
        assert!(text(&[0xD1, 0xE0, 0xE9]).is_err(), "legacy code pages are not guessed");
        assert_eq!(text(b"").unwrap(), []);
    }

    #[test]
    fn missing_program_is_an_error() {
        assert!(pdf(vec![1], &"/no/such/program".into(), 100).is_err());
    }

    #[test]
    fn pdf_names() {
        assert!(is_pdf("a.PDF") && is_pdf("ө.pdf"));
        assert!(!is_pdf("pdf") && !is_pdf("a.pdf.txt") && !is_pdf("өө"));
    }
}

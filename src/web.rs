//! The local web page. It only listens on 127.0.0.1, only reads, and trusts nobody:
//!
//! * `Host` must be this address, so a rebound DNS name cannot reach it;
//! * the API needs a random token that is only in the printed link, so neither other web
//!   pages nor other users of the computer can search;
//! * the page may load nothing but its own files, and shows file text as text.

use std::io::{self, Read};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server};

use crate::engine::{Index, Mode};
use crate::store::{self, Version};

const PAGE: &str = include_str!("../web/index.html");
const SCRIPT: &str = include_str!("../web/app.js");
const STYLE: &str = include_str!("../web/style.css");
const RESULTS: usize = 20;
const MAX_QUERY: usize = 500;
/// While an update runs its log grows all the time; do not reload more often than this.
const RELOAD_EVERY: Duration = Duration::from_secs(5);

pub struct Site {
    dir: PathBuf,
    token: String,
    address: SocketAddr,
    server: Server,
    state: Mutex<State>,
}

struct State {
    index: Arc<Index>,
    version: Version,
    checked: Instant,
}

impl Site {
    /// Port 0 picks a free one.
    pub fn bind(dir: PathBuf, port: u16) -> io::Result<Site> {
        let loaded = store::load(&dir)?;
        let server = Server::http(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).map_err(io::Error::other)?;
        let address = server.server_addr().to_ip().expect("an IP listener");
        let mut random = [0u8; 16];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
        let token = random.iter().map(|b| format!("{b:02x}")).collect();
        let state = State { index: loaded.index.into(), version: loaded.version, checked: Instant::now() };
        Ok(Site { dir, token, address, server, state: Mutex::new(state) })
    }

    /// The token is in the fragment, which browsers never send or log.
    pub fn link(&self) -> String {
        format!("http://{}/#{}", self.address, self.token)
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn run(&self) {
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    while let Ok(request) = self.server.recv() {
                        let reply = self.answer(&request);
                        let _ = request.respond(reply);
                    }
                });
            }
        });
    }

    pub fn stop(&self) {
        for _ in 0..4 {
            self.server.unblock();
        }
    }

    fn answer(&self, request: &Request) -> Response<io::Cursor<Vec<u8>>> {
        let header = |name: &str| {
            let mut all =
                request.headers().iter().filter(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name));
            // A repeated header is ambiguous, so it counts as wrong.
            all.next().map(|h| if all.next().is_some() { "" } else { h.value.as_str() })
        };
        let port = self.address.port();
        let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
        if !header("Host").is_some_and(|h| hosts.iter().any(|x| x == h)) {
            return reply(403, "text/plain", "Wrong host.");
        }
        let foreign = header("Origin").is_some_and(|o| !hosts.iter().any(|h| o == format!("http://{h}")))
            || header("Sec-Fetch-Site").is_some_and(|s| s != "same-origin" && s != "none");
        // A link from another page to the front page is harmless: it carries no token.
        let (path, query) = request.url().split_once('?').unwrap_or((request.url(), ""));
        if foreign && path != "/" {
            return reply(403, "text/plain", "Requests from other sites are refused.");
        }
        if *request.method() != Method::Get {
            return reply(405, "text/plain", "Only GET is supported.");
        }
        match path {
            "/" => reply(200, "text/html", PAGE),
            "/app.js" => reply(200, "text/javascript", SCRIPT),
            "/style.css" => reply(200, "text/css", STYLE),
            _ if path.starts_with("/api/") => {
                if !header("X-Olgo-Token").is_some_and(|t| same(t, &self.token)) {
                    return reply(401, "text/plain", "Open the link that olgo printed.");
                }
                match path {
                    "/api/search" => self.search(query),
                    "/api/status" => self.status(),
                    _ => reply(404, "text/plain", "Not found."),
                }
            }
            _ => reply(404, "text/plain", "Not found."),
        }
    }

    fn search(&self, query: &str) -> Response<io::Cursor<Vec<u8>>> {
        let (mut text, mut mode) = (String::new(), Some(Mode::Hybrid));
        for (key, value) in query.split('&').filter_map(|p| p.split_once('=')) {
            match key {
                "q" => text = decode(value).chars().take(MAX_QUERY).collect(),
                "mode" => mode = Mode::parse(value),
                _ => {}
            }
        }
        let Some(mode) = mode else { return reply(400, "text/plain", "Unknown mode.") };
        let start = Instant::now();
        let answer = self.index().search(&text, mode, RESULTS);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        reply(200, "application/json", &json!({ "answer": answer, "ms": ms }).to_string())
    }

    fn status(&self) -> Response<io::Cursor<Vec<u8>>> {
        let index = self.index();
        let files = index.files().filter(|f| f.1.info.note.is_empty()).count();
        let body = json!({ "files": files, "passages": index.passages() });
        reply(200, "application/json", &body.to_string())
    }

    /// The index in memory, replaced when another process has updated the one on disk.
    fn index(&self) -> Arc<Index> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(now) = store::current(&self.dir)
            && now != state.version
            && (now.generation != state.version.generation || state.checked.elapsed() > RELOAD_EVERY)
        {
            state.checked = Instant::now();
            // If the new state cannot be read, keep answering from the old one.
            match store::load(&self.dir) {
                Ok(loaded) => (state.index, state.version) = (loaded.index.into(), loaded.version),
                Err(error) => eprintln!("olgo: {error}"),
            }
        }
        state.index.clone()
    }
}

/// Compare without stopping at the first difference.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn reply(code: u16, kind: &str, body: &str) -> Response<io::Cursor<Vec<u8>>> {
    let kind = format!("{kind}; charset=utf-8");
    let headers = [
        ("Content-Type", kind.as_str()),
        (
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; \
             base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        ),
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Referrer-Policy", "no-referrer"),
        ("Cross-Origin-Resource-Policy", "same-origin"),
        ("Cross-Origin-Opener-Policy", "same-origin"),
        ("Cache-Control", "no-store"),
    ];
    let mut response = Response::from_data(body).with_status_code(code);
    for (name, value) in headers {
        response.add_header(Header::from_bytes(name, value).expect("valid header"));
    }
    response
}

/// Percent decoding. Broken escapes stay as they are.
fn decode(value: &str) -> String {
    let raw = value.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let hex = |at: usize| raw.get(at).and_then(|b| (*b as char).to_digit(16));
        match (raw[i], hex(i + 1), hex(i + 2)) {
            (b'%', Some(a), Some(b)) => {
                out.push((a * 16 + b) as u8);
                i += 2;
            }
            (b'+', ..) => out.push(b' '),
            (b, ..) => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decoding() {
        assert_eq!(decode("a+b%20%D1%81"), "a b с");
        assert_eq!(decode("100%"), "100%");
        assert_eq!(decode("%zz%4"), "%zz%4");
    }
}

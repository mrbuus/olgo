//! The web page, spoken to in raw HTTP so that every header is under control.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use olgo::extract::Limits;
use olgo::indexer::{Options, update};
use olgo::web::Site;

struct Running {
    site: Arc<Site>,
    thread: Option<std::thread::JoinHandle<()>>,
    dir: tempfile::TempDir,
}

impl Running {
    fn start() -> Running {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("files")).unwrap();
        fs::write(dir.path().join("files/<img src=x>.txt"), "<script>alert(1)</script> giraffe & co")
            .unwrap();
        index(&dir);
        let site = Arc::new(Site::bind(dir.path().join("data"), 0).unwrap());
        let worker = site.clone();
        Running { site, thread: Some(std::thread::spawn(move || worker.run())), dir }
    }

    fn host(&self) -> String {
        self.site.address().to_string()
    }

    fn send(&self, line: &str, headers: &[(&str, &str)]) -> (u16, String, String) {
        let mut stream = TcpStream::connect(self.site.address()).unwrap();
        let mut request = format!("{line} HTTP/1.1\r\nConnection: close\r\n");
        for (name, value) in headers {
            request += &format!("{name}: {value}\r\n");
        }
        stream.write_all((request + "\r\n").as_bytes()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let (head, body) = reply.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), head.to_string(), body.to_string())
    }

    fn search(&self, query: &str, extra: &[(&str, &str)]) -> (u16, String) {
        let host = self.host();
        let mut headers = vec![("Host", host.as_str()), ("X-Olgo-Token", self.site.token())];
        headers.extend(extra);
        let (code, _, body) = self.send(&format!("GET /api/search?q={query}"), &headers);
        (code, body)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.site.stop();
        self.thread.take().unwrap().join().unwrap();
    }
}

fn index(dir: &tempfile::TempDir) {
    let folders = [dir.path().join("files").canonicalize().unwrap()];
    let options = Options {
        program: PathBuf::from(env!("CARGO_BIN_EXE_olgo")),
        threads: 1,
        limits: Limits::default(),
        rebuild: false,
    };
    update(&dir.path().join("data"), &folders, &options, &mut |_, _| {}).unwrap();
}

#[test]
fn listens_on_loopback_only() {
    let run = Running::start();
    assert!(run.site.address().ip().is_loopback());
    assert!(run.site.link().starts_with("http://127.0.0.1:"));
    assert_eq!(run.site.token().len(), 32);
}

#[test]
fn search_needs_the_token() {
    let run = Running::start();
    let host = run.host();
    let target = "GET /api/search?q=giraffe";
    assert_eq!(run.search("giraffe", &[]).0, 200);
    assert_eq!(run.send(target, &[("Host", &host)]).0, 401);
    assert_eq!(run.send(target, &[("Host", &host), ("X-Olgo-Token", "0")]).0, 401);
    let other = "0".repeat(32);
    assert_eq!(run.send(target, &[("Host", &host), ("X-Olgo-Token", &other)]).0, 401);
    assert_eq!(run.send("GET /api/status", &[("Host", &host)]).0, 401);
    // The page itself does not give the token away.
    for path in ["/", "/app.js", "/style.css"] {
        let (code, head, body) = run.send(&format!("GET {path}"), &[("Host", &host)]);
        assert_eq!(code, 200);
        assert!(!head.contains(run.site.token()) && !body.contains(run.site.token()));
    }
}

#[test]
fn rebound_names_are_refused() {
    let run = Running::start();
    let port = run.site.address().port();
    let token = run.site.token();
    let evil = [
        format!("evil.example:{port}"),
        "127.0.0.1".to_string(),
        format!("127.0.0.1.evil.example:{port}"),
        format!("localhost.evil.example:{port}"),
        String::new(),
    ];
    for host in &evil {
        for path in ["/", "/api/search?q=giraffe"] {
            let headers = [("Host", host.as_str()), ("X-Olgo-Token", token)];
            assert_eq!(run.send(&format!("GET {path}"), &headers).0, 403, "{host:?}");
        }
    }
    let good = format!("localhost:{port}");
    assert_eq!(run.send("GET /", &[("Host", &good)]).0, 200);
    assert_eq!(run.send("GET /", &[("Host", &good), ("Host", &evil[0])]).0, 403, "two Host headers");
    assert_eq!(run.send("GET /", &[]).0, 403, "no Host header");
}

#[test]
fn other_sites_are_refused() {
    let run = Running::start();
    let own = format!("http://{}", run.host());
    assert_eq!(run.search("giraffe", &[("Origin", &own), ("Sec-Fetch-Site", "same-origin")]).0, 200);
    assert_eq!(run.search("giraffe", &[("Origin", "https://evil.example")]).0, 403);
    assert_eq!(run.search("giraffe", &[("Origin", "null")]).0, 403);
    assert_eq!(run.search("giraffe", &[("Sec-Fetch-Site", "cross-site")]).0, 403);
    // Another port on this computer is another site.
    assert_eq!(run.search("giraffe", &[("Sec-Fetch-Site", "same-site")]).0, 403);
    let host = run.host();
    for method in ["POST", "PUT", "DELETE", "OPTIONS"] {
        let (code, head, _) = run.send(&format!("{method} /api/search?q=a"), &[("Host", &host)]);
        assert_eq!(code, 405);
        assert!(!head.to_lowercase().contains("access-control-allow"));
    }
}

#[test]
fn file_text_is_data_and_headers_are_strict() {
    let run = Running::start();
    let (_, body) = run.search("giraffe", &[]);
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    let hit = &json["answer"]["hits"][0];
    assert!(hit["path"].as_str().unwrap().ends_with("<img src=x>.txt"));
    let spans = hit["snippet"].as_array().unwrap();
    let text: String = spans.iter().map(|s| s["text"].as_str().unwrap()).collect();
    assert_eq!(text, "<script>alert(1)</script> giraffe & co");
    assert!(spans.iter().any(|s| s["hit"] == true && s["text"] == "giraffe"));

    let host = run.host();
    let head = run.send("GET /", &[("Host", &host)]).1.to_lowercase();
    for part in ["default-src 'none'", "script-src 'self'", "nosniff", "frame-ancestors 'none'", "no-store"] {
        assert!(head.contains(part), "{part}");
    }
    assert!(!head.contains("unsafe-inline"));
    // The script never turns strings into markup.
    let script = include_str!("../web/app.js");
    for word in ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("] {
        assert!(!script.contains(word));
    }
}

#[test]
fn odd_requests_do_not_stop_it() {
    let run = Running::start();
    for q in ["", "%", "%FF%FE", "%00", "\"", "%22%22", &"a".repeat(5000), "giraffe&mode=keyword&x"] {
        assert_eq!(run.search(q, &[]).0, 200, "{q:.20}");
    }
    assert_eq!(run.search("a&mode=nonsense", &[]).0, 400);
    let host = run.host();
    assert_eq!(run.send("GET /../../etc/passwd", &[("Host", &host)]).0, 404);
    let mut raw = TcpStream::connect(run.site.address()).unwrap();
    raw.write_all(b"\x16\x03\x01 not http\r\n\r\n").unwrap();
    drop(raw);
    assert_eq!(run.search("giraffe", &[]).0, 200);
}

#[test]
fn a_new_index_is_picked_up() {
    let run = Running::start();
    assert!(!run.search("platypus&mode=keyword", &[]).1.contains("new.txt"));
    fs::write(run.dir.path().join("files/new.txt"), "a platypus").unwrap();
    index(&run.dir);
    assert!(run.search("platypus&mode=keyword", &[]).1.contains("new.txt"));
}

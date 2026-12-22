use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use olgo::engine::Mode;
use olgo::indexer::{Config, Options, Report, update};
use olgo::snippet::flatten;
use olgo::{extract, store, web};

const HELP: &str = "\
Private, local search over your own files.

Usage:
  olgo add FOLDER...          choose folders and index them
  olgo remove FOLDER...       forget folders and erase their text from the index
  olgo update [--rebuild]     read files that changed; --rebuild starts over
  olgo search WORDS...        [--mode hybrid|keyword|vector] [-n COUNT] [--json]
  olgo serve [--port PORT]    open a search page on 127.0.0.1 (default port 7177)
  olgo status [--skipped]     what is indexed, and which files were left out

Options:
  --data DIR      where the index is kept (or set OLGO_DATA)
  --threads N     threads used to index (default: all)
  --help, --version
";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Args {
    command: String,
    rest: Vec<String>,
    options: BTreeMap<&'static str, String>,
}

impl Args {
    fn parse(mut raw: impl Iterator<Item = String>) -> Result<Args> {
        let mut args = Args { command: String::new(), rest: Vec::new(), options: BTreeMap::new() };
        while let Some(arg) = raw.next() {
            const VALUES: &[&str] = &["--data", "--threads", "--mode", "--port", "-n"];
            const FLAGS: &[&str] = &["--rebuild", "--json", "--skipped", "--help", "--version"];
            let (name, inline) = match arg.split_once('=') {
                Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
                _ => (arg.as_str(), None),
            };
            if arg == "--" {
                args.rest.extend(raw.by_ref());
            } else if let Some(name) = VALUES.iter().find(|n| **n == name) {
                let value = inline.or_else(|| raw.next()).ok_or(format!("{name} needs a value"))?;
                args.options.insert(name, value);
            } else if let Some(name) = FLAGS.iter().find(|n| **n == arg) {
                args.options.insert(name, String::new());
            } else if arg.starts_with('-') && arg.len() > 1 {
                return Err(format!("unknown option {arg}; see olgo --help").into());
            } else if args.command.is_empty() {
                args.command = arg;
            } else {
                args.rest.push(arg);
            }
        }
        Ok(args)
    }

    fn has(&self, name: &str) -> bool {
        self.options.contains_key(name)
    }

    fn number(&self, name: &str) -> Result<Option<usize>> {
        self.options
            .get(name)
            .map(|v| v.parse().map_err(|_| format!("{name} needs a number, not {v:?}").into()))
            .transpose()
    }

    fn data_dir(&self) -> Result<PathBuf> {
        if let Some(dir) = self.options.get("--data") {
            return Ok(dir.into());
        }
        let var = |name| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        var("OLGO_DATA")
            .or_else(|| var("XDG_DATA_HOME").map(|d| d.join("olgo")))
            .or_else(|| var("HOME").map(|d| d.join(".local/share/olgo")))
            .ok_or_else(|| "cannot tell where to keep the index; use --data".into())
    }
}

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some(extract::PDF_COMMAND) {
        return if extract::pdf_child().is_ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    match Args::parse(std::env::args().skip(1)).and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        // The reader of our output went away, as in `olgo search x | head`.
        Err(e)
            if e.downcast_ref()
                .is_some_and(|e: &std::io::Error| e.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("olgo: {e}");
            let damaged = e
                .downcast_ref()
                .is_some_and(|e: &std::io::Error| e.kind() == std::io::ErrorKind::InvalidData);
            if damaged {
                eprintln!("Your files are not affected. Run `olgo update --rebuild` to make a new index.");
            }
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<()> {
    let mut out = std::io::stdout().lock();
    if args.has("--help") || args.command == "help" || args.command.is_empty() && !args.has("--version") {
        write!(out, "{HELP}")?;
        return Ok(());
    }
    if args.has("--version") {
        writeln!(out, "olgo {}", env!("CARGO_PKG_VERSION"))?;
        return Ok(());
    }
    let dir = args.data_dir()?;
    match args.command.as_str() {
        "add" | "remove" => change_folders(args, &dir),
        "update" => index(args, &dir),
        "search" => search(args, &dir, &mut out),
        "serve" => serve(args, dir, &mut out),
        "status" => status(args, &dir, &mut out),
        other => Err(format!("unknown command {other:?}; see olgo --help").into()),
    }
}

fn change_folders(args: &Args, dir: &Path) -> Result<()> {
    if args.rest.is_empty() {
        return Err(format!("name a folder to {}", args.command).into());
    }
    let mut config = Config::load(dir)?;
    for name in &args.rest {
        let real = Path::new(name).canonicalize();
        if args.command == "add" {
            let path = real.map_err(|e| format!("{name}: {e}"))?;
            if !path.is_dir() {
                return Err(format!("{name} is not a folder").into());
            }
            if path.to_str().is_none() {
                return Err(format!("{name}: the path is not UTF-8").into());
            }
            if !config.folders.contains(&path) {
                config.folders.push(path);
            }
        } else {
            // The folder may no longer exist, so also accept the path as written.
            let path = real.or_else(|_| std::path::absolute(name))?;
            let before = config.folders.len();
            config.folders.retain(|f| *f != path);
            if config.folders.len() == before {
                return Err(format!("{name} is not one of the chosen folders").into());
            }
        }
    }
    config.save(dir)?;
    index(args, dir)
}

fn index(args: &Args, dir: &Path) -> Result<()> {
    let config = Config::load(dir)?;
    if config.folders.is_empty() && args.command == "update" {
        return Err("no folders chosen yet; start with `olgo add FOLDER`".into());
    }
    let options = Options {
        program: std::env::current_exe()?,
        threads: match args.number("--threads")? {
            Some(n) => n.max(1),
            None => std::thread::available_parallelism().map_or(1, |n| n.get()),
        },
        limits: extract::Limits::default(),
        rebuild: args.has("--rebuild"),
    };
    let start = Instant::now();
    let live = std::io::stderr().is_terminal();
    let report = update(dir, &config.folders, &options, &mut |done, total| {
        if live {
            eprint!("\r{done}/{total} files\x1b[K");
        }
    })?;
    if live {
        eprint!("\r\x1b[K");
    }
    print_report(&report, start.elapsed().as_secs_f64());
    Ok(())
}

fn print_report(r: &Report, seconds: f64) {
    println!(
        "{} new, {} changed, {} unchanged, {} removed; {} passages read in {seconds:.1} s",
        r.added, r.updated, r.unchanged, r.removed, r.passages
    );
    for path in &r.unreadable {
        println!("Could not read {} (kept what was indexed before)", flatten(&path.to_string_lossy()));
    }
    if !r.skipped.is_empty() {
        println!("{} files left out by name; see `olgo status --skipped`", r.skipped.len());
    }
}

fn search(args: &Args, dir: &Path, out: &mut impl Write) -> Result<()> {
    let query = args.rest.join(" ");
    if query.trim().is_empty() {
        return Err("what should I search for?".into());
    }
    let mode = args.options.get("--mode").map_or("hybrid", String::as_str);
    let mode = Mode::parse(mode).ok_or(format!("unknown mode {mode:?}"))?;
    let loaded = store::load(dir)?;
    if loaded.index.passages() == 0 {
        return Err("the index is empty; start with `olgo add FOLDER`".into());
    }
    let answer = loaded.index.search(&query, mode, args.number("-n")?.unwrap_or(10));
    if args.has("--json") {
        serde_json::to_writer(&mut *out, &answer)?;
        writeln!(out)?;
        return Ok(());
    }
    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let style = |code: &str| if color { format!("\x1b[{code}m") } else { String::new() };
    if let Some(text) = &answer.read_as {
        writeln!(out, "Read as: {}\n", flatten(text))?;
    }
    if answer.hits.is_empty() {
        writeln!(out, "Nothing found.")?;
    }
    for hit in &answer.hits {
        let place = if hit.page { format!(" p. {}", hit.line) } else { format!(":{}", hit.line) };
        writeln!(out, "{}{}{}{place}", style("1"), flatten(&hit.path), style("0"))?;
        write!(out, "    ")?;
        for span in &hit.snippet {
            if span.hit {
                write!(out, "{}{}{}", style("33"), span.text, style("0"))?;
            } else {
                write!(out, "{}", span.text)?;
            }
        }
        writeln!(out, "\n")?;
    }
    Ok(())
}

fn serve(args: &Args, dir: PathBuf, out: &mut impl Write) -> Result<()> {
    let port = u16::try_from(args.number("--port")?.unwrap_or(7177)).map_err(|_| "no such port")?;
    let site = web::Site::bind(dir, port)?;
    writeln!(out, "Open {}\nPress Ctrl+C to stop.", site.link())?;
    out.flush()?;
    site.run();
    Ok(())
}

fn status(args: &Args, dir: &Path, out: &mut impl Write) -> Result<()> {
    let config = Config::load(dir)?;
    let loaded = store::load(dir)?;
    let index = &loaded.index;
    let (indexed, noted): (Vec<_>, Vec<_>) = index.files().partition(|f| f.1.info.note.is_empty());
    writeln!(out, "Folders:")?;
    for folder in &config.folders {
        writeln!(out, "  {}", flatten(&folder.to_string_lossy()))?;
    }
    writeln!(out, "{} files, {} passages", indexed.len(), index.passages())?;
    if loaded.dropped > 0 {
        writeln!(out, "The last update did not finish. Run `olgo update` to complete it.")?;
    }
    let by_name = olgo::scan::walk(&config.folders, &dir.canonicalize().unwrap_or(dir.to_path_buf())).skipped;
    writeln!(out, "{} files left out", noted.len() + by_name.len())?;
    if args.has("--skipped") {
        for (path, file) in noted {
            writeln!(out, "  {}: {}", flatten(path), file.info.note)?;
        }
        for (path, why) in by_name {
            writeln!(out, "  {}: {why}", flatten(&path.to_string_lossy()))?;
        }
    }
    Ok(())
}

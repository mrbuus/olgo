//! Search quality on the labelled queries in eval/, for each way of ranking.
//!
//!     cargo run --release --example evaluate -- [THREADS]
//!
//! The first run embeds 2,000 articles, which takes minutes; the index is then reused.
//! Writes eval/RESULTS.md.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use olgo::analyze::Analyzer;
use olgo::bm25::Bm25;
use olgo::engine::{Index, Mode};
use olgo::indexer::{Options, update};
use olgo::{chunk, extract, store};
use serde::Deserialize;

#[derive(Deserialize)]
struct Article {
    file: String,
    text: String,
}

#[derive(Deserialize)]
struct Query {
    id: String,
    kind: String,
    query: String,
    latin: Option<String>,
    /// File to grade: 2 answers the query, 1 is related. Everything else counts as 0.
    relevant: BTreeMap<String, u32>,
}

const DEPTH: usize = 10;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let threads = std::env::args().nth(1).map_or(Ok(2), |a| a.parse())?;
    let articles: Vec<Article> = std::fs::read_to_string("eval/corpus.jsonl")?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let queries: Vec<Query> = serde_json::from_str(&std::fs::read_to_string("eval/queries.json")?)?;

    let work = PathBuf::from("target/eval");
    let root = work.join("corpus");
    for a in &articles {
        let path = root.join(&a.file);
        if !path.exists() {
            std::fs::create_dir_all(path.parent().unwrap())?;
            std::fs::write(path, &a.text)?;
        }
    }
    let root = root.canonicalize()?;
    let options =
        Options { program: "olgo".into(), threads, limits: extract::Limits::default(), rebuild: false };
    let start = Instant::now();
    let report = update(&work.join("index"), std::slice::from_ref(&root), &options, &mut |_, _| {})?;
    eprintln!("indexed {} passages in {:.0} s", report.passages, start.elapsed().as_secs_f64());
    let index = store::load(&work.join("index"))?.index;

    // The same BM25 without stemming, to see what stemming is worth.
    let mut plain = Bm25::new(Analyzer { stem: false });
    let mut owner = Vec::new();
    for a in &articles {
        for piece in chunk::split(&a.text) {
            plain.insert(owner.len() as u32, &piece.text);
            owner.push(a.file.as_str());
        }
    }
    let by_words = |q: &str| {
        let mut groups = Vec::new();
        plain.analyzer().terms(q, |t| groups.push(vec![t]));
        let mut seen = HashSet::new();
        let found = plain.search(&groups, 200).into_iter().map(|d| owner[d.0 as usize]);
        found.filter(|f| seen.insert(*f)).take(DEPTH).map(str::to_string).collect::<Vec<_>>()
    };
    let by = |mode: Mode| move |index: &Index, root: &Path, q: &str| files(index, root, q, mode);

    type System<'a> = (&'a str, Box<dyn Fn(&str) -> Vec<String> + 'a>);
    let (index, root) = (&index, root.as_path());
    let systems: Vec<System> = vec![
        ("BM25, no stemming", Box::new(by_words)),
        ("BM25", Box::new(move |q| by(Mode::Keyword)(index, root, q))),
        ("Vector", Box::new(move |q| by(Mode::Vector)(index, root, q))),
        ("Hybrid", Box::new(move |q| by(Mode::Hybrid)(index, root, q))),
    ];
    let latin = |q: &Query| q.latin.clone();
    let typed = |q: &Query| Some(q.query.clone());
    let mongolian = |q: &Query| q.latin.is_some();
    let english = |q: &Query| q.latin.is_none() && q.kind != "cross";
    type Pick<'a> = Box<dyn Fn(&Query) -> Option<String> + 'a>;
    let sets: Vec<(&str, Pick)> = vec![
        (
            "English, words of the article",
            Box::new(move |q| typed(q).filter(|_| english(q) && q.kind == "keyword")),
        ),
        ("English, other words", Box::new(move |q| typed(q).filter(|_| english(q) && q.kind == "meaning"))),
        (
            "Mongolian, words of the article",
            Box::new(move |q| typed(q).filter(|_| mongolian(q) && q.kind == "keyword")),
        ),
        (
            "Mongolian, other words",
            Box::new(move |q| typed(q).filter(|_| mongolian(q) && q.kind == "meaning")),
        ),
        (
            "Mongolian in Latin letters, words of the article",
            Box::new(move |q| latin(q).filter(|_| q.kind == "keyword")),
        ),
        (
            "Mongolian in Latin letters, other words",
            Box::new(move |q| latin(q).filter(|_| q.kind == "meaning")),
        ),
        ("English query, Mongolian article", Box::new(move |q| typed(q).filter(|_| q.kind == "cross"))),
    ];

    let mut out = String::from("Made by `cargo run --release --example evaluate`.\n");
    let mut scores: HashMap<(&str, &str), Vec<f64>> = HashMap::new();
    for (set, pick) in &sets {
        let chosen: Vec<(&Query, String)> = queries.iter().filter_map(|q| Some((q, pick(q)?))).collect();
        writeln!(out, "\n### {set} ({} queries)\n", chosen.len())?;
        writeln!(out, "| Ranking | nDCG@10 | Recall@10 | MRR@10 |\n|---|---:|---:|---:|")?;
        for (name, run) in &systems {
            let mut sums = [0.0; 3];
            for (q, text) in &chosen {
                let m = measure(&run(text), &q.relevant);
                scores.entry((name, &q.id)).or_default().push(m[0]);
                sums.iter_mut().zip(m).for_each(|(s, v)| *s += v);
            }
            let [a, b, c] = sums.map(|s| s / chosen.len() as f64);
            writeln!(out, "| {name} | {a:.3} | {b:.3} | {c:.3} |")?;
        }
    }
    writeln!(out, "\n### Hybrid against each part, all {} queries\n", queries.len())?;
    writeln!(out, "| Comparison | Mean nDCG@10 difference | 95% interval |\n|---|---:|---:|")?;
    for (other, label) in [("BM25", "Hybrid minus BM25"), ("Vector", "Hybrid minus vector")] {
        // The Cyrillic and Latin forms of a query are not independent, so average them first.
        let score = |system, q: &Query| {
            let s = &scores[&(system, q.id.as_str())];
            s.iter().sum::<f64>() / s.len() as f64
        };
        let difference: Vec<f64> = queries.iter().map(|q| score("Hybrid", q) - score(other, q)).collect();
        let (mean, low, high) = bootstrap(&difference);
        writeln!(out, "| {label} | {mean:+.3} | {low:+.3} to {high:+.3} |")?;
    }
    print!("{out}");
    std::fs::write("eval/RESULTS.md", out)?;
    Ok(())
}

fn files(index: &Index, root: &Path, query: &str, mode: Mode) -> Vec<String> {
    let hits = index.search(query, mode, DEPTH).hits;
    hits.iter()
        .map(|h| Path::new(&h.path).strip_prefix(root).unwrap().to_str().unwrap().to_string())
        .collect()
}

/// nDCG, recall and reciprocal rank of the first DEPTH results.
fn measure(found: &[String], relevant: &BTreeMap<String, u32>) -> [f64; 3] {
    let gain = |grade: u32, place: usize| f64::from((1u32 << grade) - 1) / (place as f64 + 2.0).log2();
    let grades: Vec<u32> = found.iter().map(|f| relevant.get(f).copied().unwrap_or(0)).collect();
    let dcg: f64 = grades.iter().enumerate().map(|(i, &g)| gain(g, i)).sum();
    let mut ideal: Vec<u32> = relevant.values().copied().collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let best: f64 = ideal.iter().take(DEPTH).enumerate().map(|(i, &g)| gain(g, i)).sum();
    let hits = grades.iter().filter(|g| **g > 0).count();
    let first = grades.iter().position(|g| *g > 0).map_or(0.0, |i| 1.0 / (i as f64 + 1.0));
    [dcg / best, hits as f64 / relevant.len().min(DEPTH) as f64, first]
}

/// Mean and percentile interval over 10,000 resamples of the queries.
fn bootstrap(values: &[f64]) -> (f64, f64, f64) {
    let mut state = 1u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % values.len() as u64) as usize
    };
    let mean = |sum: f64| sum / values.len() as f64;
    let mut means: Vec<f64> =
        (0..10_000).map(|_| mean((0..values.len()).map(|_| values[next()]).sum())).collect();
    means.sort_by(f64::total_cmp);
    (mean(values.iter().sum()), means[250], means[9750])
}

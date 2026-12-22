//! Recall and speed of the HNSW index against an exact scan. One thread. Prints a table.
//!
//!     cargo run --release --example bench_hnsw -- synthetic [COUNT]
//!     cargo run --release --example bench_hnsw -- eval        (after the evaluate example)
//!
//! Also saves the vectors in target/bench/ so that tools/bench_hnswlib.py can run the
//! original C++ library on the same data.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use olgo::codec::{Reader, Writer};
use olgo::hnsw::{Hnsw, Params, quantize};
use olgo::model::{DIM, shared};
use olgo::store;

type Error = Box<dyn std::error::Error>;
const K: usize = 10;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Close to a normal distribution: the sum of twelve uniform numbers.
    fn normal(&mut self) -> f32 {
        (0..12).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32).sum::<f32>() - 6.0
    }
}

/// Unit vectors around 1,000 centres, with most of the variance in few directions.
fn synthetic(count: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let scale: Vec<f32> = (0..DIM).map(|i| 1.0 / (1.0 + i as f32 / 16.0)).collect();
    let mut point = |spread: f32| -> Vec<f32> { scale.iter().map(|s| rng.normal() * s * spread).collect() };
    let centres: Vec<Vec<f32>> = (0..1000).map(|_| point(1.0)).collect();
    (0..count)
        .map(|i| {
            let mut v = point(0.7);
            v.iter_mut().zip(&centres[i % 1000]).for_each(|(v, c)| *v += c);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / norm).collect()
        })
        .collect()
}

fn table(title: &str, index: &Hnsw, queries: &[Vec<i8>]) {
    let start = Instant::now();
    let truth: Vec<Vec<(u32, f32)>> = queries.iter().map(|q| index.search_exact(q, K)).collect();
    let exact = start.elapsed().as_secs_f64() * 1e6 / queries.len() as f64;
    println!("\n{title}: {} vectors, {} queries\n", index.len(), queries.len());
    println!("| Search | Recall@{K} | Mean time | p99 time |\n|---|---:|---:|---:|");
    println!("| exact scan | 1 | {exact:.0} us | |");
    for ef in [16, 32, 64, 128, 256] {
        let (mut found, mut times) = (0, Vec::new());
        for (q, truth) in queries.iter().zip(&truth) {
            let start = Instant::now();
            let got = index.search(q, K, ef);
            times.push(start.elapsed().as_secs_f64() * 1e6);
            // Equal scores are equally right, so compare with the score of the tenth.
            found += got.iter().filter(|g| g.1 >= truth.last().unwrap().1).count().min(truth.len());
        }
        times.sort_by(f64::total_cmp);
        let recall = found as f64 / truth.iter().map(Vec::len).sum::<usize>() as f64;
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!("| ef = {ef} | {recall:.4} | {mean:.0} us | {:.0} us |", times[times.len() * 99 / 100]);
    }
}

fn save(name: &str, vectors: impl Iterator<Item = Vec<f32>>) -> Result<(), Error> {
    std::fs::create_dir_all("target/bench")?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(format!("target/bench/{name}.f32"))?);
    for x in vectors.flatten() {
        file.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("eval") => {
            let index = store::load(Path::new("target/eval/index"))?.index;
            let text = std::fs::read_to_string("eval/queries.json")?;
            let queries: Vec<serde_json::Value> = serde_json::from_str(&text)?;
            let queries: Vec<Vec<f32>> =
                queries.iter().map(|q| shared().query(q["query"].as_str().unwrap())).collect();
            let vectors = index.vectors();
            let ids = (0..u32::MAX).filter(|i| vectors.contains(*i)).take(vectors.len());
            save("eval-base", ids.map(|i| vectors.vector(i).iter().map(|x| f32::from(*x)).collect()))?;
            save("eval-query", queries.iter().cloned())?;
            let queries: Vec<Vec<i8>> = queries.iter().map(|q| quantize(q)).collect();
            table("Passages of the evaluation corpus", vectors, &queries);
        }
        Some("synthetic") => synthetic_run(args.get(1).map_or(Ok(100_000), |n| n.parse())?)?,
        _ => return Err("say synthetic or eval".into()),
    }
    Ok(())
}

fn synthetic_run(count: usize) -> Result<(), Error> {
    let mut rng = Rng(42);
    let mut all = synthetic(count + 500, &mut rng);
    let queries = all.split_off(count);
    save("synthetic-base", all.iter().cloned())?;
    save("synthetic-query", queries.iter().cloned())?;
    let small: Vec<Vec<i8>> = queries.iter().map(|q| quantize(q)).collect();

    let mut index = Hnsw::new(DIM, Params::default());
    let start = Instant::now();
    for (id, v) in all.iter().enumerate() {
        index.insert(id as u32, &quantize(v));
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("insert: {seconds:.0} s, {:.0} vectors/s", count as f64 / seconds);

    // What rounding to int8 costs, before any approximation by the graph.
    let mut kept = 0;
    for (q, small) in queries.iter().zip(&small) {
        let mut exact: Vec<(f32, u32)> = all
            .iter()
            .enumerate()
            .map(|(i, v)| (v.iter().zip(q).map(|(a, b)| a * b).sum(), i as u32))
            .collect();
        exact.select_nth_unstable_by(K, |a, b| b.0.total_cmp(&a.0));
        let truth: HashSet<u32> = exact[..K].iter().map(|e| e.1).collect();
        kept += index.search_exact(small, K).iter().filter(|h| truth.contains(&h.0)).count();
    }
    println!("int8 against f32, both exact: recall@{K} {:.4}", kept as f64 / (K * queries.len()) as f64);
    table("Synthetic, freshly built", &index, &small);

    // Replace 30% in five rounds, as files that change would.
    let start = Instant::now();
    for round in 0..5 {
        let ids: Vec<u32> = (0..count as u32).filter(|i| (i * 7 + round) % 100 < 6).collect();
        ids.iter().for_each(|id| assert!(index.delete(*id)));
        index.consolidate();
        ids.iter().for_each(|id| index.insert(*id, &quantize(&all[*id as usize])));
    }
    println!("\nreplaced 30% in five rounds: {:.0} s", start.elapsed().as_secs_f64());
    table("Synthetic, after the replacements", &index, &small);

    let start = Instant::now();
    (0..count as u32).filter(|i| i % 2 == 0).for_each(|id| assert!(index.delete(id)));
    index.consolidate();
    println!("\ndeleted half: {:.0} s", start.elapsed().as_secs_f64());
    table("Synthetic, after deleting half", &index, &small);

    // The same half in a new graph. Even ids are whole clusters, so many queries now have no
    // close neighbour; only this comparison shows what the repair itself costs.
    let mut fresh = Hnsw::new(DIM, Params::default());
    for id in (0..count as u32).filter(|i| i % 2 == 1) {
        fresh.insert(id, index.vector(id));
    }
    table("Synthetic, the remaining half built from nothing", &fresh, &small);

    let mut w = Writer::default();
    index.write(&mut w);
    let start = Instant::now();
    let back = Hnsw::read(&mut Reader(&w.0))?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    println!("\nindex file part: {} bytes per vector, read in {ms:.0} ms", w.0.len() / back.len());
    Ok(())
}

//! Embedding speed:  cargo run --release --example speed

use std::time::Instant;

use olgo::model::{MAX_TOKENS, shared};

fn main() {
    let start = Instant::now();
    let model = shared();
    println!("load model: {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
    let long = "The quick brown fox jumps over the lazy dog while it rains. ".repeat(100);
    for (name, text) in [("query, 9 tokens", "where is my tax form"), ("full passage, 256 tokens", &long)] {
        assert!(model.tokenizer().encode(text, MAX_TOKENS).len() <= MAX_TOKENS);
        let mut times: Vec<f64> = (0..21)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(model.query(text));
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("{name}: median {:.1} ms, best {:.1} ms (one thread)", times[10], times[0]);
    }
}

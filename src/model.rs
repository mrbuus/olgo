//! Inference for the embedded sentence encoder (multilingual-e5-small, a 12-layer BERT).
//!
//! Weights are int8 on disk and expanded to f32 when loaded. See MODEL.md for the origin.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::Deserialize;

use crate::kernel::{Packed, gelu, matmul, softmax_rows};
use crate::tokenizer::Tokenizer;

pub const DIM: usize = 384;
const HEADS: usize = 12;
const HEAD: usize = DIM / HEADS;
const FFN: usize = 4 * DIM;
const LAYERS: usize = 12;
/// Longer inputs are cut. Chunks are sized to stay below this.
pub const MAX_TOKENS: usize = 256;

static FILE: &[u8] = include_bytes!("../model/e5-mn-en.bin");

#[derive(Deserialize)]
struct Header {
    word_zero: i32,
    pieces: Vec<(String, f64)>,
    tensors: Vec<Tensor>,
}

#[derive(Deserialize)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    i8: bool,
    scale: f32,
    at: usize,
}

struct Linear {
    w: Packed,
    b: Vec<f32>,
}

impl Linear {
    fn apply(&self, x: &[f32], out: &mut Vec<f32>) {
        out.resize(x.len() / self.w.k * self.w.m, 0.0);
        matmul(x, &self.w, out);
        for row in out.chunks_exact_mut(self.w.m) {
            for (o, b) in row.iter_mut().zip(&self.b) {
                *o += b;
            }
        }
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(DIM) {
            let mean = row.iter().sum::<f32>() / DIM as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / DIM as f32;
            let inverse = 1.0 / (var + 1e-12).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.w).zip(&self.b) {
                *v = (*v - mean) * inverse * w + b;
            }
        }
    }
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    up: Linear,
    down: Linear,
    n1: Norm,
    n2: Norm,
}

pub struct Model {
    tokenizer: Tokenizer,
    words: &'static [u8],
    word_scale: f32,
    word_zero: i32,
    positions: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
}

/// The model is loaded once per process, on first use.
pub fn shared() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(Model::load)
}

impl Model {
    /// The file is part of the binary, so a malformed one is a build error, not user input.
    fn load() -> Model {
        assert_eq!(&FILE[..8], b"OLGOMDL1", "embedded model has the wrong format");
        let size = u32::from_le_bytes(FILE[8..12].try_into().unwrap()) as usize;
        let header: Header = serde_json::from_slice(&FILE[12..12 + size]).expect("model header");
        let blob = &FILE[12 + size..];
        let index: HashMap<&str, &Tensor> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let bytes = |t: &Tensor| {
            let len = t.shape.iter().product::<usize>() * if t.i8 { 1 } else { 4 };
            &blob[t.at..t.at + len]
        };
        let floats = |name: &str| -> Vec<f32> {
            let raw = bytes(index[name]).as_chunks::<4>().0;
            raw.iter().map(|b| f32::from_le_bytes(*b)).collect()
        };
        let linear = |name: String| {
            let t = index[format!("{name}.w").as_str()];
            let (raw, scale) = (bytes(t), floats(&format!("{name}.s")));
            let (k, m) = (t.shape[0], t.shape[1]);
            Linear {
                w: Packed::new(k, m, |r, c| f32::from(raw[r * m + c] as i8) * scale[c]),
                b: floats(&format!("{name}.b")),
            }
        };
        let norm = |name: String| Norm { w: floats(&format!("{name}.w")), b: floats(&format!("{name}.b")) };
        let layers = (0..LAYERS)
            .map(|n| Layer {
                q: linear(format!("{n}.q")),
                k: linear(format!("{n}.k")),
                v: linear(format!("{n}.v")),
                o: linear(format!("{n}.o")),
                up: linear(format!("{n}.up")),
                down: linear(format!("{n}.down")),
                n1: norm(format!("{n}.n1")),
                n2: norm(format!("{n}.n2")),
            })
            .collect();
        Model {
            words: bytes(index["word"]),
            word_scale: index["word"].scale,
            word_zero: header.word_zero,
            positions: floats("position"),
            norm: norm("norm".into()),
            layers,
            tokenizer: Tokenizer::new(header.pieces),
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Unit-length vector for a search query.
    pub fn query(&self, text: &str) -> Vec<f32> {
        self.encode(&format!("query: {text}"), &mut Scratch::default())
    }

    /// Unit-length vectors for passages, computed on `threads` threads.
    pub fn passages(&self, texts: &[String], threads: usize) -> Vec<Vec<f32>> {
        let next = AtomicUsize::new(0);
        let out = Mutex::new(vec![Vec::new(); texts.len()]);
        std::thread::scope(|s| {
            for _ in 0..threads.clamp(1, texts.len().max(1)) {
                s.spawn(|| {
                    let mut scratch = Scratch::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(text) = texts.get(i) else { break };
                        let vector = self.encode(&format!("passage: {text}"), &mut scratch);
                        out.lock().unwrap()[i] = vector;
                    }
                });
            }
        });
        out.into_inner().unwrap()
    }

    fn encode(&self, text: &str, s: &mut Scratch) -> Vec<f32> {
        let ids = self.tokenizer.encode(text, MAX_TOKENS);
        let n = ids.len();
        let mut x = Vec::with_capacity(n * DIM);
        for (i, &id) in ids.iter().enumerate() {
            let word = &self.words[id as usize * DIM..][..DIM];
            let position = &self.positions[i * DIM..][..DIM];
            x.extend(
                word.iter()
                    .zip(position)
                    .map(|(&w, p)| (i32::from(w as i8) - self.word_zero) as f32 * self.word_scale + p),
            );
        }
        self.norm.apply(&mut x);
        for layer in &self.layers {
            layer.apply(&mut x, n, s);
        }
        let mut mean = vec![0f32; DIM];
        for row in x.chunks_exact(DIM) {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        let length = mean.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        mean.iter_mut().for_each(|v| *v /= length);
        mean
    }
}

/// Buffers reused between layers and inputs.
#[derive(Default)]
struct Scratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    head: Vec<f32>,
    scores: Vec<f32>,
    mixed: Vec<f32>,
    joined: Vec<f32>,
    out: Vec<f32>,
    wide: Vec<f32>,
    packed: Option<Packed>,
}

impl Layer {
    fn apply(&self, x: &mut [f32], n: usize, s: &mut Scratch) {
        self.q.apply(x, &mut s.q);
        self.k.apply(x, &mut s.k);
        self.v.apply(x, &mut s.v);
        s.joined.resize(n * DIM, 0.0);
        s.scores.resize(n * n, 0.0);
        s.mixed.resize(n * HEAD, 0.0);
        let packed = s.packed.get_or_insert_with(|| Packed::new(0, 0, |_, _| 0.0));
        for h in 0..HEADS {
            let at = h * HEAD;
            s.head.clear();
            for row in s.q.chunks_exact(DIM) {
                s.head.extend_from_slice(&row[at..at + HEAD]);
            }
            packed.refill(HEAD, n, |r, c| s.k[c * DIM + at + r]);
            matmul(&s.head, packed, &mut s.scores);
            softmax_rows(&mut s.scores, n, 1.0 / (HEAD as f32).sqrt());
            packed.refill(n, HEAD, |r, c| s.v[r * DIM + at + c]);
            matmul(&s.scores, packed, &mut s.mixed);
            for (to, from) in s.joined.chunks_exact_mut(DIM).zip(s.mixed.chunks_exact(HEAD)) {
                to[at..at + HEAD].copy_from_slice(from);
            }
        }
        self.o.apply(&s.joined, &mut s.out);
        add(x, &s.out);
        self.n1.apply(x);
        self.up.apply(x, &mut s.wide);
        debug_assert_eq!(s.wide.len(), n * FFN);
        gelu(&mut s.wide);
        self.down.apply(&s.wide, &mut s.out);
        add(x, &s.out);
        self.n2.apply(x);
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

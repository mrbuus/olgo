# Olgo

Private search over the files on your own computer, by words and by meaning, in English and Mongolian.
Everything runs locally in one program: no server, no account, no network access.

You can type Mongolian in Latin letters and find Cyrillic text:

```text
$ olgo search huiten uliral
Read as: хүйтэн улирал

notes/seasons.md:1
    Өвөл бол жилийн хамгийн хүйтэн улирал.
```

*Olgo* is олго, from олох, "to find". Монгол хэлээр: [README.mn.md](README.mn.md)

The parts that make it a search engine are written in this repository, not imported: the HNSW
vector index, the BM25 word index, rank fusion, the crash-safe storage, the transliteration, and the code that
runs the language model. The model's weights are not mine: see [MODEL.md](MODEL.md).

## Quick start

Linux with a recent stable Rust (tested with 1.97):

```bash
cargo install --path .
olgo add ~/notes ~/projects       # choose folders and index them
olgo search "how do I renew my passport"
olgo search '"exact phrase" other words'
olgo update                       # reads only what changed
olgo serve                        # search page on 127.0.0.1
```

`olgo status --skipped` lists every file that was left out, and why. `olgo --help` shows the rest.

## How it works

```mermaid
flowchart LR
    F[Folders] --> S[Scan: ignore files, no links, no secrets]
    S -->|changed files only| P[Text, code, PDF in a child process]
    P --> C[Passages of about 700 characters]
    C --> E[Encoder: 384 numbers per passage]
    C --> B[(BM25)]
    E --> H[(HNSW)]
    Q[Query] --> T[Latin to Cyrillic if it looks Mongolian]
    T --> B
    T --> H
    B --> R[Reciprocal rank fusion]
    H --> R
    R --> O[Files with the matching passage]
```

| Part | File | In short |
|---|---|---|
| Vector index | `src/hnsw.rs` | HNSW over int8 vectors, real deletion with graph repair |
| Word index | `src/bm25.rs` | BM25 updated in place, light English and Mongolian stemming |
| Encoder | `src/model.rs`, `kernel.rs`, `tokenizer.rs` | 12-layer transformer, own matrix kernels for AVX2 and AVX-512 |
| Transliteration | `src/translit.rs` | matches against your own words and 40,000 common ones |
| Storage | `src/store.rs` | checksummed snapshot plus a log |
| Web page | `src/web.rs`, `web/` | loopback only, token, strict content policy |

## Design decisions

**Real deletion.** Marking a vector as deleted keeps a private file's data around and makes the graph worse
over time. Olgo marks first, then unlinks the nodes, reconnects their neighbours and checks that every
remaining node can still be reached. The text of a deleted file is gone from the index files after the
update.

**Exact when small.** Below 2,000 passages Olgo compares with all of them. The graph only starts to pay
off later, as the numbers below show.

**A log, then a snapshot.** Each batch of files is written to a log and flushed to disk before it counts.
A finished update writes a new snapshot beside the old one and renames it. After a crash, the log is
read up to the first damaged record. A damaged snapshot is reported, never guessed at; `olgo update
--rebuild` starts over from your files.

**Fusion by rank.** BM25 scores and cosines have no common scale, so only the positions are combined.

**Query spelling is matched, not generated.** Latin-typed Mongolian has many spellings (`uvul`, `ovol`,
`öwöl`). Olgo looks for known words with a similar sound pattern, and falls back to rules.

## Privacy and safety

- Nothing connects to the network. The model is inside the program.
- Links are never followed. `.gitignore` and `.ignore` files are respected.
- Files such as `.env` and private keys are skipped by name, and any file that contains something
  like a private key or an access token is skipped by content.
- The index holds the text of your files, unencrypted, readable only by your user.
- PDFs are parsed in a separate process with limits on memory and time.
- The search page listens on 127.0.0.1 only. It refuses other `Host` names (DNS rebinding) and requests
  from other sites, and needs a random token from the link that `olgo serve` prints. File text is
  inserted as text, never as HTML.

## Measured

All on a shared 4-core Intel Xeon at 2.30 GHz (a virtual machine with AVX-512) that was running other
work, so times are rough.

### Search quality

104 hand-written queries over 2,000 Wikipedia articles, half English and half Mongolian. nDCG@10, higher
is better. Full table in [eval/RESULTS.md](eval/RESULTS.md); how the labels were made, and why to
be careful with them, in [eval/README.md](eval/README.md).

| Queries (count) | BM25 | Vector | Hybrid |
|---|---:|---:|---:|
| English, words of the article (22) | **0.992** | 0.976 | 0.989 |
| English, other words (22) | 0.853 | **0.957** | 0.929 |
| Mongolian, words of the article (22) | 0.920 | 0.930 | **0.978** |
| Mongolian, other words (22) | 0.592 | 0.407 | **0.724** |
| Mongolian in Latin letters, words of the article (22) | 0.920 | 0.885 | **0.956** |
| Mongolian in Latin letters, other words (22) | 0.592 | 0.411 | **0.710** |
| English query, Mongolian article (16) | 0.344 | **0.482** | 0.421 |

- Hybrid is the best single choice: +0.064 over BM25 (95% interval +0.035 to +0.095) and +0.065 over vector search (95% interval +0.011 to +0.119) in nDCG@10.
- It is not the best everywhere. For English queries in other words, and for English queries about
  Mongolian articles, vector search alone does better.
- Stemming made little difference on queries in the script of the files: at most about 0.02, up or down.
- Vector search is weak on Mongolian queries in other words.

### Vector index

Recall is against an exact scan of the same int8 vectors, one thread, M = 16, ef_construction = 200.
Olgo uses ef = 256.

| | Olgo, 8,336 real passages | hnswlib, same | Olgo, 100,000 synthetic | hnswlib, same |
|---|---:|---:|---:|---:|
| exact scan | 404 us | | 11428 us | |
| ef = 16 | 0.8413, 23 us | 0.7865, 85 us | 0.9884, 77 us | 0.9852, 104 us |
| ef = 64 | 0.9750, 64 us | 0.9577, 305 us | 1.0000, 209 us | 1.0000, 275 us |
| ef = 256 | 0.9990, 225 us | 0.9971, 331 us | 1.0000, 886 us | 1.0000, 1013 us |

The synthetic vectors are clustered and easier than real text, so trust the real ones for recall. An exact
scan of real-sized personal collections is already fast: at 8,336 passages the graph saves well under a
millisecond per query. At 100,000 it is several milliseconds.

Times are only roughly comparable: hnswlib uses float32 vectors and is timed through its Python binding.
Both built the synthetic index in about the same time (73 s and 74 s). Load from other work changed Olgo's own times
by up to two times between runs, so do not read a winner into this table.

After replacing 30% of the synthetic vectors in five rounds, recall at ef = 16 was 0.9904, as good as new.
After deleting half of them at once, recall at ef = 16 was 0.8740, against 0.8606 for a new graph of the
same half, so the repair cost nothing measurable. (Both are low because whole clusters were removed, which
makes the queries harder. At ef = 256 both are above 0.998.) Rounding vectors to int8 changed 1.3% of the true
top ten. All numbers are in [bench/RESULTS.md](bench/RESULTS.md).

To reproduce: `cargo run --release --example evaluate`, then the example `bench_hnsw` with `eval` or
`synthetic`, then `tools/bench_hnswlib.py`.

### Other

- Encoder on one thread (`speed` example): 97 ms to load, 22 ms for a short query, 211 ms for a passage of 256 tokens.
- First indexing of the 2,000 articles (8,336 passages, two threads): 441 s. The index is about 11 MB.
- The encoder agrees with the original ONNX model: cosine of at least 0.98 on every test text.
- Transliteration (`translit` example): the first reading was right for 93.3% of 238 words, and 78.1% of 64
  sentences were right in full. The rules were adjusted on this list, so expect less on new text.

## Limitations

- Tested on Linux only. It needs a Unix system. Without AVX2 it is much slower.
- Indexing by meaning is slow: minutes for thousands of pages. Later updates read only changes.
- Vector search always returns something, even when nothing fits. There is no cut-off.
- Text, Markdown, code and PDF only. No Office files, no scanned pages (OCR), no old Mongolian code
  pages. Files must be UTF-8.
- English and Mongolian Cyrillic are supported. Other scripts work only by exact word, if at all.
- Finding secrets is a set of patterns. It will miss some, and sometimes skip a harmless file.
- Whoever can read your user's files can read the index. It is not encrypted.
- The whole index is held in memory and written out after every update. It was tried with up to 8,336
  passages, not with very large collections.
- The quality labels come from one person, the author of the system.
- The weights come from a third-party package and were not compared with the original.

## Development

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The tests kill the indexer with SIGKILL while it works, cut the log at every byte, flip a bit in every byte of
the snapshot, and send forged requests to the search page.

## Credits

Ideas were taken from the following projects and papers. No code was copied, except where noted.

- [hnswlib](https://github.com/nmslib/hnswlib): the reference HNSW. Its parameter guide shaped the defaults
  and the recall check here, and it is the baseline above. It replaces deleted elements in place; Olgo
  repairs the graph instead, because deleted text should really go.
- [tantivy](https://github.com/quickwit-oss/tantivy): a full search library with immutable segments that are
  merged in the background. Olgo indexes one person's files, so it keeps one mutable index and a log,
  which is simpler and slower at scale. Quoted phrases came from its feature list.
- Malkov and Yashunin, HNSW (2016); Singh et al., FreshDiskANN (2021); Cormack et al., reciprocal
  rank fusion (2009); Robertson et al., BM25; Wang et al., multilingual E5 (2024).
- `tools/romanize.py` is adapted from my own project galig.

## Licence

MIT for the code. The model is MIT, by its authors. Wikipedia text in `eval/` is CC BY-SA 3.0.

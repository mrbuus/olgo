# Vector index measurements

Shared 4-core Intel Xeon at 2.30 GHz with AVX-512, other work running, one thread. Olgo compares int8
vectors, hnswlib float32, and hnswlib is timed through its Python binding, which adds some
time to each call. Compare the recall columns more than the times.

## Real passages, Olgo: `bench_hnsw eval`

Passages of the evaluation corpus: 8336 vectors, 104 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 404 us | |
| ef = 16 | 0.8413 | 23 us | 62 us |
| ef = 32 | 0.9202 | 35 us | 88 us |
| ef = 64 | 0.9750 | 64 us | 115 us |
| ef = 128 | 0.9952 | 104 us | 162 us |
| ef = 256 | 0.9990 | 225 us | 360 us |

## Real passages, hnswlib: `tools/bench_hnswlib.py eval`

insert: 2 s, 4284 vectors/s

| hnswlib search | Recall@10 | Mean time |
|---|---:|---:|
| ef = 16 | 0.7865 | 85 us |
| ef = 32 | 0.8885 | 102 us |
| ef = 64 | 0.9577 | 305 us |
| ef = 128 | 0.9865 | 386 us |
| ef = 256 | 0.9971 | 331 us |

## Synthetic, Olgo: `bench_hnsw synthetic`

insert: 95 s, 1054 vectors/s
int8 against f32, both exact: recall@10 0.9870

Synthetic, freshly built: 100000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 16403 us | |
| ef = 16 | 0.9884 | 135 us | 267 us |
| ef = 32 | 0.9978 | 210 us | 339 us |
| ef = 64 | 1.0000 | 421 us | 629 us |
| ef = 128 | 1.0000 | 757 us | 1302 us |
| ef = 256 | 1.0000 | 1538 us | 2056 us |

replaced 30% in five rounds: 53 s

Synthetic, after the replacements: 100000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 10440 us | |
| ef = 16 | 0.9904 | 122 us | 223 us |
| ef = 32 | 0.9976 | 186 us | 303 us |
| ef = 64 | 1.0000 | 289 us | 413 us |
| ef = 128 | 1.0000 | 601 us | 1431 us |
| ef = 256 | 1.0000 | 1041 us | 1429 us |

deleted half: 4 s

Synthetic, after deleting half: 50000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 4235 us | |
| ef = 16 | 0.8740 | 95 us | 182 us |
| ef = 32 | 0.9342 | 155 us | 266 us |
| ef = 64 | 0.9736 | 264 us | 420 us |
| ef = 128 | 0.9926 | 525 us | 1009 us |
| ef = 256 | 0.9986 | 872 us | 1486 us |

index file part: 478 bytes per vector, read in 85 ms

## Synthetic, hnswlib: `tools/bench_hnswlib.py synthetic`

insert: 73 s, 1372 vectors/s

| hnswlib search | Recall@10 | Mean time |
|---|---:|---:|
| ef = 16 | 0.9852 | 104 us |
| ef = 32 | 0.9994 | 163 us |
| ef = 64 | 1.0000 | 275 us |
| ef = 128 | 1.0000 | 505 us |
| ef = 256 | 1.0000 | 1013 us |

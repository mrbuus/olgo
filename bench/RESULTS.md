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

insert: 74 s, 1360 vectors/s
int8 against f32, both exact: recall@10 0.9870

Synthetic, freshly built: 100000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 11428 us | |
| ef = 16 | 0.9884 | 77 us | 225 us |
| ef = 32 | 0.9978 | 134 us | 254 us |
| ef = 64 | 1.0000 | 209 us | 302 us |
| ef = 128 | 1.0000 | 436 us | 1993 us |
| ef = 256 | 1.0000 | 886 us | 1492 us |

replaced 30% in five rounds: 42 s

Synthetic, after the replacements: 100000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 7022 us | |
| ef = 16 | 0.9904 | 121 us | 234 us |
| ef = 32 | 0.9976 | 197 us | 307 us |
| ef = 64 | 1.0000 | 360 us | 537 us |
| ef = 128 | 1.0000 | 709 us | 907 us |
| ef = 256 | 1.0000 | 1413 us | 1782 us |

deleted half: 4 s

Synthetic, after deleting half: 50000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 4229 us | |
| ef = 16 | 0.8740 | 116 us | 211 us |
| ef = 32 | 0.9342 | 190 us | 318 us |
| ef = 64 | 0.9736 | 320 us | 482 us |
| ef = 128 | 0.9926 | 581 us | 802 us |
| ef = 256 | 0.9986 | 969 us | 1398 us |

Synthetic, the remaining half built from nothing: 50000 vectors, 500 queries

| Search | Recall@10 | Mean time | p99 time |
|---|---:|---:|---:|
| exact scan | 1 | 3554 us | |
| ef = 16 | 0.8606 | 99 us | 233 us |
| ef = 32 | 0.9248 | 153 us | 280 us |
| ef = 64 | 0.9688 | 245 us | 391 us |
| ef = 128 | 0.9904 | 459 us | 666 us |
| ef = 256 | 0.9988 | 848 us | 1074 us |

index file part: 478 bytes per vector, read in 55 ms

## Synthetic, hnswlib: `tools/bench_hnswlib.py synthetic`

insert: 73 s, 1372 vectors/s

| hnswlib search | Recall@10 | Mean time |
|---|---:|---:|
| ef = 16 | 0.9852 | 104 us |
| ef = 32 | 0.9994 | 163 us |
| ef = 64 | 1.0000 | 275 us |
| ef = 128 | 1.0000 | 505 us |
| ef = 256 | 1.0000 | 1013 us |

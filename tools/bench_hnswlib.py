"""The original C++ hnswlib on the vectors that examples/bench_hnsw.rs saved.

    pip install numpy hnswlib
    python tools/bench_hnswlib.py synthetic
    python tools/bench_hnswlib.py eval

Same M, ef_construction and one thread. It compares float32 vectors, Olgo compares int8.
"""

import sys
import time

import hnswlib
import numpy as np

DIM, K = 384, 10


def load(name):
    x = np.fromfile(f"target/bench/{name}.f32", dtype="<f4").reshape(-1, DIM)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


name = sys.argv[1]
base, queries = load(f"{name}-base"), load(f"{name}-query")
index = hnswlib.Index("ip", DIM)
index.init_index(len(base), ef_construction=200, M=16, random_seed=1)
start = time.perf_counter()
index.add_items(base, num_threads=1)
seconds = time.perf_counter() - start
print(f"insert: {seconds:.0f} s, {len(base) / seconds:.0f} vectors/s\n")

scores = queries @ base.T
tenth = -np.partition(-scores, K - 1, axis=1)[:, K - 1]
print(f"| hnswlib search | Recall@{K} | Mean time |\n|---|---:|---:|")
for ef in [16, 32, 64, 128, 256]:
    index.set_ef(ef)
    found, spent = 0, 0.0
    for i, q in enumerate(queries):
        start = time.perf_counter()
        labels, _ = index.knn_query(q, k=K, num_threads=1)
        spent += time.perf_counter() - start
        found += int((scores[i, labels[0]] >= tenth[i] - 1e-6).sum())
    print(
        f"| ef = {ef} | {found / (K * len(queries)):.4f} | {spent / len(queries) * 1e6:.0f} us |"
    )

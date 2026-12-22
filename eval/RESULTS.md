Made by `cargo run --release --example evaluate`.

### English, words of the article (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.988 | 0.977 | 1.000 |
| BM25 | 0.992 | 0.977 | 1.000 |
| Vector | 0.976 | 0.932 | 1.000 |
| Hybrid | 0.989 | 0.977 | 1.000 |

### English, other words (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.855 | 0.955 | 0.830 |
| BM25 | 0.853 | 0.909 | 0.864 |
| Vector | 0.957 | 1.000 | 0.947 |
| Hybrid | 0.929 | 0.955 | 0.932 |

### Mongolian, words of the article (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.932 | 0.962 | 0.970 |
| BM25 | 0.920 | 0.962 | 0.920 |
| Vector | 0.930 | 0.939 | 0.938 |
| Hybrid | 0.978 | 0.977 | 1.000 |

### Mongolian, other words (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.576 | 0.649 | 0.567 |
| BM25 | 0.592 | 0.672 | 0.574 |
| Vector | 0.407 | 0.633 | 0.369 |
| Hybrid | 0.724 | 0.893 | 0.684 |

### Mongolian in Latin letters, words of the article (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.000 | 0.000 | 0.000 |
| BM25 | 0.920 | 0.962 | 0.920 |
| Vector | 0.885 | 0.894 | 0.893 |
| Hybrid | 0.956 | 0.977 | 0.970 |

### Mongolian in Latin letters, other words (22 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.013 | 0.045 | 0.005 |
| BM25 | 0.592 | 0.672 | 0.574 |
| Vector | 0.411 | 0.633 | 0.373 |
| Hybrid | 0.710 | 0.847 | 0.679 |

### English query, Mongolian article (16 queries)

| Ranking | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25, no stemming | 0.323 | 0.365 | 0.406 |
| BM25 | 0.344 | 0.448 | 0.396 |
| Vector | 0.482 | 0.604 | 0.528 |
| Hybrid | 0.421 | 0.573 | 0.489 |

### Hybrid against each part, all 104 queries

| Comparison | Mean nDCG@10 difference | 95% interval |
|---|---:|---:|
| Hybrid minus BM25 | +0.064 | +0.035 to +0.095 |
| Hybrid minus vector | +0.065 | +0.011 to +0.119 |

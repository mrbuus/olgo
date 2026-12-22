# Evaluation data

- `corpus.jsonl`: 1,000 Simple English and 1,000 Mongolian Wikipedia articles from the 2023-06-01
  dumps, as published by TensorFlow Datasets. The text is by Wikipedia contributors, under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), not under the MIT licence of the
  code. The title of each record names the article. Made by `tools/wikipedia.py`.
- `queries.json`: 104 queries. 44 are English, 44 Mongolian (each also typed in Latin letters), and 16
  are English queries whose answer is a Mongolian article.
  - `keyword` queries use words of the article. `meaning` queries describe it in other words.
  - Grade 2 answers the query, grade 1 is related. Anything else counts as 0.
- `RESULTS.md`: written by `cargo run --release --example evaluate`.
- `translit.tsv`: words and sentences in Latin-typed Mongolian with the right Cyrillic. The
  transliteration rules were adjusted after looking at this list, so its score is optimistic.

## How far to trust it

- The queries were written from the articles before Olgo was run on them. Each had one target article.
- Related articles were then graded among the top 4 of keyword, vector and hybrid search. All grades
  come from the author of the system, not from independent judges, and are based on the title and the
  opening of each article. An article that nobody looked at counts as 0.
- Ranking settings were not tuned on these queries. Running them did reveal one crash in the code that
  cuts snippets, which was fixed. That does not affect ranking.
- With 22 queries or fewer in a group, small differences mean nothing. See the intervals in the results.
- Encyclopedia articles are cleaner than real notes, and 2,000 files is a small collection.

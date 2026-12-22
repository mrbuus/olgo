"""Build the two small language tables that src/translit.rs embeds.

data/mn_words.txt  Frequent Mongolian words with their counts in Mongolian Wikipedia.
data/en_words.txt  Frequent English words, for telling "on" from "он".
data/langid.bin    For each Latin letter trigram, how much more likely it is in Mongolian
                   typed in Latin letters than in English (log ratio * 16, as int8).

    python tools/build_lang.py MN_WIKI SIMPLE_WIKI data
"""

from __future__ import annotations

import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from romanize import romanize_aligned, sample_style
from wikipedia import articles

WORDS = 40_000
ENGLISH_WORDS = 3000
# Position in this string is the letter code; "_" marks a word boundary, "?" anything else.
LETTERS = "_abcdefghijklmnopqrstuvwxyzöü?"
CODE = {c: i for i, c in enumerate(LETTERS)}
MONGOLIAN = re.compile(r"[абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя]+")
ENGLISH = re.compile(r"[a-z]+")


def trigrams(word: str) -> list[int]:
    n = len(LETTERS)
    codes = [0, *(CODE.get(c, n - 1) for c in word), 0]
    return [
        (a * n + b) * n + c
        for a, b, c in zip(codes, codes[1:], codes[2:], strict=False)
    ]


def main() -> None:
    mn, simple, out = map(Path, sys.argv[1:])
    mongolian: Counter = Counter()
    for _, text in articles(mn):
        mongolian.update(MONGOLIAN.findall(text.lower()))
    english: Counter = Counter()
    for _, text in articles(simple):
        english.update(ENGLISH.findall(text.lower()))
    for words in (mongolian, english):
        for word in [w for w in words if len(w) < 2 or words[w] < 3]:
            del words[word]

    top = mongolian.most_common(WORDS)
    lines = "".join(f"{w} {c}\n" for w, c in top)
    (out / "mn_words.txt").write_text(lines, encoding="utf-8")

    common = "".join(f"{w}\n" for w, _ in english.most_common(ENGLISH_WORDS))
    (out / "en_words.txt").write_text(common, encoding="utf-8")

    rng = random.Random(0)
    size = len(LETTERS) ** 3
    counts = [[0.5] * size, [0.5] * size]
    # The square root keeps a few very common words from dominating the letter statistics.
    for word, count in mongolian.items():
        for _ in range(4):
            style = sample_style(rng, rng.choice(["clean", "casual", "chat"]))
            latin = "".join(lat for _, lat in romanize_aligned(word, style, rng))
            for t in trigrams(latin):
                counts[0][t] += math.sqrt(count) / 4
    for word, count in english.items():
        for t in trigrams(word):
            counts[1][t] += math.sqrt(count)
    totals = [sum(c) for c in counts]
    table = bytearray()
    for a, b in zip(*counts, strict=True):
        ratio = math.log(a / totals[0]) - math.log(b / totals[1])
        table.append(max(-127, min(127, round(ratio * 16))) & 0xFF)
    (out / "langid.bin").write_bytes(table)
    print(f"{len(top):,} words, {size:,} trigrams")


if __name__ == "__main__":
    main()

"""Simulate how people type Mongolian on a Latin keyboard.

There is no single romanization in everyday use: the same writer may spell
"ө" as "u" or "o", drop vowels, or shorten common words. `Style` holds one
writer's habits. Taken from the sibling project `galig`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

VOWELS = set("аэиоуөүяеёюы")
CYRILLIC = set("абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя")

FIXED = {
    "а": "a", "б": "b", "г": "g", "д": "d", "ё": "yo", "з": "z", "и": "i",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "ч": "ch", "ш": "sh", "щ": "sh",
    "ъ": "", "э": "e", "ю": "yu", "я": "ya",
}  # fmt: skip

# Letters whose spelling depends on the writer: (options, weights).
CHOICES = {
    "в": (["v", "w"], [8, 2]),
    "е": (["ye", "e", "y"], [5, 4, 1]),
    "ж": (["j", "zh"], [9, 1]),
    "й": (["i", "y"], [8, 2]),
    "ө": (["u", "o", "ö"], [5, 4, 1]),
    "ү": (["u", "v", "ü"], [8, 1, 1]),
    "х": (["h", "kh", "x"], [7, 2, 1]),
    "ц": (["ts", "c"], [7, 3]),
    "ы": (["ii", "y", "i"], [4, 3, 3]),
    "ь": (["i", ""], [6, 4]),
}

# Chat abbreviations, aligned per Cyrillic character ("" = not typed).
ABBREVIATIONS = {
    "байна": [("b", "", "", "n", ""), ("b", "", "", "n", "a")],
    "байгаа": [("b", "", "", "g", "a", "a"), ("b", "", "", "g", "a", "")],
    "байсан": [("b", "", "", "s", "a", "n"), ("b", "", "", "s", "", "n")],
    "байх": [("b", "", "", "h"), ("b", "a", "", "h")],
    "гэж": [("g", "", "j")],
    "гэсэн": [("g", "", "s", "", "n"), ("g", "", "s", "e", "n")],
    "юм": [("y", "m")],
    "болон": [("b", "", "l", "", "n")],
    "бол": [("b", "", "l")],
}


@dataclass
class Style:
    """One writer's habits. `drop` and `abbreviate` are probabilities."""

    mapping: dict[str, str] = field(default_factory=dict)
    inconsistent: float = 0.0  # chance of re-drawing a variable letter
    drop: float = 0.0  # chance of dropping a short, non-initial vowel
    shorten: float = 0.0  # chance of typing a long vowel once
    abbreviate: float = 0.0


LEVELS = ("clean", "casual", "chat")


def sample_style(rng: random.Random, level: str) -> Style:
    mapping = dict(FIXED)
    for letter, (options, weights) in CHOICES.items():
        mapping[letter] = rng.choices(options, weights)[0]
    if level == "clean":
        return Style(mapping)
    if level == "casual":
        return Style(mapping, 0.1, 0.03, 0.05, 0.1)
    if level == "chat":
        return Style(mapping, 0.15, 0.2, 0.2, 0.6)
    raise ValueError(f"unknown level: {level}")


def _word(word: str, style: Style, rng: random.Random) -> list[str]:
    if word in ABBREVIATIONS and rng.random() < style.abbreviate:
        return list(rng.choice(ABBREVIATIONS[word]))
    out = []
    for i, ch in enumerate(word):
        latin = style.mapping[ch]
        if ch in CHOICES and rng.random() < style.inconsistent:
            latin = rng.choices(*CHOICES[ch])[0]
        if i > 0 and ch in VOWELS:
            second_half = word[i - 1] == ch
            long = second_half or word[i + 1 : i + 2] == ch
            after_vowel = word[i - 1] in VOWELS
            if second_half and rng.random() < style.shorten:
                latin = ""
            elif not long and not after_vowel and rng.random() < style.drop:
                latin = ""
        out.append(latin)
    if not any(out):
        out = [style.mapping[c] for c in word]
    return out


def romanize_aligned(
    text: str, style: Style, rng: random.Random
) -> list[tuple[str, str]]:
    """Return (cyrillic_char, latin_string) pairs for lower-case `text`."""
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] in CYRILLIC:
            j += 1
        if j > i:
            pairs.extend(zip(text[i:j], _word(text[i:j], style, rng), strict=True))
            i = j
        else:
            pairs.append((text[i], text[i]))
            i += 1
    return pairs

"""Word rules for tokens/word (fertility), and the other text-only helpers the metrics share.

Fertility is tokens ÷ words. The word count belongs to the text, not to the tokenizer, so every
tokenizer is divided by the same count. The headline uses SHARED; the other rules are the ones
earlier RAI reports used, so their numbers can be matched:

    shared   runs of letters, hyphen-joined forms as one word ("s-a", "într-o", "Cluj-Napoca"),
             numbers as words ("1.570,04" is one)                      this bake-off's headline
    spaces   anything between whitespace                               ciprianursu_, George Deac
    w        \\w+ (letters, digits, underscore; hyphens split)          Kamvia (roen)
    letters  runs of letters only (hyphens split, numbers not words)  pax (pax-k/rai)

On the v0 corpus they differ by up to ~5% overall and ~9% on legal (README, "Word rules").
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

_L = r"[^\W\d_]"  # one letter: a word character that is not a digit or underscore
SHARED = re.compile(rf"{_L}+(?:-{_L}+)*|\d+(?:[.,]\d+)*")
RULES: dict[str, re.Pattern[str]] = {
    "shared": SHARED,
    "spaces": re.compile(r"\S+"),
    "w": re.compile(r"\w+"),
    "letters": re.compile(rf"{_L}+"),
}
AUTHORS = {"shared": "this bake-off", "spaces": "ciprianursu_, George Deac", "w": "Kamvia", "letters": "pax"}

# Numbers as Romanian writes them: 1.570,04 · 03/09/2031 · 10:30 · 12,5%
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*%?")

# Romanian diacritic letters in either encoding: what "diacritic preservation" counts.
DIACRITICS = frozenset("ăâîșțĂÂÎȘȚşţŞŢ")
_COMMA_ST = frozenset("șțȘȚ")


def count_words(text: str, rule: str = "shared") -> int:
    return sum(1 for _ in RULES[rule].finditer(text))


def word_counts(texts: Iterable[str]) -> Counter[str]:
    """Occurrences of every word (SHARED rule) in the texts, case kept."""
    c: Counter[str] = Counter()
    for t in texts:
        c.update(m[0] for m in SHARED.finditer(t))
    return c


def number_counts(texts: Iterable[str]) -> Counter[str]:
    c: Counter[str] = Counter()
    for t in texts:
        c.update(m[0] for m in NUMBER.finditer(t))
    return c


def has_comma_st(word: str) -> bool:
    """True if the word has ș/ț/Ș/Ț, i.e. a cedilla spelling of it exists."""
    return not _COMMA_ST.isdisjoint(word)


def diacritic_count(text: str) -> int:
    return sum(ch in DIACRITICS for ch in text)


def cap_text(text: str, cap: int) -> str:
    """The first `cap` characters of a document, cut at the last whitespace so no word is split."""
    if len(text) <= cap:
        return text
    cut = max(text.rfind(c, 0, cap + 1) for c in " \n\t")
    return text[: cut if cut > 0 else cap]

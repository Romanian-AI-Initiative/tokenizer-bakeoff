"""Romanian text normalisation shared by the corpus builder and the harness.

The rules are the ones G2 agreed on: Unicode NFC, legacy cedilla ş/ţ/Ş/Ţ -> comma-below ș/ț/Ș/Ț,
never lowercase, never strip diacritics. The test-corpus variants are built from the normalised
text with `to_cedilla` and `strip_diacritics`.

`normalize` and `_fix_stray_cedillas` are taken from pax-k/rai (src/rai/text.py, Apache-2.0,
Copyright 2026-2027 rai contributors, https://github.com/pax-k/rai), so that this harness and
the RAI tokenizers normalise text identically. See NOTICE.
"""

from __future__ import annotations

import unicodedata

# Legacy cedilla forms (wrong for Romanian) -> comma-below forms (correct).
CEDILLA_TO_COMMA = {
    "\u015f": "\u0219",  # ş -> ș
    "\u015e": "\u0218",  # Ş -> Ș
    "\u0163": "\u021b",  # ţ -> ț
    "\u0162": "\u021a",  # Ţ -> Ț
}
COMMA_TO_CEDILLA = {comma: cedilla for cedilla, comma in CEDILLA_TO_COMMA.items()}
CEDILLA_LETTERS = frozenset(CEDILLA_TO_COMMA)
_CEDILLA_TABLE = str.maketrans(CEDILLA_TO_COMMA)
_COMMA_TABLE = str.maketrans(COMMA_TO_CEDILLA)
_COMMA_LETTERS = frozenset(COMMA_TO_CEDILLA)

# The ten Romanian diacritic letters, as they are after normalisation.
RO_DIACRITICS = frozenset("ăâîșțĂÂÎȘȚ")

# The `stripped` variant: every Romanian diacritic letter to its base letter.
STRIP_TABLE = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")


def _fix_stray_cedillas(text: str) -> str:
    """Turn cedillas (U+0327) that NFC would compose with a mapped ș/ț into comma-below marks (U+0326).

    Such a cedilla follows the letter within its run of combining marks, with only marks of a lower
    combining class (overlays, nukta) or other such cedillas before it; any other mark of class 202 or
    more blocks it, as in NFC.
    """
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch not in _COMMA_LETTERS:
            continue
        for j in range(i + 1, len(chars)):
            c = chars[j]
            if c == "\u0327":
                chars[j] = "\u0326"
                continue
            ccc = unicodedata.combining(c)
            if ccc == 0 or ccc >= 202:
                break
    return "".join(chars)


def normalize(text: str) -> str:
    """Unicode NFC, then cedilla ş/ţ -> comma-below ș/ț. Never lowercases, never strips diacritics.

    NFC first: a decomposed "s + U+0327" composes to "ş" and is then mapped; a decomposed
    "s + U+0326" composes straight to "ș". A ş with further cedillas stacked on it leaves "ș" +
    U+0327 after the mapping, which NFC would turn back into ş; those cedillas become comma-below
    marks too and NFC runs once more. The result is NFC, has no cedilla letter, and is a fixed
    point: normalize(normalize(x)) == normalize(x).
    """
    out = unicodedata.normalize("NFC", text).translate(_CEDILLA_TABLE)
    if "\u0327" in out:
        fixed = _fix_stray_cedillas(out)
        if fixed != out:
            out = unicodedata.normalize("NFC", fixed)
    return out


def to_cedilla(text: str) -> str:
    """The `cedilla` variant: normalise, then write every ș/ț/Ș/Ț with the legacy cedilla letter.

    Used to test whether a tokenizer gives ş and ș the same tokens. normalize(to_cedilla(x)) ==
    normalize(x).
    """
    return normalize(text).translate(_COMMA_TABLE)


def strip_diacritics(text: str) -> str:
    """The `stripped` variant: normalise, then ă/â -> a, î -> i, ș -> s, ț -> t (both cases).

    Only the Romanian letters are stripped; other accented letters (é, ö in names) stay, since
    people who type Romanian without diacritics still paste foreign names as they are.
    """
    return normalize(text).translate(STRIP_TABLE)


def has_cedilla(text: str) -> bool:
    """True if the text has a legacy cedilla ş/ţ/Ş/Ţ, precomposed or decomposed."""
    return any(ch in CEDILLA_LETTERS for ch in unicodedata.normalize("NFC", text))


def cedilla_count(text: str) -> int:
    """Number of legacy cedilla letters ş/ţ/Ş/Ţ, precomposed or decomposed. Count before normalising."""
    return sum(ch in CEDILLA_LETTERS for ch in unicodedata.normalize("NFC", text))


def diacritic_stats(text: str) -> tuple[int, int]:
    """(Romanian diacritic letters, alphabetic letters) in the text, cedilla forms counted as ș/ț."""
    letters = diacritics = 0
    for ch in normalize(text):
        if ch.isalpha():
            letters += 1
            diacritics += ch in RO_DIACRITICS
    return diacritics, letters


def diacritic_rate(text: str) -> float:
    """Share of letters that are Romanian diacritics, cedilla forms included; 0.0 if no letters.

    Text typed without diacritics is at or near 0, which is how the manifest flags it.
    """
    d, n = diacritic_stats(text)
    return d / n if n else 0.0

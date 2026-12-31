"""The text variants every tokenizer is measured on, all built from a corpus document at run time.

    original    the document as the source has it (cedillas, decomposed letters as typed)
    normalised  NFC + cedilla -> comma-below (G2's rule): the headline variant
    cedilla     every ș/ț written with the legacy cedilla ş/ţ
    stripped    no Romanian diacritics (ă/â -> a, î -> i, ș -> s, ț -> t), as many people type
    upper       ALL CAPS (headlines, "ART. 1" in laws)
    title       Title Case: the first letter of every word capitalised, the rest kept

Every variant except `original` starts from the normalised text, so each one changes exactly one
thing; their word counts are the normalised text's.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from bakeoff.normalize import normalize, strip_diacritics, to_cedilla

_WORD_START = re.compile(r"(?<![^\W\d_])[^\W\d_]")


def title_case(text: str) -> str:
    """Capitalise the first letter of every run of letters; unlike str.title, keep the rest ("NATO")."""
    return _WORD_START.sub(lambda m: m[0].upper(), text)


VARIANTS: dict[str, Callable[[str], str]] = {
    "original": lambda t: t,
    "normalised": normalize,
    "cedilla": to_cedilla,
    "stripped": strip_diacritics,
    "upper": lambda t: normalize(t).upper(),
    "title": lambda t: title_case(normalize(t)),
}
NAMES = tuple(VARIANTS)


def make(text: str, variant: str) -> str:
    return VARIANTS[variant](text)

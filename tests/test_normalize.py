"""Tests for bakeoff.normalize.

The oracle and the Hypothesis strategies follow pax-k/rai tests/test_properties_normalize.py
(Apache-2.0), so both repos check normalisation the same way.
"""

import re
import unicodedata

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from bakeoff.normalize import (
    CEDILLA_TO_COMMA,
    RO_DIACRITICS,
    cedilla_count,
    diacritic_rate,
    diacritic_stats,
    has_cedilla,
    normalize,
    strip_diacritics,
    to_cedilla,
)

CEDILLA_LETTERS = "\u015f\u0163\u015e\u0162"  # ş ţ Ş Ţ
COMMA_LETTERS = "\u0219\u021b\u0218\u021a"  # ș ț Ș Ț
COMBINING = "\u0326\u0327\u0306\u0302\u0301\u0328\u031b"  # comma below, cedilla, breve, circumflex, acute, ogonek, horn
DECOMPOSED = [
    "s\u0326",
    "t\u0326",
    "S\u0326",
    "T\u0326",
    "s\u0327",
    "t\u0327",
    "S\u0327",
    "T\u0327",
    "a\u0306",
    "A\u0306",
    "a\u0302",
    "A\u0302",
    "i\u0302",
    "I\u0302",
]
ASCII_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
RO_LETTERS = ASCII_LETTERS + "ăâîșțĂÂÎȘȚ" + CEDILLA_LETTERS
PUNCT = "0123456789 .,;:!?-–„”\"'()\n\t"

# Free text: stray combining marks may stack on any letter.
ro_text = st.lists(
    st.one_of(
        st.sampled_from(RO_LETTERS),
        st.sampled_from(DECOMPOSED),
        st.sampled_from(COMBINING),
        st.sampled_from(PUNCT),
        st.characters(codec="utf-8"),
    ),
    max_size=40,
).map("".join)

# Text in which no combining mark stands alone: every letter carries at most one mark.
single_mark_text = st.lists(
    st.one_of(
        st.sampled_from(RO_LETTERS),
        st.sampled_from(DECOMPOSED),
        st.sampled_from(PUNCT),
        st.characters(codec="utf-8", exclude_categories=("Mn", "Mc", "Me")),
    ),
    max_size=40,
).map("".join)


def _nfd_oracle(text: str) -> str:
    """Independent route: decompose, turn a cedilla directly under s/t/S/T into a comma below, recompose."""
    return unicodedata.normalize("NFC", re.sub("([stST])\u0327", "\\1\u0326", unicodedata.normalize("NFD", text)))


# --- normalize -----------------------------------------------------------------------------------


def test_mapping_is_exactly_the_four_letters():
    assert CEDILLA_TO_COMMA == dict(zip(CEDILLA_LETTERS, COMMA_LETTERS, strict=True))
    assert frozenset("ăâîșțĂÂÎȘȚ") == RO_DIACRITICS


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ştefan şi Ţepeş au ţinut ţara", "Ștefan și Țepeș au ținut țara"),
        ("s\u0327i t\u0327ara", "și țara"),  # decomposed cedilla
        ("s\u0326i t\u0326ara", "și țara"),  # decomposed comma below
        ("ma\u0306r i\u0302n ca\u0302mp", "măr în câmp"),  # decomposed breve and circumflex
        ("Fata e în fața casei", "Fata e în fața casei"),  # already normalised: unchanged
    ],
)
def test_normalize_examples(raw, expected):
    assert normalize(raw) == expected


def test_never_lowercases_or_strips():
    text = "ĂÂÎȘȚ ăâîșț STATUL ROMÂN"
    assert normalize(text) == text


def test_stacked_cedillas_become_comma_marks():
    # ş + U+0327: the mapped ș must not let NFC rebuild ş from the stray cedilla.
    out = normalize("\u015f\u0327")
    assert not has_cedilla(out)
    assert normalize(out) == out


@settings(max_examples=300, deadline=None)
@given(single_mark_text)
@example("Ştefan şi ţara Ţepeş s\u0327 T\u0327 a\u0306")
def test_normalize_matches_decomposed_oracle(text):
    assert normalize(text) == _nfd_oracle(text)


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_normalize_is_stable_nfc_without_cedillas(text):
    out = normalize(text)
    assert unicodedata.is_normalized("NFC", out)
    assert normalize(out) == out
    assert not has_cedilla(out)


@settings(max_examples=300, deadline=None)
@given(ro_text)
def test_untouched_outside_cedilla_letters(text):
    nfc = unicodedata.normalize("NFC", text)
    if not set(nfc) & set(CEDILLA_LETTERS):
        assert normalize(text) == nfc
    else:
        assert len(normalize(text)) == len(nfc)


# --- variants ------------------------------------------------------------------------------------


def test_to_cedilla_example():
    assert to_cedilla("Ștefan și Țepeș, ţara") == "Ştefan şi Ţepeş, ţara"


def test_strip_diacritics_example():
    assert strip_diacritics("Știința în țară: mâine, Ăla, Îmi, ŞI") == "Stiinta in tara: maine, Ala, Imi, SI"


def test_strip_keeps_foreign_accents():
    assert strip_diacritics("café în München") == "café in München"


@settings(max_examples=300, deadline=None)
@given(single_mark_text)
def test_cedilla_variant_round_trips_through_normalize(text):
    ced = to_cedilla(text)
    assert not set(ced) & set(COMMA_LETTERS)
    assert normalize(ced) == normalize(text)


@settings(max_examples=300, deadline=None)
@given(single_mark_text)
def test_stripped_variant_has_no_romanian_diacritics(text):
    out = strip_diacritics(text)
    assert not set(out) & (RO_DIACRITICS | set(CEDILLA_LETTERS))
    assert len(out) == len(normalize(text))


# --- stats ---------------------------------------------------------------------------------------


def test_has_cedilla_and_count():
    assert has_cedilla("ţară")
    assert has_cedilla("t\u0327ara")
    assert not has_cedilla("țară")
    assert cedilla_count("Şi ţara s\u0327i ș") == 3


def test_diacritic_stats_count_cedillas_as_diacritics():
    # "ţară": 4 letters, ţ and ă are diacritics.
    assert diacritic_stats("ţară 123!") == (2, 4)
    assert diacritic_rate("ţară") == 0.5
    assert diacritic_rate("tara") == 0.0
    assert diacritic_rate("123 !") == 0.0

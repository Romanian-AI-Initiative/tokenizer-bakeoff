"""bakeoff.words, bakeoff.variants and bakeoff.probes: the text-only pieces of the metrics."""

import pytest

from bakeoff import probes, variants, words

SENTENCE = "Ștefan și-a luat 1.570,04 lei, într-o zi."


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("shared", ["Ștefan", "și-a", "luat", "1.570,04", "lei", "într-o", "zi"]),
        ("spaces", ["Ștefan", "și-a", "luat", "1.570,04", "lei,", "într-o", "zi."]),
        ("w", ["Ștefan", "și", "a", "luat", "1", "570", "04", "lei", "într", "o", "zi"]),
        ("letters", ["Ștefan", "și", "a", "luat", "lei", "într", "o", "zi"]),
    ],
)
def test_word_rules(rule, expected):
    assert words.RULES[rule].findall(SENTENCE) == expected
    assert words.count_words(SENTENCE, rule) == len(expected)


def test_shared_rule_keeps_hyphenated_names_and_skips_lone_hyphens():
    assert words.SHARED.findall("Cluj-Napoca - Iași; n-am ") == ["Cluj-Napoca", "Iași", "n-am"]


def test_word_and_number_counts():
    c = words.word_counts(["și-a și-a zi", "zi 10:30"])
    assert c == {"și-a": 2, "zi": 2, "10": 1, "30": 1}
    assert words.number_counts(["la 10:30, 12,5% din 1.570,04"]) == {"10:30": 1, "12,5%": 1, "1.570,04": 1}


def test_diacritics_and_comma_letters():
    assert words.diacritic_count("ăâî șț ş ţ abc") == 7
    assert words.has_comma_st("țară") and not words.has_comma_st("ţară") and not words.has_comma_st("mâine")


def test_cap_text_cuts_at_whitespace():
    text = "unu doi trei patru"
    assert words.cap_text(text, 100) is text
    assert words.cap_text(text, 9) == "unu doi"  # never "unu doi t"
    assert words.cap_text(text, 7) == "unu doi"
    assert words.cap_text("abcdefgh", 4) == "abcd"  # no whitespace to cut at


def test_variants_change_one_thing_each():
    raw = "Ştiinţa, NATO şi ţara"
    assert variants.make(raw, "original") == raw
    assert variants.make(raw, "normalised") == "Știința, NATO și țara"
    assert variants.make(raw, "cedilla") == "Ştiinţa, NATO şi ţara"
    assert variants.make(raw, "stripped") == "Stiinta, NATO si tara"
    assert variants.make(raw, "upper") == "ȘTIINȚA, NATO ȘI ȚARA"
    assert variants.make(raw, "title") == "Știința, NATO Și Țara"  # str.title would give "Nato"
    assert set(variants.NAMES) == set(variants.VARIANTS)


def test_title_case_capitalises_after_hyphens_and_digits():
    assert variants.title_case("și-a luat 3 mere") == "Și-A Luat 3 Mere"


def test_probes_are_fixed_width_and_reproducible():
    a, b = probes.probes(), probes.probes()
    assert a == b
    for fmt, items in a.items():
        assert len(items) == probes.PER_FORMAT
        assert len({len(s) for s in items}) == 1, fmt
    assert a["decimal"][0].count(".") == 1 and "," in a["decimal"][0]

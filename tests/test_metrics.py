"""bakeoff.metrics on a tiny corpus with tokenizers whose every count is known in advance."""

from __future__ import annotations

import json
import math

import pytest

from bakeoff import metrics, variants, words
from bakeoff.custom.utf8_bytes import UTF8Bytes
from bakeoff.normalize import normalize


class Lossy:
    """Lower-cases and drops diacritics; one token per character; "#" is its unknown token."""

    vocab_size = 100
    unk_ids = frozenset({0})
    _strip = str.maketrans("ăâîșțşţ", "aaistst")

    def encode(self, text):
        return [0 if ch == "#" else 1 + ord(ch) % 99 for ch in text.lower().translate(self._strip)]

    def decode(self, ids):
        return "".join("?" if i == 0 else "x" for i in ids)

    def special_tokens(self):
        return ["<|im_start|>", "<|fim_prefix|>", "<tool_call>", "<s>"]


@pytest.fixture
def docs(corpus_dir):
    return metrics.load_docs(corpus_dir)


def test_load_docs_in_manifest_order_and_checked(corpus_dir, docs):
    assert [d.id for d in docs] == ["wiki-1", "wiki-2", "news-1"]
    assert docs[0].text.startswith("Ştefan")  # the original text, cedilla and all
    data = corpus_dir / "data" / "wiki.jsonl"
    data.write_text(data.read_text(encoding="utf-8").replace("Mare", "Mic"), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        metrics.load_docs(corpus_dir)
    data.unlink()
    with pytest.raises(FileNotFoundError, match="make corpus"):
        metrics.load_docs(corpus_dir)


def test_profile_counts_every_variant(docs):
    p = metrics.profile(docs, cap=40)
    for v in variants.NAMES:
        assert p["chars"][v] == [len(variants.make(d.text, v)) for d in docs]
        assert p["bytes"][v] == [len(variants.make(d.text, v).encode()) for d in docs]
    norm = [normalize(d.text) for d in docs]
    assert p["words"]["shared"] == [words.count_words(t) for t in norm]
    assert set(p["words"]) == set(words.RULES)
    assert p["capped"]["chars"] == [len(words.cap_text(t, 40)) for t in norm]
    assert all(c <= 40 for c in p["capped"]["chars"])
    assert p["diacritics"][0] == words.diacritic_count(norm[0])


def test_utf8_bytes_counts(docs):
    lex = metrics.lexicon(docs)
    counts, timing = metrics.measure(UTF8Bytes(), docs, lex, cap=40)
    for v in variants.NAMES:
        assert counts["tokens"][v] == [len(variants.make(d.text, v).encode()) for d in docs]
        assert counts["roundtrip_failures"][v] == []
    norm = [normalize(d.text) for d in docs]
    # every byte of a multi-byte character decodes to U+FFFD on its own
    partial = [sum(len(ch.encode()) for ch in t if ord(ch) > 127) for t in norm]
    assert counts["partial_tokens"]["normalised"] == {str(i): n for i, n in enumerate(partial) if n}
    assert counts["unk_tokens"]["normalised"] == {}
    assert counts["diacritics_out"] == [words.diacritic_count(t) for t in norm]
    assert counts["tokens_capped"] == [len(words.cap_text(t, 40).encode()) for t in norm]
    assert counts["vocab_use"]["used"] == len({b for t in norm for b in t.encode()})
    lw = counts["lexicon"]["wiki"]
    assert lw["single"] == sum(c for w, c in words.word_counts(norm[:2]).items() if len((" " + w).encode()) == 1)
    assert lw["cedilla_same"] == 0 < lw["cedilla_words"]  # ș and ş are different bytes
    assert counts["probes"]["year"] == {"n": 200, "tokens": 1000, "modal": 200, "pattern": "1+1+1+1+1"}
    assert counts["special_tokens"] == {"count": 0, "chat": [], "tools": [], "fim": []}
    assert timing["bytes"] == sum(len(t.encode()) for t in norm)


def test_lossy_tokenizer_fails_round_trip_and_reports_unknowns(corpus_dir):
    docs = metrics.load_docs(corpus_dir)
    docs = [*docs, metrics.Doc("news-2", "news", "un # necunoscut")]
    counts, _ = metrics.measure(Lossy(), docs, metrics.lexicon(docs))
    assert counts["roundtrip_failures"]["normalised"] == [0, 1, 2, 3]
    assert counts["roundtrip_loose_failures"] == [0, 1, 2, 3]
    assert counts["unk_tokens"]["normalised"] == {"3": 1}
    assert counts["diacritics_out"] == [0, 0, 0, 0]
    assert counts["lexicon"]["wiki"]["cedilla_same"] == counts["lexicon"]["wiki"]["cedilla_words"] > 0
    st = counts["special_tokens"]
    assert st["count"] == 4 and st["chat"] == ["<|im_start|>"] and st["fim"] == ["<|fim_prefix|>"]
    assert st["tools"] == ["<tool_call>"]


def test_lexicon_is_sorted_and_counted_per_domain(docs):
    lex = metrics.lexicon(docs)
    assert lex.domains == ["news", "wiki"]
    assert lex.words == sorted(lex.words)
    i = lex.words.index("Bine")
    assert lex.word_counts["news"][i] == 3 and lex.word_counts["wiki"][i] == 0
    assert "Ștefan" in lex.words and "Ştefan" not in lex.words  # normalised first
    assert lex.number_counts["wiki"][lex.numbers.index("1.570,04")] == 1


def test_renyi_efficiency():
    assert metrics.renyi_efficiency([5] * 16, 16) == pytest.approx(1.0)
    assert metrics.renyi_efficiency([100], 16) == 0.0
    skewed = metrics.renyi_efficiency([100, 1, 1, 1], 4)
    assert 0 < skewed < metrics.renyi_efficiency([25, 25, 25, 25], 4)
    h = math.log(sum((c / 103) ** 2.5 for c in [100, 1, 1, 1])) / (1 - 2.5)
    assert skewed == pytest.approx(h / math.log(4))


def test_cache_key_ignores_descriptions_only():
    spec = {"name": "t", "kind": "custom", "entrypoint": "m:f", "notes": "a", "status": "ready"}
    k = metrics.cache_key(spec, "c")
    assert k == metrics.cache_key({**spec, "notes": "b", "status": "gated", "licence": "mit"}, "c")
    assert k != metrics.cache_key({**spec, "entrypoint": "m:g"}, "c")
    assert k != metrics.cache_key(spec, "d")
    assert k != metrics.cache_key(spec, "c", part="flores")


def test_measure_flores_normalises_romanian_only():
    pairs = [("1", "Ţara", "Country"), ("2", "Ştiu", "I know")]
    out = metrics.measure_flores(UTF8Bytes(), pairs)
    assert out["ids"] == ["1", "2"]
    assert out["ro"] == [len("Țara".encode()), len("Știu".encode())]
    assert out["en"] == [7, 6]
    json.dumps(out)

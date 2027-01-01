"""bakeoff.custom.rai_superbpe on a tiny hand-made two-stage tokenizer (no network)."""

from __future__ import annotations

import json
import random
from itertools import pairwise
from pathlib import Path

import pytest

from bakeoff.adapters import sha256_file
from bakeoff.custom import rai_superbpe
from bakeoff.custom.rai_superbpe import SuperBPE, load, read_rules

STAGE1_MERGES = [("d", "e"), ("Ġ", "l"), ("Ġl", "a"), ("Ġ", "o"), ("Ġ", "de")]


def make_stage1(tmp_path: Path, extra_merges=()):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    specials = [f"<|c{i}|>" for i in range(rai_superbpe.SPECIALS)]
    vocab = {s: i for i, s in enumerate(specials)}
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[ch] = len(vocab)
    merges = [*STAGE1_MERGES, *extra_merges]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(specials)
    path = tmp_path / "stage1.json"
    tok.save(str(path))
    return Tokenizer.from_file(str(path)), path


def write_rules(path: Path, pairs) -> Path:
    path.write_text("".join(f"{a} {b} 9 5 7\n" for a, b in pairs), encoding="utf-8")
    return path


@pytest.fixture
def bundle(tmp_path):
    stage1, s1 = make_stage1(tmp_path)
    n = stage1.get_vocab_size()
    t = stage1.token_to_id
    # 0: "de" + " la" -> "de la"; 1: that + " o" -> "de la o"; 2: " de" + " la" -> " de la"
    pairs = [(t("de"), t("Ġla")), (n, t("Ġo")), (t("Ġde"), t("Ġla"))]
    rules = write_rules(tmp_path / "rules.tsv", pairs)
    manifest = {"cutoff": n, "vocab": n + len(pairs), "min_documents": 5}
    return SuperBPE(s1, rules, manifest, {"source": "test"}), stage1, pairs, n


def reference_stage2(ids: list[int], pairs, n: int) -> list[int]:
    """Plain ranked-pair BPE over ids: merge the lowest-ranked adjacent pair, leftmost first."""
    rank = {p: k for k, p in enumerate(pairs)}
    ids = list(ids)
    while True:
        best = min(((rank[(a, b)], i) for i, (a, b) in enumerate(pairwise(ids)) if (a, b) in rank), default=None)
        if best is None:
            return ids
        k, i = best
        ids[i : i + 2] = [n + k]


def test_cross_word_merges_in_rank_order(bundle):
    tok, stage1, _, n = bundle
    assert tok.vocab_size == n + 3
    assert tok.encode("de la") == [n]
    assert tok.encode("de la o") == [n + 1]  # a rule may use an id an earlier rule made
    assert tok.decode([n + 1]) == "de la o"
    assert tok.encode("x de la") == [stage1.token_to_id("x"), n + 2]


def test_stage2_matches_plain_bpe_over_ids(bundle):
    tok, stage1, pairs, n = bundle
    rng = random.Random(0)
    for _ in range(200):
        text = " ".join(rng.choice(["de", "la", "o", "de la", "x", "ș"]) for _ in range(rng.randint(1, 12)))
        first = stage1.encode(text, add_special_tokens=False).ids
        assert tok.encode(text) == reference_stage2(first, pairs, n), text
        assert tok.decode(tok.encode(text)) == text


def test_empty_text_and_literal_special_strings(bundle):
    tok, _, _, _ = bundle
    assert tok.encode("") == []
    ids = tok.encode("<|c5|>")
    assert 5 not in ids and len(ids) > 1  # the control string is text, not control token 5
    assert tok.decode(ids) == "<|c5|>"


@pytest.fixture
def coverage_bundle(tmp_path):
    from tokenizers import normalizers

    # In ByteLevel, " é" is ĠÃ©. The space merges with the first byte before the
    # two bytes of é can merge. Without a leading space, é has its own complete id.
    base, path = make_stage1(tmp_path, [("Ġ", "Ã"), ("Ã", "©"), ("ï", "¿")])
    base.normalizer = normalizers.NFC()
    base.encode_special_tokens = True
    base.save(str(path))
    t = base.token_to_id
    rules = write_rules(tmp_path / "rules.tsv", [(t("de"), t("Ġla")), (t("x"), t("ĠÃ"))])
    n = base.get_vocab_size()

    def build(mode, rows, **overrides):
        size = 2 + (len(rows) if mode == "unicode" else 0)
        manifest = {"cutoff": n, "vocab": n + size, "rules": size, "coverage": {"mode": mode, "pairs": rows}}
        return SuperBPE(path, rules, {**manifest, **overrides}, {})

    return base, build


@pytest.mark.parametrize("mode", ["unicode", "reuse"])
def test_coverage_follows_learned_merges_and_preserves_bytes(coverage_bundle, mode):
    base, build = coverage_bundle
    n = base.get_vocab_size()
    a, b = base.encode(" é").ids
    reuse = [base.token_to_id("Ġ"), base.token_to_id("Ã©")]
    tok = build(mode, [[a, b]] if mode == "unicode" else [[a, b, *reuse]])
    out = [n + 2] if mode == "unicode" else reuse
    assert tok.vocab_size == n + (3 if mode == "unicode" else 2)
    assert tok.encode("de la é é") == [n, *out, *out]
    assert tok.encode("x é") == [n + 1, b]  # learned rule consumes a before coverage can
    assert tok.decode([n + 1, b]) == "x é"
    assert [tok.decode([a]), tok.decode([b])] == [" \ufffd", "\ufffd"]
    assert all("\ufffd" not in tok.decode([i]) for i in out)
    assert tok.stage1_ids([*out, 5, *out]) == [a, b, 5, a, b]
    assert tok.stage1_ids([*out, b]) == ([a, b, b] if mode == "unicode" else [*reuse, b])
    text = " e\u0301<|c5|> é\x00"
    ids = tok.encode(text)
    assert all(i >= rai_superbpe.SPECIALS for i in ids)
    assert tok.decode(ids) == " é<|c5|> é\x00"
    assert tok.stage1_ids(ids) == base.encode(text).ids


def test_unicode_ids_follow_manifest_order(coverage_bundle):
    base, build = coverage_bundle
    first = base.get_vocab_size() + 2
    rows = [base.encode(text).ids for text in ("ș", " é")]
    assert build("unicode", rows).encode("ș é") == [first, first + 1]
    assert build("unicode", rows[::-1]).encode("ș é") == [first + 1, first]


def test_unicode_regional_uses_ranked_rules_once(tmp_path):
    # As in v1.4.0, the added rules have zero counts. Some complete a character
    # in several steps, others merge two already complete pieces of a word.
    base, path = make_stage1(tmp_path, [("Ġ", "a"), ("u", "c"), ("uc", "h")])
    n = base.get_vocab_size()
    completion = base.encode("ș").ids
    a, b, c, d = base.encode("🙂").ids
    left, right = base.encode(" auch").ids
    rules = write_rules(tmp_path / "rules.tsv", [base.encode("de la").ids])
    extra = [completion, (a, b), (n + 2, c), (n + 3, d), (left, right)]
    with rules.open("a", encoding="utf-8") as f:
        for x, y in extra:
            f.write(f"{x} {y} 0 0 0\n")
    manifest = {
        "cutoff": n,
        "rules": 6,
        "vocab": n + 6,
        "min_documents": 0,
        "unicode_upgrade": {"source_coverage": {"mode": "unicode", "pairs": [completion]}},
        "regional": {"source_vocab": n + 5, "extra": 1},
    }
    tok = SuperBPE(path, rules, manifest, {})
    text = "de laș🙂 auch"
    ids = tok.encode(text)
    assert ids == [n, n + 1, n + 4, n + 5]
    assert tok.vocab_size == n + 6
    assert tok.stage1_ids(ids) == base.encode(text).ids
    assert tok.decode(ids) == text
    assert tok.decode([n + 4]) == "🙂"
    assert tok.decode([n + 5]) == " auch"


def test_invalid_coverage_is_rejected(coverage_bundle):
    base, build = coverage_bundle
    n = base.get_vocab_size()
    a, b = base.encode(" é").ids
    x, y = base.token_to_id("Ġ"), base.token_to_id("Ã©")
    for mode, rows in (
        ("other", [[a, b]]),
        ("unicode", []),
        ("unicode", [[a, b], [a, b]]),
        ("reuse", [[a, b, x, y]] * 2),
        ("unicode", [[a, b, x, y]]),
        ("reuse", [[a, b]]),
        ("unicode", [[float(a), b]]),
        ("unicode", [[a, 5]]),  # control
        ("reuse", [[a, b, n, y]]),  # stage-2 id
        ("unicode", [[x, y]]),  # ordinary tokens
        ("unicode", [[b, b]]),  # still incomplete
        ("unicode", [base.encode("\ufffd").ids]),  # replacement character
        ("reuse", [[a, b, a, b]]),  # outputs must each be complete
        ("reuse", [[a, b, y, x]]),  # outputs change the bytes
    ):
        with pytest.raises(ValueError):
            build(mode, rows)
    with pytest.raises(ValueError, match="rule count"):
        build("unicode", [[a, b]], rules=2)
    with pytest.raises(ValueError, match="rule count"):
        build("reuse", [[a, b, x, y]], rules=3)
    with pytest.raises(ValueError, match="manifest says"):
        build("unicode", [[a, b]], vocab=n + 2)
    with pytest.raises(ValueError, match="same token"):
        build("unicode", [[base.token_to_id("Ã"), b]])  # é is already in stage 1


def test_bad_rules_are_refused(tmp_path):
    stage1, _ = make_stage1(tmp_path)
    n = stage1.get_vocab_size()
    t = stage1.token_to_id
    for pairs, msg in (
        ([(5, t("de"))], "uses id"),  # a control token
        ([(t("de"), n)], "uses id"),  # an id no rule has made yet
    ):
        with pytest.raises(ValueError, match=msg):
            read_rules(write_rules(tmp_path / "r.tsv", pairs), n)
    (tmp_path / "r.tsv").write_text(f"{t('de')} {t('Ġla')} 9 5 7 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="5 integers"):
        read_rules(tmp_path / "r.tsv", n)
    (tmp_path / "r.tsv").write_text(f"{t('de')} {t('Ġla')} 9 3 7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        read_rules(tmp_path / "r.tsv", n, min_documents=5)


def test_manifest_must_match_the_files(tmp_path):
    stage1, s1 = make_stage1(tmp_path)
    n = stage1.get_vocab_size()
    t = stage1.token_to_id
    rules = write_rules(tmp_path / "rules.tsv", [(t("de"), t("Ġla"))])
    with pytest.raises(ValueError, match="manifest says"):
        SuperBPE(s1, rules, {"cutoff": n - 1, "vocab": n + 1}, {})
    with pytest.raises(ValueError, match="manifest says"):
        SuperBPE(s1, rules, {"cutoff": n, "vocab": n + 2}, {})
    dup = write_rules(tmp_path / "dup.tsv", [(t("de"), t("Ġla"))] * 2)
    with pytest.raises(ValueError, match="same token"):
        SuperBPE(s1, dup, {"cutoff": n, "vocab": n + 2}, {})


def test_load_checks_every_file(tmp_path, monkeypatch):
    stage1, s1 = make_stage1(tmp_path)
    n = stage1.get_vocab_size()
    rules = write_rules(tmp_path / "rules.tsv", [(stage1.token_to_id("de"), stage1.token_to_id("Ġla"))])
    sha = {"stage1.json": sha256_file(s1), "rules.tsv": sha256_file(rules)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cutoff": n, "vocab": n + 1, "stage1_sha256": sha["stage1.json"]}))
    sha["manifest.json"] = sha256_file(manifest)
    asked = []

    def fake_fetch(*, repo, filename, revision, sha256):
        asked.append(filename)
        path = tmp_path / Path(filename).name
        assert sha256_file(path) == sha256
        return path, {"source": f"{repo}/{filename}", "revision": revision, "files": {path.name: sha256}}

    monkeypatch.setattr(rai_superbpe, "fetch_file", fake_fetch)
    tok = load("someone/repo", "a" * 40, sha, subfolder="variants/x")
    assert tok.vocab_size == n + 1 and tok.encode("de la") == [n]
    assert asked == ["variants/x/stage1.json", "variants/x/rules.tsv", "variants/x/manifest.json"]
    assert tok.provenance == {"source": "someone/repo/variants/x", "revision": "a" * 40, "files": sha}

    with pytest.raises(ValueError, match="sha256 needed"):
        load("someone/repo", "a" * 40, {"stage1.json": sha["stage1.json"]})
    manifest.write_text(json.dumps({"cutoff": n, "vocab": n + 1, "stage1_sha256": "0" * 64}))
    sha["manifest.json"] = sha256_file(manifest)
    with pytest.raises(ValueError, match=r"lists another stage1\.json"):
        load("someone/repo", "a" * 40, sha)

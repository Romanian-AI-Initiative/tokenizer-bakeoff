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


def make_stage1(tmp_path: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    specials = [f"<|c{i}|>" for i in range(rai_superbpe.SPECIALS)]
    vocab = {s: i for i, s in enumerate(specials)}
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[ch] = len(vocab)
    for a, b in STAGE1_MERGES:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=STAGE1_MERGES))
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

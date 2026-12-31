"""Tiny tokenizers of every kind, trained locally so the tests never touch the network."""

import base64
from pathlib import Path

import pytest

TRAIN_TEXT = [
    "Ștefan și țara au mers la piață.",
    "Fata e în fața casei, iar mâine plouă în București și în Iași.",
    "Legea nr. 8/1996 privind dreptul de autor și drepturile conexe.",
    "Salut, ce faci? Bine, mersi! Ne vedem mâine la 10:30.",
] * 50
BOS, EOS, EOT = "<s>", "</s>", "<|endoftext|>"
MAX_LEN = 16  # model_max_length of the HF fixture: the adapter must ignore it


@pytest.fixture(scope="session")
def bpe_json(tmp_path_factory) -> Path:
    """Byte-level BPE whose post-processor adds BOS by default, as many real tokenizers do."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=[BOS, EOS, EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(TRAIN_TEXT, trainer)
    tok.post_processor = processors.TemplateProcessing(single=f"{BOS} $A", special_tokens=[(BOS, tok.token_to_id(BOS))])
    path = tmp_path_factory.mktemp("bpe") / "tokenizer.json"
    tok.save(str(path))
    return path


@pytest.fixture(scope="session")
def hf_dir(bpe_json, tmp_path_factory) -> Path:
    """The same BPE saved in transformers format, with a short model_max_length."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(bpe_json),
        bos_token=BOS,
        eos_token=EOS,
        model_max_length=MAX_LEN,
        clean_up_tokenization_spaces=False,
    )
    out = tmp_path_factory.mktemp("hf")
    tok.save_pretrained(str(out))
    return out


@pytest.fixture(scope="session")
def sp_model(tmp_path_factory) -> Path:
    """SentencePiece BPE with byte fallback and the default nmt_nfkc normaliser."""
    import sentencepiece as spm

    prefix = tmp_path_factory.mktemp("sp") / "sp"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(TRAIN_TEXT),
        model_prefix=str(prefix),
        vocab_size=320,
        model_type="bpe",
        byte_fallback=True,
        character_coverage=1.0,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    return prefix.with_suffix(".model")


TIKTOKEN_PATTERN = r"""'s|\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+"""
TIKTOKEN_SPECIALS = {EOT: 300}


@pytest.fixture(scope="session")
def tiktoken_file(tmp_path_factory) -> Path:
    """A tiktoken ranks file: the 256 bytes plus a few Romanian merges."""
    ranks = {bytes([i]): i for i in range(256)}
    for word in ("ș", "ț", "ă", "î", "și", "în"):  # a merge is reachable only if its parts are ranked
        ranks[word.encode()] = len(ranks)
    path = tmp_path_factory.mktemp("tt") / "ro.tiktoken"
    path.write_text("".join(f"{base64.b64encode(b).decode()} {r}\n" for b, r in ranks.items()))
    return path


# --- A tiny test corpus, laid out like corpus/ ------------------------------------------------------

CORPUS_DOCS = [
    ("wiki-1", "wiki", "Ştefan cel Mare și-a luat cartea în 1.570,04 lei, într-o zi."),
    ("wiki-2", "wiki", "Legea nr. 8/1996 privind dreptul de autor.\n\nArt. 1 Țara are drepturi."),
    ("news-1", "news", "Ce faci?  Bine, mersi! Ne vedem mâine la 10:30 în București. " * 3),
]


def write_corpus(root: Path, docs=CORPUS_DOCS) -> Path:
    """manifest.jsonl + data/<domain>.jsonl, as bakeoff.corpus writes them."""
    import hashlib
    import json

    (root / "data").mkdir(parents=True, exist_ok=True)
    rows, by_domain = [], {}
    for i, domain, text in docs:
        rows.append({"id": i, "domain": domain, "sha256": hashlib.sha256(text.encode()).hexdigest()})
        by_domain.setdefault(domain, []).append({"id": i, "text": text})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for domain, recs in by_domain.items():
        (root / "data" / f"{domain}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8"
        )
    return root


@pytest.fixture
def corpus_dir(tmp_path) -> Path:
    return write_corpus(tmp_path / "corpus")

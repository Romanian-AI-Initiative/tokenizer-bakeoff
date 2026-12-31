"""Tests for bakeoff.adapters: the counting rules hold for every kind, and provenance is recorded."""

import fnmatch
import shutil

import pytest
from conftest import BOS, EOT, MAX_LEN, TIKTOKEN_PATTERN, TIKTOKEN_SPECIALS
from hypothesis import given, settings
from hypothesis import strategies as st

from bakeoff.adapters import (
    ADAPTERS,
    HF_TOKENIZER_PATTERNS,
    WEIGHT_PATTERNS,
    CustomAdapter,
    HFAdapter,
    SentencePieceAdapter,
    TiktokenAdapter,
    TokenizerAdapter,
    TokenizersJSONAdapter,
    fetch_file,
    load_adapter,
    sha256_file,
)

ROMANIAN = "Ștefan și țara au mers la piață.\n  Fata e în fața casei — „Bună!”\tLegea nr. 8/1996"
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="session")
def lossless(bpe_json, hf_dir, tiktoken_file):
    """Adapters whose tokenizers are byte-level without a normaliser: they must round-trip any text."""
    return {
        "tokenizers_json": TokenizersJSONAdapter("bpe", bpe_json),
        "hf": HFAdapter("bpe-hf", str(hf_dir)),
        "tiktoken": TiktokenAdapter(
            "tt", path=tiktoken_file, pattern=TIKTOKEN_PATTERN, special_tokens=TIKTOKEN_SPECIALS
        ),
        "custom": CustomAdapter("utf8-bytes", "bakeoff.custom.utf8_bytes:load"),
    }


def test_every_kind_has_an_adapter():
    assert set(ADAPTERS) == {"hf", "tokenizers_json", "sentencepiece", "tiktoken", "custom"}


@pytest.mark.parametrize("kind", ["tokenizers_json", "hf", "tiktoken", "custom"])
def test_interface_and_round_trip(lossless, kind):
    tok = lossless[kind]
    assert isinstance(tok, TokenizerAdapter)
    assert tok.kind == kind == tok.provenance["kind"]
    assert tok.encode("") == []
    ids = tok.encode(ROMANIAN)
    assert ids and all(isinstance(i, int) and 0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == ROMANIAN


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=60))
def test_byte_level_adapters_round_trip_any_text(lossless, text):
    for tok in lossless.values():
        assert tok.decode(tok.encode(text)) == text, tok.name


def test_vocab_sizes_include_special_tokens(lossless, bpe_json):
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(str(bpe_json))
    assert lossless["tokenizers_json"].vocab_size == raw.get_vocab_size(with_added_tokens=True)
    assert lossless["hf"].vocab_size == raw.get_vocab_size(with_added_tokens=True)
    assert lossless["tiktoken"].vocab_size == max(TIKTOKEN_SPECIALS.values()) + 1
    assert lossless["custom"].vocab_size == 256


def test_no_bos_or_eos_added(lossless, bpe_json):
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(str(bpe_json))
    bos = raw.token_to_id(BOS)
    assert raw.encode("Ștefan").ids[0] == bos  # the tokenizer itself adds BOS by default...
    for kind in ("tokenizers_json", "hf"):
        assert bos not in lossless[kind].encode("Ștefan")  # ...the adapters do not


@pytest.mark.parametrize("kind", ["tokenizers_json", "hf", "tiktoken"])
def test_special_token_strings_are_ordinary_text(lossless, bpe_json, kind):
    from tokenizers import Tokenizer

    text = f"pagina conține {EOT} și {BOS}"
    special = {TIKTOKEN_SPECIALS[EOT]} if kind == "tiktoken" else {Tokenizer.from_file(str(bpe_json)).token_to_id(EOT)}
    ids = lossless[kind].encode(text)
    assert not special & set(ids)
    assert lossless[kind].decode(ids) == text


def test_hf_and_raw_json_agree_and_hf_never_truncates(lossless):
    long = ROMANIAN * 20
    ids = lossless["hf"].encode(long)
    assert len(ids) > MAX_LEN
    assert ids == lossless["tokenizers_json"].encode(long)


def test_hf_decode_keeps_spaces_before_punctuation(lossless):
    text = "a , b . c ? d !"
    assert lossless["hf"].decode(lossless["hf"].encode(text)) == text


def test_sentencepiece(sp_model):
    import sentencepiece as spm

    tok = SentencePieceAdapter("sp", sp_model)
    raw = spm.SentencePieceProcessor(model_file=str(sp_model))
    assert tok.vocab_size == raw.get_piece_size()
    assert raw.bos_id() not in tok.encode("Ștefan") and raw.eos_id() not in tok.encode("Ștefan")
    # A character never seen in training falls back to its UTF-8 bytes and still decodes.
    ids = tok.encode("ğ")
    assert any(raw.is_byte(i) for i in ids)
    assert tok.decode(tok.encode("Ștefan ğ")) == "Ștefan ğ"
    # The model's own normaliser squeezes whitespace. The adapter must not hide it: the harness
    # reports it as a round-trip failure.
    assert tok.decode(tok.encode("a  b\nc")) != "a  b\nc"


# --- fetch_file and provenance ---------------------------------------------------------------------


def test_fetch_local_file(bpe_json):
    local, prov = fetch_file(path=bpe_json)
    assert local == bpe_json
    assert prov == {"source": str(bpe_json), "revision": None, "files": {"tokenizer.json": sha256_file(bpe_json)}}
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fetch_file(path=bpe_json, sha256="0" * 64)
    with pytest.raises(ValueError, match="exactly one"):
        fetch_file(path=bpe_json, url="file:///x")
    with pytest.raises(FileNotFoundError):
        fetch_file(path=bpe_json.parent / "missing.json")


def test_fetch_url_must_be_pinned_and_is_cached(bpe_json, tmp_path, monkeypatch):
    monkeypatch.setenv("BAKEOFF_CACHE", str(tmp_path / "cache"))
    url, digest = bpe_json.as_uri(), sha256_file(bpe_json)
    with pytest.raises(ValueError, match=f"add sha256: {digest}"):
        fetch_file(url=url)
    local, prov = fetch_file(url=url, sha256=digest)
    assert local.is_relative_to(tmp_path / "cache") and sha256_file(local) == digest
    assert prov["source"] == url and prov["files"] == {"tokenizer.json": digest}
    assert fetch_file(url=url, sha256=digest)[0] == local  # served from the cache


def test_fetch_hub_file_records_the_commit(bpe_json, tmp_path, monkeypatch):
    import huggingface_hub

    snap = tmp_path / "models--org--tok" / "snapshots" / SHA
    (snap / "sub").mkdir(parents=True)
    shutil.copy(bpe_json, snap / "sub" / "tokenizer.json")
    calls = []

    def fake_download(repo, filename, revision=None, repo_type=None):
        calls.append((repo, filename, revision, repo_type))
        return str(snap / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    local, prov = fetch_file(repo="org/tok", filename="sub/tokenizer.json", revision="main")
    assert calls == [("org/tok", "sub/tokenizer.json", "main", None)]
    assert local == snap / "sub" / "tokenizer.json"
    assert prov["revision"] == SHA and prov["source"] == "org/tok/sub/tokenizer.json"
    # A file in a Space (where pax's tokenizers live) is named as such.
    _, prov = fetch_file(repo="org/demo", repo_type="space", filename="sub/tokenizer.json", revision=SHA)
    assert calls[-1] == ("org/demo", "sub/tokenizer.json", SHA, "space")
    assert prov["source"] == "spaces/org/demo/sub/tokenizer.json"


def test_hf_hub_downloads_only_tokenizer_files(hf_dir, tmp_path, monkeypatch):
    import huggingface_hub

    snap = tmp_path / "models--org--tok" / "snapshots" / SHA
    shutil.copytree(hf_dir, snap)
    seen = {}

    def fake_snapshot(repo, revision=None, allow_patterns=None):
        seen.update(repo=repo, revision=revision, allow_patterns=allow_patterns)
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    tok = HFAdapter("hub", "org/tok", revision="main")
    assert seen["repo"] == "org/tok" and seen["revision"] == "main"
    assert tok.provenance["revision"] == SHA
    assert "tokenizer.json" in tok.provenance["files"]
    for weights in ("model.safetensors", "pytorch_model.bin", "original/consolidated.00.pth", "model.gguf"):
        assert not any(fnmatch.fnmatch(weights, p) for p in seen["allow_patterns"])
    assert not set(WEIGHT_PATTERNS) & set(seen["allow_patterns"])
    assert "*.py" not in seen["allow_patterns"]  # remote code only with trust_remote_code
    assert fnmatch.fnmatch("original/tokenizer.model", "*.model") and "*.model" in HF_TOKENIZER_PATTERNS


# --- load_adapter ----------------------------------------------------------------------------------


def test_load_adapter_builds_every_kind(bpe_json, hf_dir, sp_model, tiktoken_file):
    specs = [
        {"name": "a", "kind": "tokenizers_json", "path": str(bpe_json)},
        {"name": "b", "kind": "hf", "source": str(hf_dir)},
        {"name": "c", "kind": "sentencepiece", "path": str(sp_model)},
        {"name": "d", "kind": "tiktoken", "path": str(tiktoken_file), "pattern": TIKTOKEN_PATTERN},
        {"name": "e", "kind": "custom", "entrypoint": "bakeoff.custom.utf8_bytes:load"},
    ]
    for spec in specs:
        tok = load_adapter(spec)
        assert (tok.name, tok.kind) == (spec["name"], spec["kind"])
        assert tok.decode(tok.encode("Ștefan și țara")) == "Ștefan și țara"
    assert load_adapter(specs[0]).provenance["files"] == {"tokenizer.json": sha256_file(bpe_json)}


def test_load_adapter_rejects_bad_specs(bpe_json):
    with pytest.raises(ValueError, match="unknown kind"):
        load_adapter({"name": "x", "kind": "gguf"})
    with pytest.raises(ValueError, match="name"):
        load_adapter({"kind": "tokenizers_json", "path": str(bpe_json)})
    with pytest.raises(ValueError, match="pattern"):
        load_adapter({"name": "x", "kind": "tiktoken", "path": str(bpe_json)})


def test_custom_entrypoint_is_checked():
    with pytest.raises(ValueError, match="module:factory"):
        CustomAdapter("x", "bakeoff.custom.utf8_bytes")
    with pytest.raises(TypeError, match="encode, decode"):
        CustomAdapter("x", "builtins:object")


def test_utf8_bytes_counts_bytes():
    tok = CustomAdapter("utf8-bytes", "bakeoff.custom.utf8_bytes:load")
    assert len(tok.encode("ș")) == len("ș".encode()) == 2
    assert tok.decode(tok.encode("ș")[:1]) == "\ufffd"


def test_hf_agrees_with_its_own_files(lossless):
    assert lossless["hf"].disagreements() == []


def test_hf_disagreement_with_its_files_is_reported(hf_dir, sp_model, tmp_path):
    """transformers 5 rebuilt LLMic, Salamandra and umT5 differently from their files; verify must say so."""
    import json
    import shutil

    local = tmp_path / "hf"
    shutil.copytree(hf_dir, local)
    tok = HFAdapter("drift", str(local))
    spec = json.loads((local / "tokenizer.json").read_text(encoding="utf-8"))
    spec["normalizer"] = {"type": "Lowercase"}  # what transformers would have dropped
    (local / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
    shutil.copy(sp_model, local / "tokenizer.model")
    found = tok.disagreements()
    assert len(found) == 2
    assert "tokenizer.json give different ids" in found[0]
    assert "tokenizer.model give different token counts" in found[1]

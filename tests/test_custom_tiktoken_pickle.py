"""Tests for bakeoff.custom.tiktoken_pickle: real tiktoken pickles load; anything else is refused."""

import os
import pickle

import pytest
import tiktoken
from conftest import EOT, TIKTOKEN_PATTERN, TIKTOKEN_SPECIALS
from tiktoken.load import load_tiktoken_bpe

from bakeoff.adapters import load_adapter
from bakeoff.custom import tiktoken_pickle


def _as_encoding(state) -> bytes:
    """A pickle of tiktoken.core.Encoding with an arbitrary state, as a crafted file could hold."""
    body = pickle.dumps(state, protocol=3)[2:-1]  # without PROTO and STOP; 3 stores bytes natively
    return b"\x80\x03ctiktoken.core\nEncoding\n)\x81" + body + b"b."


GOOD = {"name": "x", "pat_str": "y", "mergeable_ranks": {b"a": 0}, "special_tokens": {}}


class _Evil:
    def __reduce__(self):
        return (os.getcwd, ())


@pytest.fixture(scope="module")
def encoding(tiktoken_file):
    ranks = load_tiktoken_bpe(str(tiktoken_file))
    return tiktoken.Encoding("test", pat_str=TIKTOKEN_PATTERN, mergeable_ranks=ranks, special_tokens=TIKTOKEN_SPECIALS)


@pytest.fixture
def pkl(tmp_path, encoding):
    path = tmp_path / "tokenizer.pkl"
    path.write_bytes(pickle.dumps(encoding))  # what nanochat writes
    return path


def test_loads_like_the_original(pkl, encoding):
    tok = tiktoken_pickle.load(path=pkl)
    text = f"Ștefan s-a dus într-o zi. {EOT}"
    assert tok.encode(text) == encoding.encode_ordinary(text)
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == encoding.n_vocab
    assert TIKTOKEN_SPECIALS[EOT] not in tok.encode(text)  # special-token strings are text


def test_via_registry_entrypoint(pkl):
    entrypoint = "bakeoff.custom.tiktoken_pickle:load"
    tok = load_adapter({"name": "p", "kind": "custom", "entrypoint": entrypoint, "options": {"path": pkl}})
    assert tok.decode(tok.encode("fața și-a")) == "fața și-a"
    assert tok.provenance["files"]


def test_other_globals_are_refused(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError, match="getcwd"):
        tiktoken_pickle.read_encoding_state(path)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (pickle.dumps({"name": "x"}), "not a pickled tiktoken Encoding"),
        (_as_encoding("gpt2"), "by name"),
        (_as_encoding({"name": "x", "pat_str": "y"}), "not a pickled tiktoken Encoding"),
        (_as_encoding({**GOOD, "mergeable_ranks": {"a": 0}}), "bytes to int"),
        (_as_encoding({**GOOD, "special_tokens": {1: 2}}), "str to int"),
        (_as_encoding({**GOOD, "name": 1}), "strings"),
    ],
)
def test_bad_state_is_refused(tmp_path, data, message):
    path = tmp_path / "bad.pkl"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        tiktoken_pickle.read_encoding_state(path)

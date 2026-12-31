"""Tokenizers published only as a pickled tiktoken Encoding (nanochat's tokenizer.pkl), read
without running any code from the pickle.

Loading a pickle can call any Python function the file names, so pickles are never loaded with
pickle.load here. This reader resolves exactly one name, tiktoken.core.Encoding, to a stand-in
that only keeps the saved state (name, pat_str, mergeable_ranks, special_tokens); any other name
stops the load. The state is type-checked and handed to tiktoken.Encoding. The file is pinned by
sha256 like every other download.

Registry entry:

    - name: rost-tok-bilingual
      kind: custom
      entrypoint: bakeoff.custom.tiktoken_pickle:load
      options: {repo: stefaniancu/rost-tok-bilingual, filename: tokenizer.pkl, revision: ..., sha256: ...}
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Sequence
from typing import Any

from bakeoff.adapters import fetch_file

ALLOWED = ("tiktoken.core", "Encoding")


class _EncodingState:
    """Stands in for tiktoken.core.Encoding while unpickling: stores the state, runs nothing."""

    def __setstate__(self, state: Any) -> None:
        self.state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> type:
        if (module, name) == ALLOWED:
            return _EncodingState
        raise pickle.UnpicklingError(f"refusing {module}.{name}: only tiktoken.core.Encoding is allowed")


def read_encoding_state(path: str | os.PathLike) -> dict[str, Any]:
    """The constructor arguments of the tiktoken Encoding pickled at `path`, checked."""
    with open(path, "rb") as f:
        obj = _Unpickler(f).load()
    state = getattr(obj, "state", None) if isinstance(obj, _EncodingState) else None
    if isinstance(state, str):
        raise ValueError(f"{path}: pickles the registered encoding {state!r} by name; use kind tiktoken instead")
    if not isinstance(state, dict) or set(state) != {"name", "pat_str", "mergeable_ranks", "special_tokens"}:
        raise ValueError(f"{path}: not a pickled tiktoken Encoding")
    ranks, specials = state["mergeable_ranks"], state["special_tokens"]
    if not (isinstance(state["name"], str) and isinstance(state["pat_str"], str)):
        raise ValueError(f"{path}: name and pat_str must be strings")
    if not (isinstance(ranks, dict) and all(type(k) is bytes and type(v) is int for k, v in ranks.items())):
        raise ValueError(f"{path}: mergeable_ranks must map bytes to int")
    if not (isinstance(specials, dict) and all(type(k) is str and type(v) is int for k, v in specials.items())):
        raise ValueError(f"{path}: special_tokens must map str to int")
    return state


class TiktokenPickle:
    def __init__(self, state: dict[str, Any], provenance: dict[str, Any]):
        import tiktoken

        self._enc = tiktoken.Encoding(
            state["name"],
            pat_str=state["pat_str"],
            mergeable_ranks=state["mergeable_ranks"],
            special_tokens=state["special_tokens"],
        )
        self.vocab_size = self._enc.n_vocab
        self.provenance = provenance

    def special_tokens(self) -> list[str]:
        return sorted(self._enc.special_tokens_set)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)  # special-token strings are ordinary text here

    def decode(self, ids: Sequence[int]) -> str:
        return self._enc.decode(list(ids))


def load(**source: Any) -> TiktokenPickle:
    """`source` is fetch_file's keys: path, url (with sha256) or repo + filename + revision + sha256."""
    path, provenance = fetch_file(**source)
    return TiktokenPickle(read_encoding_state(path), provenance)

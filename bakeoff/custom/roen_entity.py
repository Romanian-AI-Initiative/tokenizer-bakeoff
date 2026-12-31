"""Kamvia's roen clitic-unit tokenizers (roen-ent-*): Romanian clitic clusters (s-a, într-o, n-am)
become single units before tokenizing and are restored after decoding, losslessly.

The code that does this is Kamvia's roen_tokenizer/clitics.py (MIT, https://github.com/Kamvia/roen).
It is downloaded from the pinned commit and checked against its sha256 before it is imported, so
what runs is exactly the reviewed file; it uses only the standard library and `tokenizers`.

Registry entry:

    - name: roen-ent-64k
      kind: custom
      entrypoint: bakeoff.custom.roen_entity:load
      options:
        commit: <40-character roen commit>
        model: roen-ent-64k
        sha256: {clitics.py: ..., tokenizer.json: ..., entities.json: ...}

encode raises clitics.UnsafeInputError on text containing private-use characters (U+E000,
U+E001, U+F0000-U+FFFFD): Kamvia's guard against text that would forge a unit.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from bakeoff.adapters import fetch_file

RAW = "https://raw.githubusercontent.com/Kamvia/roen/{commit}/{path}"


def _import_pinned(path: Path, digest: str) -> ModuleType:
    """Import a file fetched and hash-checked by fetch_file, under a name unique to its hash."""
    name = f"_roen_clitics_{digest[:16]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses needs the module registered while it executes
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


class RoenEntityTokenizer:
    def __init__(self, entity_tokenizer: Any, provenance: dict[str, Any]):
        self._ent = entity_tokenizer
        self.vocab_size = entity_tokenizer.tok.get_vocab_size(with_added_tokens=True)
        self.provenance = provenance
        if entity_tokenizer.inv.codepoints:
            # Units are ordinary tokens here, so literal "<|im_start|>" in a document can be text.
            # (With special-token units this would break the units themselves, so it stays off.)
            entity_tokenizer.tok.encode_special_tokens = True
        entity_tokenizer.tok.no_truncation()

    def special_tokens(self) -> list[str]:
        return sorted(t.content for t in self._ent.tok.get_added_tokens_decoder().values())

    def encode(self, text: str) -> list[int]:
        return self._ent.encode(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self._ent.decode(list(ids))


def load(commit: str, model: str, sha256: Mapping[str, str]) -> RoenEntityTokenizer:
    from tokenizers import Tokenizer

    paths = {
        "clitics.py": "roen_tokenizer/clitics.py",
        "tokenizer.json": f"models/{model}/tokenizer.json",
        "entities.json": f"models/{model}/entities.json",
    }
    if missing := sorted(set(paths) - set(sha256)):
        raise ValueError(f"roen_entity: sha256 needed for {missing}")
    # Every file is checked against its pinned sha256 by fetch_file before anything is imported.
    local = {}
    for name, path in paths.items():
        local[name], _ = fetch_file(url=RAW.format(commit=commit, path=path), sha256=sha256[name])
    clitics = _import_pinned(local["clitics.py"], sha256["clitics.py"])
    entity_tokenizer = clitics.EntityTokenizer(
        Tokenizer.from_file(str(local["tokenizer.json"])), clitics.Inventory.load(local["entities.json"])
    )
    provenance = {
        "source": RAW.format(commit=commit, path=f"models/{model}"),
        "revision": commit,
        "files": {name: sha256[name] for name in paths},
    }
    return RoenEntityTokenizer(entity_tokenizer, provenance)

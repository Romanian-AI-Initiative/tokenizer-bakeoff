"""George Deac's RAI SuperBPE tokenizers (rai-superbpe-*): a byte-level BPE plus cross-word merges.

Each variant is two files. Stage 1 (stage1.json) is an ordinary `tokenizers` byte-level BPE whose
normalizer does NFC and the cedilla mapping. Stage 2 (rules.tsv) merges neighbouring stage-1
tokens, across spaces too ("de" + " la" -> "de la"): line k is the rule that makes id
cutoff + k from two earlier ids, followed by training counts. Rules apply in rank order over the
whole stage-1 sequence, which is BPE with stage-1 ids as the alphabet.

This module re-implements the portable path of SuperBPE in src/rai_superbpe/runtime.py
(Apache-2.0, https://github.com/GeorgeDeac/RAI-superBPE-tokenizer): every stage-1 id becomes one
private-use character, and a plain `tokenizers` BPE model over those characters applies the
rules. No code from that repository runs here. tests/test_custom_rai_superbpe.py checks the
mechanics against plain ranked-pair BPE. On pax's held-out documents (our wiki, books and legal,
normalised) all 12 variants give exactly the token counts the repository publishes in
reports/public.json.

Ids are in training ("fit") order. The Hub release can renumber them (fit_to_aligned.json); a
permutation changes no count, so it is not applied.

Registry entry:

    - name: rai-superbpe-ro65-dh-b
      kind: custom
      entrypoint: bakeoff.custom.rai_superbpe:load
      options:
        repo: XooR/RAI-superBPE-tokenizer
        revision: <40-character commit>
        subfolder: variants/<name>     # omit for the repo root (the default variant)
        sha256: {stage1.json: ..., rules.tsv: ..., manifest.json: ...}
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bakeoff.adapters import fetch_file

FILES = ("stage1.json", "rules.tsv", "manifest.json")
SPECIALS = 128  # ids below this are stage-1 control tokens; no rule may use them
_PUA = 0xF0000  # stage-1 id i is the character chr(_PUA + i) in stage 2


def read_rules(path: Path, cutoff: int, min_documents: int = 0) -> list[tuple[int, int]]:
    """The (left, right) ids of every stage-2 rule; rule k makes id cutoff + k."""
    rules = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path.name}: line {k + 1}: expected 5 integers")
        a, b, count, docs, applied = map(int, fields)
        new = cutoff + k
        if not (SPECIALS <= a < new and SPECIALS <= b < new):
            raise ValueError(f"{path.name}: line {k + 1}: rule for id {new} uses id {a} or {b}")
        if not min_documents <= docs <= applied <= count:
            raise ValueError(f"{path.name}: line {k + 1}: inconsistent counts")
        rules.append((a, b))
    return rules


class SuperBPE:
    """Stage 1 on text, then stage 2 on the stage-1 ids. Counting rules as in bakeoff.adapters."""

    def __init__(self, stage1: Path, rules: Path, manifest: Mapping[str, Any], provenance: dict[str, Any]):
        from tokenizers import Tokenizer, models

        self._base = Tokenizer.from_file(str(stage1))
        self._base.encode_special_tokens = True  # literal "<|im_start|>" in a document is text
        self._base.no_truncation()
        n = self._base.get_vocab_size(with_added_tokens=True)
        if n != manifest["cutoff"] or not SPECIALS < n <= 0x110000 - _PUA:
            raise ValueError(f"stage 1 has {n} ids, the manifest says {manifest['cutoff']}")
        pairs = read_rules(rules, n, int(manifest.get("min_documents", 0)))
        self.vocab_size = n + len(pairs)
        if self.vocab_size != manifest["vocab"]:
            raise ValueError(f"{self.vocab_size} ids in all, the manifest says {manifest['vocab']}")
        symbols = [chr(_PUA + i) for i in range(n)]
        merges = []
        for a, b in pairs:
            merges.append((symbols[a], symbols[b]))
            symbols.append(symbols[a] + symbols[b])
        if len(set(symbols)) != len(symbols):
            raise ValueError("two stage-2 rules make the same token")
        self._stage2 = Tokenizer(
            models.BPE(vocab={s: i for i, s in enumerate(symbols)}, merges=merges, cache_capacity=0)
        )
        self._parts = [[ord(c) - _PUA for c in s] for s in symbols]
        self.provenance = provenance

    def encode(self, text: str) -> list[int]:
        first = self._base.encode(text, add_special_tokens=False).ids
        if not first:
            return []
        return self._stage2.encode("".join(chr(_PUA + i) for i in first), add_special_tokens=False).ids

    def special_tokens(self) -> list[str]:
        return sorted(t.content for t in self._base.get_added_tokens_decoder().values())

    def stage1_ids(self, ids: Sequence[int]) -> list[int]:
        out = []
        for i in ids:
            out.extend(self._parts[i])
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return self._base.decode(self.stage1_ids(ids), skip_special_tokens=False)


def load(repo: str, revision: str, sha256: Mapping[str, str], subfolder: str | None = None) -> SuperBPE:
    if missing := sorted(set(FILES) - set(sha256)):
        raise ValueError(f"rai_superbpe: sha256 needed for {missing}")
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    local, rev = {}, revision
    for name in FILES:
        local[name], prov = fetch_file(repo=repo, filename=prefix + name, revision=revision, sha256=sha256[name])
        rev = prov["revision"] or rev
    manifest = json.loads(local["manifest.json"].read_text(encoding="utf-8"))
    for name, key in (("stage1.json", "stage1_sha256"), ("rules.tsv", "rules_sha256")):
        if manifest.get(key) not in (None, sha256[name]):
            raise ValueError(f"rai_superbpe: {prefix}manifest.json lists another {name}")
    provenance = {"source": f"{repo}/{prefix}".rstrip("/"), "revision": rev, "files": dict(sha256)}
    return SuperBPE(local["stage1.json"], local["rules.tsv"], manifest, provenance)

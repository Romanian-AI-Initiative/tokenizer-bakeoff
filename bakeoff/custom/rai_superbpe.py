"""George Deac's RAI SuperBPE tokenizers (rai-superbpe-*): a byte-level BPE plus cross-word merges.

Stage 1 (stage1.json) is a `tokenizers` byte-level BPE whose normalizer does NFC
and the cedilla mapping. Stage 2 (rules.tsv) merges neighbouring stage-1
tokens, across spaces too ("de" + " la" -> "de la"): line k is the rule that makes id
cutoff + k from two earlier ids, followed by training counts. Rules apply in rank order over the
whole stage-1 sequence, which is BPE with stage-1 ids as the alphabet. The manifest can add
UTF-8 completion merges (SuperBPE B Unicode) or two-for-two replacements after merging
(SuperBPE B Reuse). SuperBPE B Unicode + regional stores all 18,304 merges in rules.tsv.
Its nested source coverage describes the earlier fit and must not be applied a second time.

This module re-implements the portable path of SuperBPE in src/rai_superbpe/runtime.py
(Apache-2.0, https://github.com/GeorgeDeac/RAI-superBPE-tokenizer): every stage-1 id becomes one
private-use character, and a plain `tokenizers` BPE model over those characters applies the
rules. No code from that repository runs here. tests/test_custom_rai_superbpe.py checks the
mechanics against plain ranked-pair BPE. On pax's held-out documents (our wiki, books and legal,
normalised) the original 12 fits give exactly the token counts the repository publishes in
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
        subfolder: variants/<name>     # omit for the repo root at the pinned revision
        sha256: {stage1.json: ..., rules.tsv: ..., manifest.json: ...}
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import groupby, pairwise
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


def _stage1_bytes(vocab: Mapping[str, int]) -> dict[int, bytes]:
    """Invert ByteLevel before decoding UTF-8. Individual tokens may split a character."""
    from tokenizers.pre_tokenizers import ByteLevel

    # ByteLevel keeps printable bytes and assigns the rest consecutive characters from U+0100.
    alphabet = set(ByteLevel.alphabet())
    byte = {chr(i): i for i in range(256) if chr(i) in alphabet}
    hidden = [i for i in range(256) if chr(i) not in alphabet]
    byte.update({chr(256 + j): i for j, i in enumerate(hidden)})
    try:
        return {i: s.encode() if i < SPECIALS else bytes(byte[c] for c in s) for s, i in vocab.items()}
    except KeyError as exc:
        raise ValueError(f"character outside the ByteLevel alphabet: {exc}") from None


def _complete(piece: bytes) -> bool:
    try:
        piece.decode()
    except UnicodeDecodeError:
        return False
    return True


def _coverage(
    profile: Mapping[str, Any], pieces: Mapping[int, bytes], merges: list[tuple[int, int]]
) -> dict[tuple[int, int], tuple[int, int]]:
    """Append Unicode rules in manifest order or return the post-merge Reuse table."""
    if not isinstance(profile, Mapping) or profile.get("mode") not in ("unicode", "reuse"):
        raise ValueError("invalid coverage mode")
    rows = profile.get("pairs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected non-empty coverage pairs")
    reuse = profile["mode"] == "reuse"
    seen = set()
    repairs = {}
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != (4 if reuse else 2)
            or any(type(i) is not int or not SPECIALS <= i < len(pieces) for i in row)
        ):
            raise ValueError("invalid coverage rule")
        a, b = row[:2]
        left, right = pieces[a], pieces[b]
        joined = left + right
        if (a, b) in seen or _complete(left) or _complete(right) or not _complete(joined) or b"\xef\xbf\xbd" in joined:
            raise ValueError("expected a unique pair of UTF-8 fragments completing valid text")
        seen.add((a, b))
        if reuse:
            x, y = row[2:]
            if not _complete(pieces[x]) or not _complete(pieces[y]) or pieces[x] + pieces[y] != joined:
                raise ValueError("invalid UTF-8 coverage replacement")
            repairs[a, b] = (x, y)
        else:
            merges.append((a, b))
    return repairs


class SuperBPE:
    """Stage 1 on text, then stage 2 on the stage-1 ids. Counting rules as in bakeoff.adapters."""

    def __init__(self, stage1: Path, rules: Path, manifest: Mapping[str, Any], provenance: dict[str, Any]):
        from tokenizers import Tokenizer, decoders, models

        self._base = Tokenizer.from_file(str(stage1))
        self._base.encode_special_tokens = True  # literal "<|im_start|>" in a document is text
        self._base.no_truncation()
        if not isinstance(self._base.decoder, decoders.ByteLevel):
            raise ValueError("expected a ByteLevel decoder")
        n = self._base.get_vocab_size(with_added_tokens=True)
        if n != manifest["cutoff"] or not SPECIALS < n <= 0x110000 - _PUA:
            raise ValueError(f"stage 1 has {n} ids, the manifest says {manifest['cutoff']}")
        pairs = read_rules(rules, n, int(manifest.get("min_documents", 0)))
        self._pieces = _stage1_bytes(self._base.get_vocab())
        if len(self._pieces) != n or max(self._pieces) >= n:
            raise ValueError("expected contiguous stage-1 ids starting at zero")
        self._repairs = {}
        if (profile := manifest.get("coverage")) is not None:
            self._repairs = _coverage(profile, self._pieces, pairs)
            if manifest.get("rules") != len(pairs):
                raise ValueError("coverage rule count differs from the manifest")
        self._reused = set(self._repairs.values())
        if self._repairs:
            self._literal = Tokenizer.from_file(str(stage1))
            self._literal.encode_special_tokens = True
            self._literal.no_truncation()
            self._literal.normalizer = None
        self.vocab_size = n + len(pairs)
        if self.vocab_size != manifest["vocab"]:
            raise ValueError(f"{self.vocab_size} ids in all, the manifest says {manifest['vocab']}")
        symbols = [chr(_PUA + i) for i in range(n)]
        merges = []
        for i, (a, b) in enumerate(pairs, n):
            merges.append((symbols[a], symbols[b]))
            symbols.append(symbols[a] + symbols[b])
            self._pieces[i] = self._pieces[a] + self._pieces[b]
        if len(set(self._pieces.values())) != self.vocab_size:
            raise ValueError("a stage-2 rule makes the same token as an earlier id")
        self._stage2 = Tokenizer(
            models.BPE(vocab={s: i for i, s in enumerate(symbols)}, merges=merges, cache_capacity=0)
        )
        self._parts = [[ord(c) - _PUA for c in s] for s in symbols]
        self.provenance = provenance

    def encode(self, text: str) -> list[int]:
        first = self._base.encode(text, add_special_tokens=False).ids
        if not first:
            return []
        ids = self._stage2.encode("".join(chr(_PUA + i) for i in first), add_special_tokens=False).ids
        if self._repairs:
            for i in range(len(ids) - 1):
                if replacement := self._repairs.get((ids[i], ids[i + 1])):
                    ids[i], ids[i + 1] = replacement
        return ids

    def special_tokens(self) -> list[str]:
        return sorted(t.content for t in self._base.get_added_tokens_decoder().values())

    def stage1_ids(self, ids: Sequence[int]) -> list[int]:
        # Reuse moves a byte boundary. Recover the original segmentation from complete text
        # between controls, without normalising again. For partial text keep the fragments.
        if any(i not in self._pieces for i in ids):
            raise ValueError("invalid token id")
        if self._reused and not self._reused.isdisjoint(pairwise(ids)):
            restored = []
            try:
                for control, group in groupby(ids, key=lambda i: i < SPECIALS):
                    if control:
                        restored.extend(group)
                    else:
                        text = b"".join(self._pieces[i] for i in group).decode()
                        restored.extend(self._literal.encode(text, add_special_tokens=False).ids)
                return restored
            except UnicodeDecodeError:
                pass
        return [part for i in ids for part in self._parts[i]]

    def decode(self, ids: Sequence[int]) -> str:
        try:
            return b"".join(self._pieces[i] for i in ids).decode(errors="replace")
        except KeyError as exc:
            raise ValueError(f"invalid token id {exc.args[0]}") from None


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

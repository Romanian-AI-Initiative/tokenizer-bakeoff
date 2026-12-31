"""What one tokenizer does to the test corpus, counted per document: the data bakeoff.run stores.

Everything here is a count. Ratios, averages over domains, intervals and comparisons between
tokenizers are bakeoff.report's job, so the report can be rebuilt from the committed counts
without running any tokenizer again.

Per document and text variant (bakeoff.variants): tokens, and whether decode(encode(x)) == x.
On the normalised text also: tokens of the first CAP characters (the length-capped view), tokens
that do not decode to whole characters (byte fallback) or are unknown ([UNK]), and the Romanian
diacritics that survive the round trip. On the original text: byte fallback and a round trip
that ignores ş versus ș.

Over the corpus vocabulary (every distinct word of the normalised text, SHARED rule): tokens per
word on its own, written after a space as it appears in running text; whether the ş-spelling of
a word with ș/ț gets the same tokens. Numbers likewise, plus the synthetic formats of
bakeoff.probes. And: which ids the normalised corpus uses (vocabulary utilisation, Rényi
efficiency) and the tokenizer's special tokens.

`profile` holds the tokenizer-independent counts (characters, bytes and words per document).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from bakeoff import probes as _probes
from bakeoff import variants, words
from bakeoff.normalize import normalize, to_cedilla

METRICS_VERSION = 1  # bump whenever a change below alters what is counted: it invalidates every cache
CAP = 20_000  # the length-capped view counts the first CAP characters of each document
RENYI_ALPHA = 2.5  # Zouhar et al. (2023)
CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
LIBRARIES = ("tokenizers", "transformers", "sentencepiece", "tiktoken")

# Special tokens by purpose: what the "special tokens" column of the report shows.
SPECIAL_KINDS = {
    "chat": re.compile(
        r"im_start|im_end|start_of_turn|end_of_turn|start_header_id|eot_id|\[INST\]|<\|(user|assistant|system)"
        r"|assistant_start|user_start",
        re.IGNORECASE,
    ),
    "tools": re.compile(r"tool|function|python_tag|python_start", re.IGNORECASE),
    "fim": re.compile(r"fim", re.IGNORECASE),
}


@dataclass(frozen=True)
class Doc:
    id: str
    domain: str
    text: str  # as the source has it: the `original` variant


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_key(manifest: Path = CORPUS_DIR / "manifest.jsonl") -> str:
    """The corpus version: the SHA-256 of the committed manifest."""
    return _sha256(manifest.read_bytes())


def load_docs(corpus_dir: Path = CORPUS_DIR) -> list[Doc]:
    """The corpus documents in manifest order, each checked against its manifest hash."""
    rows = [json.loads(line) for line in (corpus_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    texts: dict[str, str] = {}
    for domain in sorted({r["domain"] for r in rows}):
        path = corpus_dir / "data" / f"{domain}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: build the corpus text first (make corpus)")
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            texts[r["id"]] = r["text"]
    docs = []
    for r in rows:
        if r["id"] not in texts:
            raise ValueError(f"{r['id']} is in the manifest but not in corpus/data: rebuild the corpus (make corpus)")
        text = texts[r["id"]]
        if _sha256(text.encode("utf-8")) != r["sha256"]:
            raise ValueError(f"{r['id']}: text differs from the manifest hash: rebuild the corpus (make corpus)")
        docs.append(Doc(r["id"], r["domain"], text))
    return docs


# --- Tokenizer-independent counts ------------------------------------------------------------------


@dataclass
class Lexicon:
    """Distinct words and numbers of the normalised corpus, with their occurrences per domain."""

    domains: list[str]
    words: list[str]
    word_counts: dict[str, list[int]]  # domain -> occurrences, aligned with `words`
    numbers: list[str]
    number_counts: dict[str, list[int]]


def lexicon(docs: Sequence[Doc]) -> Lexicon:
    domains = sorted({d.domain for d in docs})
    per_w = {d: words.word_counts(normalize(x.text) for x in docs if x.domain == d) for d in domains}
    per_n = {d: words.number_counts(normalize(x.text) for x in docs if x.domain == d) for d in domains}
    all_w = sorted(set().union(*per_w.values()))
    all_n = sorted(set().union(*per_n.values()))
    return Lexicon(
        domains,
        all_w,
        {d: [per_w[d][w] for w in all_w] for d in domains},
        all_n,
        {d: [per_n[d][n] for n in all_n] for d in domains},
    )


def profile(docs: Sequence[Doc], cap: int = CAP) -> dict[str, Any]:
    """Characters, bytes and words of every document, per variant: the report's denominators."""
    out: dict[str, Any] = {
        "ids": [d.id for d in docs],
        "domains": [d.domain for d in docs],
        "cap": cap,
        "chars": {},
        "bytes": {},
    }
    for v in variants.NAMES:
        texts = [variants.make(d.text, v) for d in docs]
        out["chars"][v] = [len(t) for t in texts]
        out["bytes"][v] = [len(t.encode("utf-8")) for t in texts]
        if v == "normalised":
            out["words"] = {rule: [words.count_words(t, rule) for t in texts] for rule in words.RULES}
            out["diacritics"] = [words.diacritic_count(t) for t in texts]
            capped = [words.cap_text(t, cap) for t in texts]
            out["capped"] = {
                "chars": [len(t) for t in capped],
                "bytes": [len(t.encode("utf-8")) for t in capped],
                "words": [words.count_words(t) for t in capped],
            }
    return out


def versions() -> dict[str, str]:
    """Library and Unicode versions that can change a count; part of every cache key."""
    out = {"python": platform.python_version(), "unicode": unicodedata.unidata_version}
    for lib in LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "absent"
    return out


# Registry keys that describe a tokenizer rather than say how to load it: editing them recounts nothing.
_DESCRIPTIVE = frozenset({"status", "group", "licence", "vocab_size", "homepage", "notes"})


def cache_key(spec: dict[str, Any], corpus: str, part: str = "corpus") -> str:
    """Identifies a measurement: how the entry loads (pinned sources), corpus, code and libraries."""
    load = {k: v for k, v in spec.items() if k not in _DESCRIPTIVE}
    blob = {"spec": load, "corpus": corpus, "metrics": METRICS_VERSION, "cap": CAP, "part": part, **versions()}
    return _sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode("utf-8"))


# --- One tokenizer ---------------------------------------------------------------------------------


class _Flags:
    """Per-id flags, decoded once: 1 = not whole characters (byte fallback), 2 = unknown token."""

    def __init__(self, tok: Any):
        self._tok = tok
        self._unk = frozenset(getattr(tok, "unk_ids", ()))
        self._cache: dict[int, int] = {}

    def __call__(self, i: int) -> int:
        f = self._cache.get(i)
        if f is None:
            f = 2 if i in self._unk else int("\ufffd" in self._tok.decode([i]))
            self._cache[i] = f
        return f

    def count(self, ids: Sequence[int]) -> tuple[int, int]:
        partial = unk = 0
        for i, n in Counter(ids).items():
            f = self(i)
            partial += n * (f == 1)
            unk += n * (f == 2)
        return partial, unk


def _sparse(values: Sequence[int]) -> dict[str, int]:
    """Non-zero entries as {document index: value}; most tokenizers have none."""
    return {str(i): v for i, v in enumerate(values) if v}


def _word_pieces(tok: Any, items: Sequence[str]) -> list[list[int]]:
    return [tok.encode(" " + w) for w in items]


def renyi_efficiency(counts: Sequence[int], vocab_size: int, alpha: float = RENYI_ALPHA) -> float:
    """Rényi entropy of the unigram token distribution over log(vocab size) (Zouhar et al., 2023)."""
    total = sum(counts)
    if not total or vocab_size < 2:
        return 0.0
    h = math.log(sum((c / total) ** alpha for c in counts)) / (1 - alpha)
    return h / math.log(vocab_size)


def special_tokens(tok: Any) -> dict[str, Any]:
    fn = getattr(tok, "special_tokens", None)
    found = sorted(fn()) if callable(fn) else []
    out: dict[str, Any] = {"count": len(found)}
    for kind, rx in SPECIAL_KINDS.items():
        hits = [t for t in found if rx.search(t)]
        out[kind] = hits[:8]
    return out


def measure(tok: Any, docs: Sequence[Doc], lex: Lexicon, cap: int = CAP) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every count for one tokenizer: (counts, timing). Counts are deterministic; timing is not."""
    flags = _Flags(tok)
    tokens: dict[str, list[int]] = {v: [] for v in variants.NAMES}
    failures: dict[str, list[int]] = {v: [] for v in variants.NAMES}
    loose: list[int] = []
    capped: list[int] = []
    partial: dict[str, list[int]] = {"normalised": [], "original": []}
    unk: dict[str, list[int]] = {"normalised": [], "original": []}
    dia_out: list[int] = []
    used: Counter[int] = Counter()
    seconds = 0.0
    for i, doc in enumerate(docs):
        for v in variants.NAMES:
            text = variants.make(doc.text, v)
            t0 = time.perf_counter()
            ids = tok.encode(text)
            if v == "normalised":
                seconds += time.perf_counter() - t0
            tokens[v].append(len(ids))
            back = tok.decode(ids)
            if back != text:
                failures[v].append(i)
            if v == "original" and normalize(back) != normalize(text):
                loose.append(i)
            if v in partial:
                p, u = flags.count(ids)
                partial[v].append(p)
                unk[v].append(u)
            if v == "normalised":
                used.update(ids)
                dia_out.append(words.diacritic_count(back))
                head = words.cap_text(text, cap)
                capped.append(len(ids) if head is text else len(tok.encode(head)))

    # Words and numbers of the corpus vocabulary, each on its own after a space.
    pieces = [len(p) for p in _word_pieces(tok, lex.words)]
    st = [j for j, w in enumerate(lex.words) if words.has_comma_st(w)]
    comma = _word_pieces(tok, [lex.words[j] for j in st])
    cedil = _word_pieces(tok, [to_cedilla(lex.words[j]) for j in st])
    same = [a == b for a, b in zip(comma, cedil, strict=True)]
    num_pieces = [len(p) for p in _word_pieces(tok, lex.numbers)]
    by_domain = {}
    for d in lex.domains:
        wc, nc = lex.word_counts[d], lex.number_counts[d]
        by_domain[d] = {
            "words": sum(wc),
            "single": sum(c for c, n in zip(wc, pieces, strict=True) if n == 1),
            "three_plus": sum(c for c, n in zip(wc, pieces, strict=True) if n >= 3),
            "cedilla_words": sum(wc[j] for j in st),
            "cedilla_same": sum(wc[j] for j, s in zip(st, same, strict=True) if s),
            "numbers": sum(nc),
            "number_tokens": sum(c * n for c, n in zip(nc, num_pieces, strict=True)),
        }

    probe_out = {}
    for fmt, items in _probes.probes().items():
        patterns = []
        n_tokens = 0
        for s in items:
            ids = tok.encode(" " + s)
            n_tokens += len(ids)
            patterns.append("+".join(str(len(tok.decode([i]))) for i in ids))
        modal, n_modal = Counter(patterns).most_common(1)[0]
        probe_out[fmt] = {"n": len(items), "tokens": n_tokens, "modal": n_modal, "pattern": modal}

    counts = {
        "format": 1,
        "metrics_version": METRICS_VERSION,
        "vocab_size": tok.vocab_size,
        "provenance": getattr(tok, "provenance", {}),
        "versions": versions(),
        "cap": cap,
        "docs": len(docs),
        "tokens": tokens,
        "tokens_capped": capped,
        "roundtrip_failures": failures,
        "roundtrip_loose_failures": loose,
        "partial_tokens": {v: _sparse(x) for v, x in partial.items()},
        "unk_tokens": {v: _sparse(x) for v, x in unk.items()},
        "diacritics_out": dia_out,
        "vocab_use": {
            "tokens": sum(used.values()),
            "used": len(used),
            "used_10": sum(1 for c in used.values() if c >= 10),
            "renyi": round(renyi_efficiency(list(used.values()), tok.vocab_size), 6),
        },
        "lexicon": by_domain,
        "probes": probe_out,
        "special_tokens": special_tokens(tok),
    }
    normalised_bytes = sum(len(variants.make(d.text, "normalised").encode("utf-8")) for d in docs)
    timing = {
        "seconds": round(seconds, 3),
        "bytes": normalised_bytes,
        "mb_per_s": round(normalised_bytes / seconds / 1e6, 3) if seconds else None,
        "machine": f"{platform.system()} {platform.machine()}, {platform.processor() or 'cpu'}",
        "python": sys.version.split()[0],
    }
    return counts, timing


def measure_flores(tok: Any, pairs: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """Tokens of every FLORES sentence pair (id, Romanian, English); Romanian normalised."""
    return {
        "metrics_version": METRICS_VERSION,
        "ids": [p[0] for p in pairs],
        "ro": [len(tok.encode(normalize(p[1]))) for p in pairs],
        "en": [len(tok.encode(p[2])) for p in pairs],
    }

"""Build the report from the stored counts (`make report`; `make results` counts first).

    python -m bakeoff.report                 # results/ -> results/summary.md and the rest
    python -m bakeoff.report --results DIR   # a trial run elsewhere

Writes:

    results/summary.md               the leaderboard and the comparison tables
    results/metrics.json             every derived number, with its interval, for other tools
    results/fertility-vs-vocab.svg   tokens per word against vocabulary size
    results/<name>/README.md         one page per tokenizer: everything measured, and its provenance

Reads only results/ and tokenizers.yaml: no tokenizer and no corpus text. Anyone can rebuild the
report from the committed counts, and the same counts give the same bytes (nothing reads the clock).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bakeoff import chart, probes, variants, words
from bakeoff.bootstrap import REPLICATES, SEED, Bootstrap, Estimate, Ratio
from bakeoff.metrics import CAP, RENYI_ALPHA
from bakeoff.registry import DEFAULT_PATH, Registry, load_registry
from bakeoff.run import RESULTS, load_gz

LOSSY = 0.95  # a tokenizer that gives back fewer documents than this (up to NFC and ş/ș) is marked †
HIDDEN = (768, 1536, 2048, 3072)
CONTEXTS = (1024, 2048, 8192)
SAME_VOCAB = 0.08  # vocabulary sizes within 8% of a nominal size are compared with each other
NOMINAL = (32_768, 50_000, 64_000, 80_000, 96_000, 128_000, 150_000, 200_000, 256_000)
EXAMPLES = {  # one instance of each probe format, to show a tokenizer's most common split on
    "integer": "48213",
    "year": "2031",
    "thousands": "1.570.004",
    "decimal": "1.570,04",
    "date_slash": "03/09/2031",
    "date_dot": "03.09.2031",
    "time": "10:30",
    "percent": "12,5%",
    "money": "1.570,04 lei",
}
RULE_TEXT = {
    "shared": "letters, hyphen-joined forms as one (și-a), numbers as words (1.570,04)",
    "spaces": "anything between whitespace, punctuation included (`\\S+`)",
    "w": "letters, digits and _; hyphens and number punctuation split (`\\w+`)",
    "letters": "runs of letters only; numbers are not words",
}
VARIANT_TEXT = {
    "original": "as the sources have it (cedillas and non-NFC forms included)",
    "normalised": "NFC, ş/ţ → ș/ț: what every other number uses",
    "cedilla": "ș/ț written ş/ţ, as much older Romanian text is",
    "stripped": "without diacritics (ă â î ș ț → a a i s t)",
    "upper": "ALL CAPS",
    "title": "Title Case: first letter of every word",
}
NAN = float("nan")


# --- Loading ---------------------------------------------------------------------------------------


@dataclass
class Corpus:
    profile: dict[str, Any]
    bs: Bootstrap
    n: int
    domains: list[str]
    docs: Counter[str]
    sums: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_profile(cls, profile: dict[str, Any], replicates: int) -> Corpus:
        bs = Bootstrap(profile["domains"], replicates=replicates)
        c = cls(profile, bs, len(profile["ids"]), bs.domains, Counter(profile["domains"]))
        c.sums = {
            "chars": bs.sums(profile["chars"]["normalised"]),
            "bytes": bs.sums(profile["bytes"]["normalised"]),
            "capped_chars": bs.sums(profile["capped"]["chars"]),
            "capped_words": bs.sums(profile["capped"]["words"]),
            "diacritics": bs.sums(profile["diacritics"]),
            **{f"words_{r}": bs.sums(profile["words"][r]) for r in words.RULES},
        }
        return c


@dataclass
class Row:
    name: str
    entry: dict[str, Any]
    counts: dict[str, Any]
    flores: dict[str, Any] | None
    speed: dict[str, Any] | None
    m: dict[str, Any] = field(default_factory=dict)

    @property
    def lossy(self) -> bool:
        return self.m["lossless"].micro.value < LOSSY


def load(results: Path, reg: Registry) -> tuple[dict[str, Any], list[Row], list[str]]:
    """The corpus profile, the tokenizers with current counts, and warnings for the rest."""
    profile = load_gz(results / "corpus.json.gz")
    rows, warnings = [], []
    for e in reg.tokenizers:
        name = e["name"]
        path = results / name / "counts.json.gz"
        if not path.is_file():
            continue
        c = load_gz(path)
        if c.get("corpus") != profile["corpus"] or c.get("docs") != len(profile["ids"]):
            warnings.append(f"{name}: counted on another corpus version; recount it (make results)")
            continue
        fl = results / name / "flores.json.gz"
        flores = load_gz(fl) if fl.is_file() else None
        if flores and (not profile.get("flores") or flores["ids"] != profile["flores"]["ids"]):
            flores = None
        sp = results / name / "speed.json"
        speed = json.loads(sp.read_text()) if sp.is_file() else None
        rows.append(Row(name, e, c, flores, speed))
    return profile, rows, warnings


# --- Derived metrics -------------------------------------------------------------------------------


def _dense(sparse: dict[str, int], n: int) -> list[int]:
    return [sparse.get(str(i), 0) for i in range(n)]


def _plain(num: dict[str, float], den: dict[str, float], domains: list[str]) -> Ratio:
    """A ratio with no interval: for counts kept per domain only (the corpus vocabulary)."""
    per = {d: Estimate(num[d] / den[d] if den[d] else NAN, NAN, NAN) for d in domains}
    vals = [e.value for e in per.values() if not math.isnan(e.value)]
    tot = sum(den.values())
    return Ratio(
        Estimate(sum(num.values()) / tot if tot else NAN, NAN, NAN),
        Estimate(sum(vals) / len(vals) if vals else NAN, NAN, NAN),
        per,
    )


def _mapping(c: dict[str, Any], n: int) -> str:
    """What the tokenizer's own normaliser does with ş versus ș, read off the round-trip failures."""
    f = c["roundtrip_failures"]
    if len(c["roundtrip_loose_failures"]) > n * (1 - LOSSY):
        return "lossy"
    norm, ced = len(f["normalised"]), len(f["cedilla"])
    if not norm and ced:
        return "→ ș"
    if norm and not ced:
        return "→ ş"
    return "kept" if not norm and not ced else "mixed"


def derive(corpus: Corpus, row: Row, baselines: dict[str, Row]) -> dict[str, Any]:
    bs, s, n, c = corpus.bs, corpus.sums, corpus.n, row.counts
    tok = bs.sums(c["tokens"]["normalised"])
    m: dict[str, Any] = {"vocab": c["vocab_size"]}
    m["chars_per_token"] = bs.ratio(s["chars"], tok)
    m["bytes_per_token"] = bs.ratio(s["bytes"], tok)
    m["fertility"] = {r: bs.ratio(tok, s[f"words_{r}"]) for r in words.RULES}
    capped = bs.sums(c["tokens_capped"])
    m["fertility_capped"] = bs.ratio(capped, s["capped_words"])
    m["chars_per_token_capped"] = bs.ratio(s["capped_chars"], capped)
    m["variants"] = {v: bs.paired(c["tokens"][v], tok) for v in variants.NAMES if v != "normalised"}
    m["exact"] = {v: bs.share([i not in set(c["roundtrip_failures"][v]) for i in range(n)]) for v in variants.NAMES}
    loose = set(c["roundtrip_loose_failures"])
    m["lossless"] = bs.share([i not in loose for i in range(n)])
    m["mapping"] = _mapping(c, n)
    m["split_chars"] = bs.ratio(_dense(c["partial_tokens"]["normalised"], n), tok)
    m["unk"] = bs.ratio(_dense(c["unk_tokens"]["normalised"], n), tok)
    tok_o = bs.sums(c["tokens"]["original"])
    m["split_chars_original"] = bs.ratio(_dense(c["partial_tokens"]["original"], n), tok_o)
    m["unk_original"] = bs.ratio(_dense(c["unk_tokens"]["original"], n), tok_o)
    m["diacritics_kept"] = bs.ratio(c["diacritics_out"], s["diacritics"])

    lx, doms = c["lexicon"], corpus.domains
    col = {k: {d: lx[d][k] for d in doms} for k in next(iter(lx.values()))}
    m["single_token_words"] = _plain(col["single"], col["words"], doms)
    m["three_plus_words"] = _plain(col["three_plus"], col["words"], doms)
    m["cedilla_same"] = _plain(col["cedilla_same"], col["cedilla_words"], doms)
    m["tokens_per_number"] = _plain(col["number_tokens"], col["numbers"], doms)
    order = [f for f in probes.FORMATS if f in c["probes"]] + sorted(set(c["probes"]) - set(probes.FORMATS))
    m["probes"] = {
        f: {"tokens": p["tokens"] / p["n"], "same_split": p["modal"] / p["n"], "pattern": p["pattern"]}
        for f, p in ((f, c["probes"][f]) for f in order)
    }
    m["probe_same_split"] = sum(p["same_split"] for p in m["probes"].values()) / len(m["probes"])

    vu, v = c["vocab_use"], c["vocab_size"]
    m["vocab_used"] = vu["used"] / v
    m["vocab_used_10"] = vu["used_10"] / v
    m["renyi"] = vu["renyi"]
    m["embedding"] = {d: v * d for d in HIDDEN}
    m["share_100m"] = v * 768 / 100e6
    m["share_1b"] = v * 2048 / 1e9
    fert = m["fertility"]["shared"]
    m["words_per_context"] = {k: k / fert.macro.value for k in CONTEXTS}
    per = {d: e.value for d, e in fert.domains.items()}
    best, worst = min(per, key=per.get), max(per, key=per.get)
    m["drift"] = {"ratio": per[worst] / per[best], "best": best, "worst": worst}
    m["special_tokens"] = c["special_tokens"]
    m["speed"] = (row.speed or {}).get("mb_per_s")
    m["vs"] = {
        b: bs.ratio(tok, base.counts["tokens"]["normalised"]).map(lambda r: 1.0 - r)
        for b, base in baselines.items()
        if b != row.name
    }
    m["flores"] = None
    if row.flores:
        fp = corpus.profile["flores"]
        fb = Bootstrap(["flores"] * len(fp["ids"]), replicates=bs.replicates)
        m["flores"] = {
            "pairs": len(fp["ids"]),
            "parity": fb.ratio(row.flores["ro"], row.flores["en"]).micro,
            "ro_chars_per_token": fb.ratio(fp["ro_chars"], row.flores["ro"]).micro,
            "en_chars_per_token": fb.ratio(fp["en_chars"], row.flores["en"]).micro,
            "ro_tokens_per_word": fb.ratio(row.flores["ro"], fp["ro_words"]).micro,
        }
    return m


def bucket(vocab: int) -> int | None:
    near = min(NOMINAL, key=lambda b: abs(math.log(vocab / b)))
    return near if abs(vocab / near - 1) <= SAME_VOCAB else None


# --- Formatting ------------------------------------------------------------------------------------


def _minus(s: str) -> str:
    return s.replace("-", "−")


def f_num(x: float, d: int = 2) -> str:
    return "—" if x is None or math.isnan(x) else _minus(f"{x:,.{d}f}")


def f_pct(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or math.isnan(x):
        return "—"
    return _minus(f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%")


def f_int(x: float) -> str:
    return f"{x:,.0f}"


def f_m(x: float) -> str:
    return f"{x / 1e6:,.1f}M"


def ci(e: Estimate, kind: str = "num", d: int = 2) -> str:
    """The estimate, then its 95% interval in small type; no interval if it has none."""
    if kind == "num":
        v, a, b = (f_num(x, d) for x in (e.value, e.lo, e.hi))
    else:
        sign = kind == "signed"
        v = f_pct(e.value, d, sign)
        a, b = (_minus(f"{x * 100:+.{d}f}" if sign else f"{x * 100:.{d}f}") for x in (e.lo, e.hi))
    if math.isnan(e.lo):
        return v
    return f"{v} <sub>[{a}, {b}]</sub>"


def share(x: float) -> str:
    if math.isnan(x):
        return "—"
    return f"{x * 100:.0f}%" if x in (0.0, 1.0) or 0.995 <= x or x <= 0.005 else f"{x * 100:.1f}%"


def licence_short(lic: str) -> str:
    return lic.split(" (")[0] + ("*" if " (" in lic else "")


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else ":---:" if a == "c" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def split_text(fmt: str, pattern: str) -> str:
    """A tokenizer's most common split of a probe format, shown on the format's example."""
    ex = EXAMPLES.get(fmt, "")
    lengths = [int(x) for x in pattern.split("+")]
    for text in (" " + ex, ex):
        if sum(lengths) == len(text):
            pieces, i = [], 0
            for k in lengths:
                if k:
                    pieces.append(text[i : i + k].replace(" ", "␣"))
                i += k
            return "`" + " ".join(pieces) + "`"
    return f"`{pattern}`"  # pieces that do not decode to the text: show their lengths


def swap_text(n_pairs: int, swapped: dict[str, int]) -> str:
    """'Of the 1,431 pairs of tokenizers, 1 swaps places under `spaces`, 0 under `w` and 2 under `letters`.'"""
    parts = [f"{n:,} under `{r}`" for r, n in swapped.items()]
    first = next(iter(swapped.values()))
    parts[0] = parts[0].replace(" under", " swaps places under" if first == 1 else " swap places under", 1)
    listed = ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]
    return (
        "The rules move every tokenizer's number but hardly the order. "
        f"Of the {n_pairs:,} pairs of tokenizers, {listed}."
    )


def name_cell(row: Row, link: str = "{}/README.md") -> str:
    return f"[{row.name}]({link.format(row.name)})" + (" †" if row.lossy else "")


# --- The summary -----------------------------------------------------------------------------------


def _domain_line(corpus: Corpus) -> str:
    return " · ".join(f"{d} {corpus.docs[d]:,}" for d in corpus.domains)


def _versions(rows: list[Row]) -> str:
    seen = Counter(json.dumps(r.counts["versions"], sort_keys=True) for r in rows)
    v = json.loads(seen.most_common(1)[0][0])
    text = " · ".join(f"{k} {v[k]}" for k in ("tokenizers", "transformers", "sentencepiece", "tiktoken"))
    text += f" · Python {v['python']} · Unicode {v['unicode']}"
    return text + (" (most tokenizers; see their pages)" if len(seen) > 1 else "")


def summary(corpus: Corpus, rows: list[Row], reg: Registry, warnings: list[str]) -> str:
    counted = {r.name for r in rows}
    gated = [e["name"] for e in reg.tokenizers if e["status"] == "gated" and e["name"] not in counted]
    planned = [e["name"] for e in reg.tokenizers if e["status"] == "planned"]
    missing = [e["name"] for e in reg.tokenizers if e["status"] == "ready" and e["name"] not in counted]
    base = next((b for b in reg.baselines if b in counted), None)
    has_flores = any(r.m["flores"] for r in rows)
    chars = sum(corpus.profile["chars"]["normalised"])
    by_dom = Counter()
    for d, ch in zip(corpus.profile["domains"], corpus.profile["chars"]["normalised"], strict=True):
        by_dom[d] += ch
    most = max(corpus.docs, key=corpus.docs.get)
    dense = max(corpus.docs, key=lambda d: by_dom[d] / corpus.docs[d])
    dates = sorted({r.counts["computed_at"] for r in rows})

    out = ["# Results", ""]
    out.append(
        "Phase 1 of the bake-off: what each tokenizer does to the Romanian test corpus. "
        "`make results` counts and rebuilds this page; `python -m bakeoff.report` rebuilds it from the counts "
        "alone. Every number traces to `<tokenizer>/counts.json.gz`, and each tokenizer's page has all of them "
        "with its exact source."
    )
    out.append("")
    not_counted = []
    if gated:
        not_counted.append(f"{', '.join(gated)} (gated: they need a Hugging Face token)")
    if missing:
        not_counted.append(f"{', '.join(missing)} (ready, not counted yet: make results)")
    if planned:
        not_counted.append(f"planned: {', '.join(planned)}")
    out += [
        f"- **Corpus** `{corpus.profile['corpus'][:12]}` (corpus/manifest.jsonl): {corpus.n:,} documents in "
        f"{len(corpus.domains)} domains ({_domain_line(corpus)}), {chars / 1e6:.1f} M characters.",
        f"- **Tokenizers**: {len(rows)} counted." + (f" Not counted: {'; '.join(not_counted)}." if not_counted else ""),
        "- **Text**: normalised (NFC, ş/ţ → ș/ț) unless a column says otherwise. Nothing is added: no BOS, EOS or "
        "other special tokens.",
        f"- **Averages** are macro: every domain weighs the same, because the domains differ a lot in size "
        f"({most} has {corpus.docs[most] / corpus.n:.0%} of the documents; {dense} has "
        f"{corpus.docs[dense] / corpus.n:.0%} of the documents but {by_dom[dense] / chars:.0%} of the characters). "
        "Micro averages (all text pooled) are on each tokenizer's page.",
        f"- **Intervals** are 95%, from {corpus.bs.replicates:,} bootstrap replicates of the documents, resampled "
        f"within each domain (seed {SEED}, numpy {_numpy()}). One tokenizer's interval is wide: it includes which "
        "documents happen to be in the corpus. Two tokenizers compared on the same resampled documents (paired) "
        "differ far more precisely: see [Same vocabulary size](#same-vocabulary-size).",
        f"- **Libraries**: {_versions(rows)}; metrics version {rows[0].counts['metrics_version']}; "
        f"counted {', '.join(dates)}.",
        "",
        "> **Fewer tokens is not automatically better.** These numbers measure compression and robustness. "
        "Whether a model learns Romanian better with one tokenizer than with another is what Phase 2 measures "
        "(bits per byte, loss at equal compute).",
        "",
    ]
    if warnings:
        out += ["**Left out**: " + "; ".join(warnings) + ".", ""]
    out += [
        "**Contents**: [Leaderboard](#leaderboard) · [Chart](#tokens-per-word-against-vocabulary-size) · "
        "[Same vocabulary size](#same-vocabulary-size) · [By domain](#by-domain) · [Word rules](#word-rules) · "
        "[Long documents](#long-documents) · [Robustness](#robustness) · [Numbers](#numbers) · "
        "[Vocabulary cost](#vocabulary-cost) · [Vocabulary use and features](#vocabulary-use-and-features)",
        "",
    ]

    # Leaderboard.
    hdr = ["Tokenizer", "Group", "Licence", "Vocab", "Chars/token", "Tokens/word"]
    if base:
        hdr.append(f"Fewer tokens than {base}")
    if has_flores:
        hdr.append("RO/EN")
        hdr.append("FLORES RO tokens/word")
    hdr += ["Lossless", "ş = ș", "Stripped", "Embeddings, 100M model"]
    body = []
    for r in rows:
        m = r.m
        cells = [
            name_cell(r),
            r.entry["group"],
            licence_short(r.entry["licence"]),
            f_int(m["vocab"]),
            ci(m["chars_per_token"].macro),
            ci(m["fertility"]["shared"].macro, d=3),
        ]
        if base:
            cells.append(ci(m["vs"][base].macro, "signed", 1) if base in m["vs"] else "—")
        if has_flores:
            cells.append(ci(m["flores"]["parity"], d=3) if m["flores"] else "—")
            cells.append(ci(m["flores"]["ro_tokens_per_word"], d=3) if m["flores"] else "—")
        cells += [
            share(m["lossless"].micro.value),
            share(m["cedilla_same"].macro.value),
            ci(m["variants"]["stripped"].macro, "signed", 1),
            f"{m['share_100m']:.0%}",
        ]
        body.append(cells)
    out += ["## Leaderboard", "", table(hdr, body, "lllr" + "r" * (len(hdr) - 4)), ""]
    notes = [
        "Sorted by tokens per word. "
        f"† loses text on more than {1 - LOSSY:.0%} of the documents (see [Robustness](#robustness)): its counts "
        "are for text it does not give back. * the licence has a caveat: see the tokenizer's page.",
        "**Chars/token**: characters per token. **Tokens/word**: tokens per word (fertility), every tokenizer "
        "divided by the same word count ([Word rules](#word-rules)).",
    ]
    if base:
        notes.append(
            f"**Fewer tokens than {base}**: 1 − tokens ÷ {base}'s tokens on the same text, paired; "
            "positive means fewer tokens."
        )
    if has_flores:
        notes.append(
            "**RO/EN**: tokens for the Romanian side of FLORES+ devtest ÷ tokens for the English side (1.0: "
            "Romanian costs what English does)."
        )
        notes.append("**FLORES RO tokens/word**: tokens per word on the Romanian side of FLORES+ devtest.")
    notes += [
        "**Lossless**: share of documents that `decode(encode(text))` gives back, up to NFC and ş/ș. "
        "**ş = ș**: share of word occurrences with ș/ț that get the same tokens when written ş/ţ, with no "
        "normaliser in front (with the bake-off's normaliser every tokenizer scores 100%). **Stripped**: tokens "
        "for the same text without diacritics, compared with the text with them. **Embeddings**: vocab × 768 "
        "(input and output tied) as a share of a 100M-parameter model.",
    ]
    if not base:
        notes.append(
            "The reduction against Llama 3 appears once the gated baselines are counted (they need a Hugging "
            "Face token)."
        )
    if not has_flores:
        notes.append("RO/EN parity appears once FLORES+ is fetched (`make flores`, also gated).")
    notes.append("Bits per byte comes with Phase 2.")
    out += [" ".join(notes), ""]

    # Chart.
    out += [
        "## Tokens per word against vocabulary size",
        "",
        "![Tokens per word against vocabulary size, one marker per tokenizer](fertility-vs-vocab.svg)",
        "",
        "Labelled: the tokenizer with the fewest tokens per word at each vocabulary size, and the ones that lose "
        "text (open markers). The numbers are in the leaderboard above.",
        "",
    ]

    # Same vocabulary size.
    out += [
        "## Same vocabulary size",
        "",
        f"Tokenizers within {SAME_VOCAB:.0%} of the same vocabulary size, against the one among them with the "
        "fewest tokens. The comparison is paired: both tokenize the same resampled documents, so the interval "
        "is the uncertainty of the difference itself. An interval that includes 0 means this corpus cannot tell "
        "the two apart.",
        "",
    ]
    groups: dict[int, list[Row]] = {}
    for r in rows:
        b = bucket(r.m["vocab"])
        if b:
            groups.setdefault(b, []).append(r)
    for b in sorted(groups):
        rs = groups[b]
        if len(rs) < 2:
            continue
        best = next((r for r in rs if not r.lossy), rs[0])
        tb = corpus.bs.sums(best.counts["tokens"]["normalised"])
        body = []
        for r in rs:
            diff = "—" if r is best else ci(corpus.bs.paired(r.counts["tokens"]["normalised"], tb).macro, "signed", 2)
            body.append([name_cell(r), f_int(r.m["vocab"]), f_num(r.m["fertility"]["shared"].macro.value, 3), diff])
        out += [
            f"### ≈{chart._k(b)} ({len(rs)} tokenizers)",
            "",
            table(["Tokenizer", "Vocab", "Tokens/word", f"Tokens vs {best.name}"], body),
            "",
        ]

    # By domain.
    hdr = ["Tokenizer"] + [f"{d}<br><sub>{corpus.docs[d]:,} docs</sub>" for d in corpus.domains]
    hdr += ["Macro", "Micro", "Worst ÷ best"]
    body = []
    for r in rows:
        f = r.m["fertility"]["shared"]
        body.append(
            [name_cell(r)]
            + [f_num(f.domains[d].value, 3) for d in corpus.domains]
            + [f_num(f.macro.value, 3), f_num(f.micro.value, 3), f"{r.m['drift']['ratio']:.2f}"]
        )
    out += [
        "## By domain",
        "",
        "Tokens per word in each domain. **Worst ÷ best**: the domain with the most tokens per word over the one "
        "with the fewest, for that tokenizer. Intervals for every domain are on each tokenizer's page.",
        "",
        table(hdr, body),
        "",
    ]

    # Word rules.
    wc = {r: sum(corpus.profile["words"][r]) for r in words.RULES}
    body = [
        [f"`{r}`", RULE_TEXT[r], words.AUTHORS[r], f_int(wc[r]), f_pct(wc[r] / wc["shared"] - 1, 1, True)]
        for r in words.RULES
    ]
    order = {r: [x.name for x in sorted(rows, key=lambda x: x.m["fertility"][r].macro.value)] for r in words.RULES}
    pos = {r: {nm: i for i, nm in enumerate(o)} for r, o in order.items()}
    names = order["shared"]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    swapped = {
        r: sum(1 for a, b in pairs if (pos[r][a] < pos[r][b]) != (pos["shared"][a] < pos["shared"][b]))
        for r in words.RULES
        if r != "shared"
    }
    out += [
        "## Word rules",
        "",
        "Tokens per word depends on what counts as a word. The headline uses one rule for every tokenizer; "
        "the other three are the rules of earlier RAI reports, so their numbers can be matched.",
        "",
        table(["Rule", "A word is", "Used by", "Words in the corpus", "vs shared"], body, "lllrr"),
        "",
        swap_text(len(pairs), swapped),
        "",
        table(
            ["Tokenizer", *[f"`{r}`" for r in words.RULES]],
            [[name_cell(r)] + [f_num(r.m["fertility"][k].macro.value, 3) for k in words.RULES] for r in rows],
        ),
        "",
    ]

    # Long documents.
    p = corpus.profile
    cut = sum(1 for a, b in zip(p["capped"]["chars"], p["chars"]["normalised"], strict=True) if a < b)
    kept = Counter()
    for d, a in zip(p["domains"], p["capped"]["chars"], strict=True):
        kept[d] += a
    kept_txt = ", ".join(f"{d} {kept[d] / by_dom[d]:.0%}" for d in corpus.domains)
    body = []
    for r in rows:
        whole, capd = r.m["fertility"]["shared"].macro, r.m["fertility_capped"].macro
        body.append([name_cell(r), ci(whole, d=3), ci(capd, d=3), f_pct(capd.value / whole.value - 1, 1, True)])
    out += [
        "## Long documents",
        "",
        f"The corpus keeps whole documents, so one long law or book weighs a lot within its domain. The capped "
        f"view counts only the first {CAP:,} characters of each document (cut at a space): {cut:,} documents are "
        f"cut, and the domains keep this much of their text: {kept_txt}.",
        "",
        table(["Tokenizer", "Tokens/word, whole", f"First {CAP:,} characters", "Change"], body),
        "",
    ]

    # Robustness.
    body = []
    for r in rows:
        m = r.m
        body.append(
            [
                name_cell(r),
                share(m["lossless"].micro.value),
                share(m["exact"]["original"].micro.value),
                m["mapping"],
                f_pct(m["split_chars"].macro.value, 2),
                f_pct(m["unk"].macro.value, 2),
                share(m["diacritics_kept"].micro.value),
                share(m["cedilla_same"].macro.value),
                ci(m["variants"]["stripped"].macro, "signed", 1),
                ci(m["variants"]["upper"].macro, "signed", 0),
                ci(m["variants"]["title"].macro, "signed", 1),
            ]
        )
    out += [
        "## Robustness",
        "",
        "**Lossless**: documents given back up to NFC and ş/ș. **Exact**: documents given back exactly as "
        "written, cedillas and non-NFC forms included. **ş/ș**: what the tokenizer's own normaliser does with "
        "the two spellings (→ ș or → ş: maps one to the other, so exact round trip fails for the other "
        "spelling; kept: leaves both). **Split chars**: tokens that are not whole characters (byte fallback). "
        "**[UNK]**: unknown tokens. **Diacritics kept**: ă â î ș ț in the decoded text over those in the input. "
        "**Stripped, UPPER, Title**: tokens for the text without diacritics, in capitals, in title case, "
        "against the normalised text.",
        "",
        table(
            [
                "Tokenizer",
                "Lossless",
                "Exact",
                "ş/ș",
                "Split chars",
                "[UNK]",
                "Diacritics kept",
                "ş = ș",
                "Stripped",
                "UPPER",
                "Title",
            ],
            body,
            "lrrcrrrrrrr",
        ),
        "",
    ]

    # Numbers.
    shown = ("year", "decimal", "date_slash", "percent")
    body = []
    for r in rows:
        pr = r.m["probes"]
        body.append(
            [name_cell(r), f_num(r.m["tokens_per_number"].micro.value, 2), share(r.m["probe_same_split"])]
            + [split_text(f, pr[f]["pattern"]) for f in shown]
        )
    out += [
        "## Numbers",
        "",
        "**Tokens per number**: over the numbers of the corpus, each on its own after a space. **Same split**: "
        f"share of {len(EXAMPLES)} synthetic formats × 200 numbers split the way most of their format is (a "
        "tokenizer with fixed digit rules scores 100%). The last columns show the most common split of each "
        "format, on an example; ␣ is a space. Every format is on each tokenizer's page.",
        "",
        table(
            ["Tokenizer", "Tokens per number", "Same split", *[f"`{EXAMPLES[f]}`" for f in shown]],
            body,
            "lrrllll",
        ),
        "",
    ]

    # Vocabulary cost.
    body = [
        [name_cell(r), f_int(r.m["vocab"])]
        + [f_m(r.m["embedding"][d]) for d in HIDDEN]
        + [f"{r.m['share_100m']:.0%}", f"{r.m['share_1b']:.1%}"]
        for r in sorted(rows, key=lambda r: (r.m["vocab"], r.name))
    ]
    out += [
        "## Vocabulary cost",
        "",
        "Embedding parameters, vocab × hidden size, with input and output embeddings tied (untied doubles "
        "them). The share of a 100M-parameter model assumes hidden size 768; of a 1B one, 2,048. Over 100%: the "
        "vocabulary does not fit that model. Sorted by vocabulary size.",
        "",
        table(
            ["Tokenizer", "Vocab", *[f"d = {d:,}" for d in HIDDEN], "Share of 100M", "Share of 1B"],
            body,
        ),
        "",
    ]

    # Vocabulary use and features.
    def yes(xs: list[str]) -> str:
        return "yes" if xs else "—"

    body = []
    for r in rows:
        st = r.m["special_tokens"]
        body.append(
            [
                name_cell(r),
                share(r.m["vocab_used"]),
                share(r.m["vocab_used_10"]),
                f_num(r.m["renyi"], 3),
                f_num(r.m["speed"], 1) if r.m["speed"] else "—",
                f_int(st["count"]),
                yes(st["chat"]),
                yes(st["tools"]),
                yes(st["fim"]),
                licence_short(r.entry["licence"]),
            ]
        )
    machine = next((r.speed["machine"] for r in rows if r.speed), "")
    out += [
        "## Vocabulary use and features",
        "",
        "**Used**: share of the vocabulary that appears when the corpus is tokenized; **10+**: at least ten "
        f"times. **Rényi**: Rényi efficiency, α = {RENYI_ALPHA} (Zouhar et al., 2023), how evenly the corpus uses "
        "the vocabulary, 0 to 1. **MB/s**: megabytes of normalised text encoded per second, one process, measured "
        f"while four counted in parallel on {machine or 'one machine'}: a rough guide only. **Special**: special "
        "tokens the tokenizer declares; **chat, tools, FIM**: whether any of them are for chat turns, tool calls "
        "or fill-in-the-middle.",
        "",
        table(
            ["Tokenizer", "Used", "10+", "Rényi", "MB/s", "Special", "Chat", "Tools", "FIM", "Licence"],
            body,
            "lrrrrrcccl",
        ),
        "",
    ]
    return "\n".join(out)


# --- One tokenizer's page --------------------------------------------------------------------------


def _source(e: dict[str, Any]) -> str:
    kind = e["kind"]
    if kind == "hf":
        rev = e["revision"]
        return f"[{e['source']}](https://huggingface.co/{e['source']}/tree/{rev}) at `{rev[:12]}` (transformers)"
    opts = e.get("options") or {}
    repo = e.get("repo") or opts.get("repo")
    if repo:
        rt = e.get("repo_type") or opts.get("repo_type") or "model"
        prefix = {"model": "", "dataset": "datasets/", "space": "spaces/"}[rt]
        rev = e.get("revision") or opts.get("revision")
        sub = e.get("filename") or opts.get("subfolder") or ""
        url = f"https://huggingface.co/{prefix}{repo}/tree/{rev}"
        return f"[{repo}]({url}) at `{rev[:12]}`" + (f", `{sub}`" if sub else "") + f" ({kind})"
    if e.get("url"):
        return f"<{e['url']}> ({kind})"
    if e.get("path"):
        return f"`{e['path']}` ({kind})"
    return f"`{e.get('entrypoint', '')}` ({kind})"


def page(corpus: Corpus, r: Row, base: str | None) -> str:
    m, c, e = r.m, r.counts, r.entry
    doms = corpus.domains
    prov = c.get("provenance") or {}
    files = prov.get("files") or {}
    v = c["versions"]
    out = [f"# {r.name}", "", "[← all tokenizers](../summary.md)", ""]
    info = [
        ["Group", e["group"]],
        ["Licence", e["licence"]],
        ["Vocabulary", f_int(m["vocab"])],
        ["Source", _source(e)],
    ]
    if files:
        info.append(["Files (SHA-256)", "<br>".join(f"`{k}` `{h[:16]}…`" for k, h in sorted(files.items()))])
    info.append(
        [
            "Counted",
            f"{c['computed_at']} · corpus `{c['corpus'][:12]}` · metrics v{c['metrics_version']} · "
            + " · ".join(f"{k} {v[k]}" for k in ("tokenizers", "transformers", "sentencepiece", "tiktoken"))
            + f" · Python {v['python']} · Unicode {v['unicode']}",
        ]
    )
    if e.get("notes"):
        info.append(["Notes", " ".join(str(e["notes"]).split())])
    out += [table(["", ""], info, "ll"), ""]
    if r.lossy:
        out += [
            f"> † This tokenizer gives back only {share(m['lossless'].micro.value)} of the documents (up to NFC "
            "and ş/ș): its counts are for text it does not reproduce, so they do not compare with the others'.",
            "",
        ]

    fert = m["fertility"]["shared"]
    head = [
        ["Characters per token", ci(m["chars_per_token"].macro)],
        ["Tokens per word", ci(fert.macro, d=3)],
    ]
    for b, est in m["vs"].items():
        head.append([f"Fewer tokens than {b}", ci(est.macro, "signed")])
    if m["flores"]:
        fl = m["flores"]
        head += [
            [f"RO/EN parity (FLORES+ devtest, {fl['pairs']:,} pairs)", ci(fl["parity"], d=3)],
            ["Tokens per word, FLORES+ Romanian", ci(fl["ro_tokens_per_word"], d=3)],
            ["Characters per token, FLORES+ Romanian", ci(fl["ro_chars_per_token"])],
            ["Characters per token, FLORES+ English", ci(fl["en_chars_per_token"])],
        ]
    head += [
        ["Lossless round trip (documents)", share(m["lossless"].micro.value)],
        ["ş = ș (word occurrences)", share(m["cedilla_same"].macro.value)],
        ["Stripped-text penalty", ci(m["variants"]["stripped"].macro, "signed")],
        ["Embeddings, share of a 100M model (d = 768, tied)", f"{m['share_100m']:.0%}"],
        [
            "Words per context of " + " / ".join(f"{k:,}" for k in CONTEXTS) + " tokens",
            " / ".join(f_int(m["words_per_context"][k]) for k in CONTEXTS),
        ],
    ]
    out += [
        "## Headline",
        "",
        "Macro averages (every domain weighs the same), with 95% bootstrap intervals over documents.",
        "",
        table(["", ""], head, "lr"),
        "",
    ]

    body = []
    for d in doms:
        body.append(
            [
                d,
                f_int(corpus.docs[d]),
                ci(m["chars_per_token"].domains[d]),
                ci(m["bytes_per_token"].domains[d]),
                ci(fert.domains[d], d=3),
                share(m["single_token_words"].domains[d].value),
                share(m["three_plus_words"].domains[d].value),
                f_num(m["tokens_per_number"].domains[d].value, 2),
            ]
        )
    for label, key in (("**macro**", "macro"), ("**micro**", "micro")):
        body.append(
            [
                label,
                f_int(corpus.n) if key == "micro" else "",
                ci(getattr(m["chars_per_token"], key)),
                ci(getattr(m["bytes_per_token"], key)),
                ci(getattr(fert, key), d=3),
                share(getattr(m["single_token_words"], key).value),
                share(getattr(m["three_plus_words"], key).value),
                f_num(getattr(m["tokens_per_number"], key).value, 2),
            ]
        )
    out += [
        "## By domain",
        "",
        "**One token, 3+ pieces**: share of word occurrences that are a single token, or split into three or "
        "more, each word encoded on its own after a space. Micro: all documents pooled.",
        "",
        table(
            [
                "Domain",
                "Docs",
                "Chars/token",
                "Bytes/token",
                "Tokens/word",
                "One token",
                "3+ pieces",
                "Tokens per number",
            ],
            body,
        ),
        "",
    ]

    body = [
        [f"`{k}`", words.AUTHORS[k], ci(m["fertility"][k].macro, d=3), ci(m["fertility"][k].micro, d=3)]
        for k in words.RULES
    ]
    out += ["## Word rules", "", table(["Rule", "Used by", "Tokens/word, macro", "Micro"], body, "llrr"), ""]

    out += [
        "## Long documents",
        "",
        table(
            ["", "Whole documents", f"First {CAP:,} characters"],
            [
                ["Tokens per word", ci(fert.macro, d=3), ci(m["fertility_capped"].macro, d=3)],
                ["Characters per token", ci(m["chars_per_token"].macro), ci(m["chars_per_token_capped"].macro)],
            ],
            "lrr",
        ),
        "",
    ]

    body = [["`normalised`", VARIANT_TEXT["normalised"], "—", share(m["exact"]["normalised"].micro.value)]]
    for vname, est in m["variants"].items():
        body.append([f"`{vname}`", VARIANT_TEXT[vname], ci(est.macro, "signed"), share(m["exact"][vname].micro.value)])
    out += [
        "## Text variants",
        "",
        "The same documents written differently: tokens against the normalised text (paired), and the share of "
        "documents that come back exactly.",
        "",
        table(["Variant", "Text", "Tokens vs normalised", "Exact round trip"], body, "llrr"),
        "",
        table(
            ["", "Normalised text", "Original text"],
            [
                [
                    "Tokens that are not whole characters",
                    ci(m["split_chars"].macro, "pct", 3),
                    ci(m["split_chars_original"].macro, "pct", 3),
                ],
                ["Unknown tokens", ci(m["unk"].macro, "pct", 3), ci(m["unk_original"].macro, "pct", 3)],
            ],
            "lrr",
        ),
        "",
        f"Diacritics kept: {share(m['diacritics_kept'].micro.value)} of ă â î ș ț. Lossless round trip "
        f"(up to NFC and ş/ș): {share(m['lossless'].micro.value)} of documents. Own normaliser, ş/ș: "
        f"{m['mapping']}. ş = ș: {share(m['cedilla_same'].macro.value)} of word occurrences with ș/ț get the "
        "same tokens when written with cedillas.",
        "",
    ]

    body = [
        [
            f"`{f}`",
            f"`{EXAMPLES.get(f, '')}`",
            f_num(p["tokens"], 2),
            share(p["same_split"]),
            split_text(f, p["pattern"]),
        ]
        for f, p in m["probes"].items()
    ]
    out += [
        "## Numbers",
        "",
        "200 synthetic numbers per format, each after a space. **Same split**: share split like most of their "
        "format; the split is shown on the example (␣ is a space).",
        "",
        table(["Format", "Example", "Tokens", "Same split", "Most common split"], body, "llrrl"),
        "",
    ]

    st = m["special_tokens"]
    body = [[f"d = {d:,}", f_m(m["embedding"][d]), f_m(2 * m["embedding"][d])] for d in HIDDEN]
    out += [
        "## Vocabulary",
        "",
        table(["Hidden size", "Embeddings, tied", "Untied"], body),
        "",
        f"Share of a 100M model at d = 768: {m['share_100m']:.0%}; of a 1B model at d = 2,048: "
        f"{m['share_1b']:.1%}. The corpus uses {share(m['vocab_used'])} of the vocabulary "
        f"({share(m['vocab_used_10'])} at least ten times); Rényi efficiency (α = {RENYI_ALPHA}) "
        f"{f_num(m['renyi'], 3)}.",
        "",
        f"Special tokens: {st['count']:,}. "
        + "; ".join(f"{k}: {', '.join(f'`{t}`' for t in st[k]) or 'none'}" for k in ("chat", "tools", "fim"))
        + ".",
        "",
    ]
    if r.speed:
        out += [
            f"Speed: {f_num(r.speed['mb_per_s'], 2)} MB/s of normalised text, encode only, on {r.speed['machine']} "
            f"({r.speed['date']}, while other tokenizers were counted in parallel).",
            "",
        ]
    return "\n".join(out)


# --- Machine-readable output -----------------------------------------------------------------------


def _jsonable(x: Any) -> Any:
    if isinstance(x, Estimate):
        return x.as_list()
    if isinstance(x, Ratio):
        return {
            "micro": x.micro.as_list(),
            "macro": x.macro.as_list(),
            "domains": {d: e.as_list() for d, e in x.domains.items()},
        }
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    return x


def _numpy() -> str:
    import numpy

    return numpy.__version__


def metrics_json(corpus: Corpus, rows: list[Row]) -> str:
    doc = {
        "format": 1,
        "corpus": corpus.profile["corpus"],
        "documents": corpus.n,
        "domains": {d: corpus.docs[d] for d in corpus.domains},
        "bootstrap": {
            "replicates": corpus.bs.replicates,
            "seed": corpus.bs.seed,
            "level": 0.95,
            "stratified_by": "domain",
            "numpy": _numpy(),  # the random stream behind the intervals
        },
        "estimates": "[value, low, high]; micro pools all documents, macro weighs domains equally",
        "tokenizers": {
            r.name: {
                "group": r.entry["group"],
                "licence": r.entry["licence"],
                "lossy": r.lossy,
                "provenance": r.counts.get("provenance"),
                "versions": r.counts["versions"],
                "computed_at": r.counts["computed_at"],
                **_jsonable(r.m),
            }
            for r in rows
        },
    }
    return json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"


def chart_svg(rows: list[Row], baselines: Sequence[str] = ()) -> str:
    shown = [r for r in rows if r.m["vocab"] >= 1000] or rows  # byte-sized vocabularies squash the axis
    left_out = [r for r in rows if r not in shown]
    best: dict[int, Row] = {}
    for r in shown:
        b = bucket(r.m["vocab"]) or r.m["vocab"]
        if not r.lossy and (
            b not in best or r.m["fertility"]["shared"].macro.value < best[b].m["fertility"]["shared"].macro.value
        ):
            best[b] = r
    labelled = {r.name for r in best.values()} | {r.name for r in shown if r.lossy or r.name in baselines}
    points = [
        chart.Point(
            r.name,
            r.entry["group"],
            r.m["vocab"],
            r.m["fertility"]["shared"].macro.value,
            label=r.name if r.name in labelled else None,
            hollow=r.lossy,
        )
        for r in shown
    ]
    sub = "Romanian test corpus, average over its domains; lower is fewer tokens per word."
    if left_out:
        sub += (
            "\nNot shown: "
            + ", ".join(
                f"{r.name} (vocabulary {r.m['vocab']:,}, {r.m['fertility']['shared'].macro.value:.2f} tokens per word)"
                for r in left_out
            )
            + "."
        )
    return chart.scatter(points, "Tokens per word against vocabulary size", sub)


# --- Driver ----------------------------------------------------------------------------------------


def build(results: Path = RESULTS, registry_path: Path = DEFAULT_PATH, replicates: int = REPLICATES) -> int:
    reg = load_registry(registry_path)
    if not (results / "corpus.json.gz").is_file():
        print(f"report: {results}/corpus.json.gz is missing: count first (make results)", file=sys.stderr)
        return 1
    profile, rows, warnings = load(results, reg)
    if not rows:
        print("report: no counts to report: count first (make results)", file=sys.stderr)
        return 1
    corpus = Corpus.from_profile(profile, replicates)
    baselines = {b: r for b in reg.baselines for r in rows if r.name == b}
    for r in rows:
        r.m = derive(corpus, r, baselines)
    rows.sort(key=lambda r: (r.m["fertility"]["shared"].macro.value, r.name))
    base = next(iter(baselines), None)
    (results / "summary.md").write_text(summary(corpus, rows, reg, warnings), encoding="utf-8")
    (results / "metrics.json").write_text(metrics_json(corpus, rows), encoding="utf-8")
    (results / "fertility-vs-vocab.svg").write_text(chart_svg(rows, list(baselines)), encoding="utf-8")
    for r in rows:
        (results / r.name / "README.md").write_text(page(corpus, r, base), encoding="utf-8")
    for w in warnings:
        print(f"report: left out {w}", file=sys.stderr)
    print(f"report: {len(rows)} tokenizers -> {results / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="the counts to report on (default results/)")
    ap.add_argument("--replicates", type=int, default=REPLICATES, help=f"bootstrap replicates (default {REPLICATES})")
    a = ap.parse_args(argv)
    return build(a.results, replicates=a.replicates)


if __name__ == "__main__":
    raise SystemExit(main())

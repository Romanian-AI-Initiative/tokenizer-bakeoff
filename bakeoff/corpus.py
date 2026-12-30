"""The held-out test corpus (M1): pinned source files -> selected documents -> manifest and local text.

    python -m bakeoff.corpus            # build (downloads the pinned files on first use, ~620 MB)
    python -m bakeoff.corpus --check    # rebuild elsewhere; fail if a committed file would change

corpus/sources.yaml pins every source file by revision and sha256 and states the selection rules.
The build writes, under corpus/:

    manifest.jsonl              one line per document: source, licence, hashes, stats   (committed)
    stats.json                  per-domain counts, mojibake drops, diacritic statistics (committed)
    heldout_paragraphs.sha256   hashes of normalised paragraphs, for training exclusion (committed)
    data/<domain>.jsonl         the manifest fields plus the raw text                 (not committed)

Text is not committed: news and forum pages belong to their publishers, and whether Wikipedia's
share-alike clause binds the corpus is open with G6. The same files give the same documents, byte
for byte, which the manifest's hashes check. Each document keeps its raw text (the "original"
variant, cedillas as typed); the other variants come from bakeoff.normalize at run time.

Never train a tokenizer or a model on these documents (brief rule 5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from bakeoff.adapters import sha256_file
from bakeoff.normalize import diacritic_stats, has_cedilla, normalize

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "corpus" / "sources.yaml"
OUT = ROOT / "corpus"
COMMITTED = ("manifest.jsonl", "stats.json", "heldout_paragraphs.sha256")

METHODS = ("pax", "web")
# A document "without diacritics" has at least this many letters and no Romanian diacritic.
NO_DIACRITICS_MIN_LETTERS = 500
# Shorter normalised paragraphs (headings, list items, "Răspunsuri") are too common to exclude by.
PARAGRAPH_MIN_CHARS = 40

# Romanian ISO-8859-2 text read as Latin-1/cp1252: ă->ã, ş->º, ţ->þ, Ş->ª, Ţ->Þ (â and î survive).
# "ão"/"ãe" are Portuguese ("São", "Canhão"), so not counted.
_LATIN1_VIEW = re.compile(r"[þÞ]|(?<=[^\W\d_])[ºª]|[ºª](?=[^\W\d_])|ã(?![oe])")
# Romanian UTF-8 text read as cp1252: ș->È™, ț->È›, Ș->È˜, Ț->Èš, ă->Äƒ, Ă->Ä‚, î->Ã®, â->Ã¢, ş->ÅŸ, ţ->Å£.
_UTF8_VIEW = re.compile(r"È[™›˜š]|Ä[ƒ‚]|Ã[®¢Ž‚]|Å[Ÿž£¢]")


class CorpusError(Exception):
    pass


def mojibake_markers(text: str) -> int:
    """How many character sequences in `text` look like Romanian decoded with the wrong code page."""
    return len(_LATIN1_VIEW.findall(text)) + len(_UTF8_VIEW.findall(text))


def stable_fraction(key: str) -> float:
    """A number in [0, 1) fixed by `key`, the same everywhere (pax-k/rai, rai.steps.stable_fraction)."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") / 2**64


def site_of(url: str) -> str:
    """The URL's host, lowercased, without a leading "www."."""
    host = (urlsplit(url).hostname or "").lower()
    return host.removeprefix("www.")


def _site_in(site: str, sites: list[str]) -> bool:
    return any(site == s or site.endswith("." + s) for s in sites)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Doc:
    row_id: str
    text: str
    url: str | None = None
    title: str | None = None
    date: str | None = None


RowsFn = Callable[[list[str]], Iterator[dict]]


# --- configuration ---------------------------------------------------------------------------------


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if problems := validate(cfg):
        raise CorpusError(f"{path}:\n  " + "\n  ".join(problems))
    return cfg


def validate(cfg: Any) -> list[str]:
    """Problems with a sources.yaml document; empty if it is valid."""
    if not isinstance(cfg, dict) or cfg.get("version") != 1:
        return ["expected a mapping with version: 1"]
    errs: list[str] = []
    if not isinstance(cfg.get("mojibake", {}).get("min_markers"), int):
        errs.append("mojibake.min_markers must be an integer")
    sources = cfg.get("sources") or {}
    for name, s in sources.items():
        for key in ("name", "register", "licence", "retrieved_at", "files"):
            if not s.get(key):
                errs.append(f"source {name}: {key} is required")
        if "path" not in s and not re.fullmatch(r"[0-9a-f]{40}", str(s.get("revision", ""))):
            errs.append(f"source {name}: revision must be a 40-character commit (or give a local path)")
        for f, digest in (s.get("files") or {}).items():
            if not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
                errs.append(f"source {name}: {f} needs its sha256")
    domains = cfg.get("domains") or {}
    if not domains:
        errs.append("no domains")
    for name, d in domains.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            errs.append(f"domain {name}: use lowercase letters, digits and _")
        if d.get("source") not in sources:
            errs.append(f"domain {name}: unknown source {d.get('source')!r}")
        if d.get("method") not in METHODS:
            errs.append(f"domain {name}: method must be one of {METHODS}")
        if not isinstance(d.get("max_chars"), int) or d["max_chars"] <= 0:
            errs.append(f"domain {name}: max_chars must be a positive integer")
        if d.get("method") == "pax" and not 0 < float(d.get("fraction", 0)) <= 1:
            errs.append(f"domain {name}: fraction must be in (0, 1]")
        if d.get("method") == "web":
            if not d.get("sites") and not d.get("url_pattern"):
                errs.append(f"domain {name}: give sites, url_pattern or both")
            if not 0 < float(d.get("max_site_share", 0)) <= 1:
                errs.append(f"domain {name}: max_site_share must be in (0, 1]")
        for key in ("title", "exclude_title", "url_pattern", "exclude_site_pattern"):
            if d.get(key):
                try:
                    re.compile(d[key])
                except re.error as e:
                    errs.append(f"domain {name}: {key} is not a valid regular expression: {e}")
    return errs


# --- sources ---------------------------------------------------------------------------------------


def source_paths(src: dict) -> list[Path]:
    """Local paths of a source's files (Hub cache, or `path` for local files), each checked by sha256."""
    if "path" in src:
        paths = [Path(src["path"]) / f for f in src["files"]]
    else:
        from huggingface_hub import hf_hub_download

        paths = [
            Path(hf_hub_download(src["repo"], f, repo_type="dataset", revision=src["revision"])) for f in src["files"]
        ]
    for path, (f, digest) in zip(paths, src["files"].items(), strict=True):
        if (actual := sha256_file(path)) != digest:
            raise CorpusError(f"{f}: sha256 is {actual}, sources.yaml pins {digest}")
    return paths


def parquet_rows(paths: list[Path]) -> RowsFn:
    """A function giving the rows of `paths`, in file order, with the requested columns."""

    def rows(columns: list[str]) -> Iterator[dict]:
        import pyarrow.parquet as pq

        for path in paths:
            pf = pq.ParquetFile(path)
            cols = [c for c in columns if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(columns=cols, batch_size=2048):
                yield from batch.to_pylist()

    return rows


# --- selection -------------------------------------------------------------------------------------


def select_pax(rows: RowsFn, domain: str, rule: dict, min_markers: int | None) -> tuple[list[Doc], int]:
    """pax-k/rai's held-out rule (rai.tokenizer_sample.select_heldout, e602026), keeping raw text.

    A row with text, whose title matches `title` and not `exclude_title`, is a candidate if
    stable_fraction("<domain>:<id>") < fraction. Candidates are taken in (hash, id) order until
    max_chars characters of normalised text, the last one whole. With `min_markers`, mojibake
    documents are skipped and counted. Returns the documents and that count.
    """
    inc = re.compile(rule["title"]) if rule.get("title") else None
    exc = re.compile(rule["exclude_title"]) if rule.get("exclude_title") else None
    keys: dict[str, float] = {}
    for r in rows(["id", "title"]):  # first pass without text: keeps memory small
        title = r.get("title")
        if inc and (title is None or not inc.search(str(title))):
            continue
        if exc and title is not None and exc.search(str(title)):
            continue
        if (k := stable_fraction(f"{domain}:{r['id']}")) < float(rule["fraction"]):
            keys[str(r["id"])] = k
    found = {str(r["id"]): r for r in rows(["id", "url", "title", "text"]) if str(r["id"]) in keys and r.get("text")}
    docs, used, dropped = [], 0, 0
    for i in sorted(found, key=lambda i: (keys[i], i)):
        if used >= rule["max_chars"]:
            break
        r = found[i]
        if min_markers is not None and mojibake_markers(r["text"]) >= min_markers:
            dropped += 1
            continue
        docs.append(Doc(i, r["text"], r.get("url"), r.get("title")))
        used += len(normalize(r["text"]))
    return docs, dropped


def select_web(rows: RowsFn, domain: str, rule: dict, min_markers: int | None) -> tuple[list[Doc], int]:
    """Web pages chosen by site: a listed site (or a subdomain), or a URL matching url_pattern (host
    and path), minus exclude_sites and hosts matching exclude_site_pattern. Taken in the same hash
    order as select_pax until max_chars, no site above max_site_share of max_chars."""
    sites = rule.get("sites") or []
    pattern = re.compile(rule["url_pattern"]) if rule.get("url_pattern") else None
    excluded = rule.get("exclude_sites") or []
    excluded_pattern = re.compile(rule["exclude_site_pattern"]) if rule.get("exclude_site_pattern") else None
    candidates = []
    for r in rows(["id", "url", "text", "date"]):
        if not r.get("text") or not r.get("url"):
            continue
        site = site_of(r["url"])
        if _site_in(site, excluded) or (excluded_pattern and excluded_pattern.search(site)):
            continue
        address = site + urlsplit(r["url"]).path
        if not (_site_in(site, sites) or (pattern and pattern.search(address))):
            continue
        candidates.append((stable_fraction(f"{domain}:{r['id']}"), str(r["id"]), site, r))
    candidates.sort(key=lambda c: (c[0], c[1]))
    cap = float(rule["max_site_share"]) * rule["max_chars"]
    per_site: Counter[str] = Counter()
    docs, used, dropped = [], 0, 0
    for _, i, site, r in candidates:
        if used >= rule["max_chars"]:
            break
        if per_site[site] >= cap:
            continue
        if min_markers is not None and mojibake_markers(r["text"]) >= min_markers:
            dropped += 1
            continue
        n = len(normalize(r["text"]))
        docs.append(Doc(i, r["text"], r["url"], None, r.get("date")))
        per_site[site] += n
        used += n
    return docs, dropped


SELECT = {"pax": select_pax, "web": select_web}


# --- records ---------------------------------------------------------------------------------------


def doc_id(domain: str, row_id: str) -> str:
    """ "<domain>-<row id>", a FineWeb "<urn:uuid:...>" reduced to the uuid."""
    m = re.fullmatch(r"<urn:uuid:([0-9a-f-]+)>", row_id)
    return f"{domain}-{m.group(1) if m else row_id}"


def record(domain: str, dom: dict, src: dict, doc: Doc) -> dict:
    d, letters = diacritic_stats(doc.text)
    retrieved = (doc.date or "")[:10] if src["retrieved_at"] == "date" else str(src["retrieved_at"])
    rec = {
        "id": doc_id(domain, doc.row_id),
        "domain": domain,
        "source": src["name"],
        "source_id": doc.row_id,
        "url": doc.url,
        "title": doc.title,
        "register": src["register"],
        "licence": dom.get("licence", src["licence"]),
        "retrieved_at": retrieved,
        "chars": len(doc.text),
        "bytes": len(doc.text.encode()),
        "letters": letters,
        "diacritic_rate": round(d / letters, 6) if letters else 0.0,
        "has_cedilla": has_cedilla(doc.text),
        "sha256": _sha256(doc.text),
        "sha256_normalised": _sha256(normalize(doc.text)),
    }
    return {k: v for k, v in rec.items() if v is not None}


def paragraph_hashes(text: str) -> set[str]:
    """sha256 of each normalised, stripped paragraph (line) of at least PARAGRAPH_MIN_CHARS characters."""
    return {_sha256(p) for line in normalize(text).split("\n") if len(p := line.strip()) >= PARAGRAPH_MIN_CHARS}


def web_stats(rows: RowsFn, min_markers: int) -> dict[str, int]:
    """Counts over a whole web source, before any selection: how common mojibake, missing diacritics
    and cedillas are."""
    out = Counter()
    for r in rows(["text"]):
        text = r.get("text") or ""
        out["docs"] += 1
        m = mojibake_markers(text)
        out["mojibake_any_marker"] += m > 0
        out["mojibake_dropped_rule"] += m >= min_markers
        out["docs_with_cedilla"] += has_cedilla(text)
        d, letters = diacritic_stats(text)
        if letters >= NO_DIACRITICS_MIN_LETTERS:
            out["long_docs"] += 1
            out["long_docs_without_diacritics"] += d == 0
    return dict(sorted(out.items()))


# --- build -----------------------------------------------------------------------------------------


def build(cfg: dict, out: Path, sources: dict[str, RowsFn] | None = None) -> dict:
    """Select every domain and write the corpus files to `out`. Returns stats.json's content.

    `sources` maps a source name to its rows (tests); otherwise the pinned files are fetched.
    """
    min_markers = cfg["mojibake"]["min_markers"]
    rows_of: dict[str, RowsFn] = dict(sources or {})
    records: list[dict] = []
    texts: dict[str, list[tuple[dict, str]]] = {}
    paragraphs: set[str] = set()
    stats: dict[str, Any] = {"domains": {}, "sources": {}}
    for domain, dom in cfg["domains"].items():
        src = cfg["sources"][dom["source"]]
        if dom["source"] not in rows_of:
            rows_of[dom["source"]] = parquet_rows(source_paths(src))
        drop = min_markers if dom.get("drop_mojibake") else None
        docs, dropped = SELECT[dom["method"]](rows_of[dom["source"]], domain, dom, drop)
        recs = sorted(((record(domain, dom, src, d), d.text) for d in docs), key=lambda rt: rt[0]["id"])
        if len({r["id"] for r, _ in recs}) != len(recs):
            raise CorpusError(f"domain {domain}: duplicate document IDs")
        texts[domain] = recs
        records.extend(r for r, _ in recs)
        for _, text in recs:
            paragraphs |= paragraph_hashes(text)
        rs = [r for r, _ in recs]
        entry = {
            "label": dom.get("label", domain),
            "docs": len(rs),
            "chars": sum(r["chars"] for r in rs),
            "bytes": sum(r["bytes"] for r in rs),
            "mojibake_dropped": dropped,
            "docs_with_cedilla": sum(r["has_cedilla"] for r in rs),
            "docs_without_diacritics": sum(
                r["letters"] >= NO_DIACRITICS_MIN_LETTERS and r["diacritic_rate"] == 0 for r in rs
            ),
        }
        if dom["method"] == "web":
            entry["sites"] = len({site_of(r["url"]) for r in rs})
        stats["domains"][domain] = entry
    for name, src in cfg["sources"].items():
        if src["retrieved_at"] == "date" and name in rows_of:  # web sources: statistics over all of it
            stats["sources"][name] = web_stats(rows_of[name], min_markers)
    stats["definitions"] = {
        "mojibake": f"at least {min_markers} sequences of Romanian decoded with the wrong code page",
        "without_diacritics": f"at least {NO_DIACRITICS_MIN_LETTERS} letters and no ă â î ș ț (cedilla forms counted)",
        "paragraph": f"a normalised, stripped line of at least {PARAGRAPH_MIN_CHARS} characters",
    }
    _write(out, records, texts, paragraphs, stats)
    return stats


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(tmp, 0o644)  # mkstemp creates 0600
    os.replace(tmp, path)


def _write(out: Path, records, texts, paragraphs, stats) -> None:
    for domain, recs in texts.items():
        _write_atomic(out / "data" / f"{domain}.jsonl", "".join(_dump({**r, "text": t}) + "\n" for r, t in recs))
    _write_atomic(out / "manifest.jsonl", "".join(_dump(r) + "\n" for r in records))
    _write_atomic(out / "heldout_paragraphs.sha256", "".join(h + "\n" for h in sorted(paragraphs)))
    _write_atomic(out / "stats.json", json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def load_manifest(path: Path = OUT / "manifest.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="rebuild in a temporary directory and compare")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.check:
            with tempfile.TemporaryDirectory() as tmp:
                build(cfg, Path(tmp))
                changed = [n for n in COMMITTED if (Path(tmp) / n).read_bytes() != (args.out / n).read_bytes()]
            if changed:
                print(f"would change: {', '.join(changed)}", file=sys.stderr)
                return 1
            print("corpus: rebuilt files match the committed ones")
            return 0
        stats = build(cfg, args.out)
    except (OSError, CorpusError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for domain, e in stats["domains"].items():
        print(f"{domain:8} {e['docs']:>6,} docs {e['chars']:>11,} chars  mojibake dropped {e['mojibake_dropped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

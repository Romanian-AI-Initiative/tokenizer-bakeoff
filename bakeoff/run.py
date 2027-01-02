"""Run tokenizers on the test corpus and store their counts in results/ (`make results` runs this).

    python -m bakeoff.run                  # every ready tokenizer whose counts are missing or stale
    python -m bakeoff.run --only qwen3     # just these
    python -m bakeoff.run --include-gated  # gated ones too (needs a Hugging Face token)
    python -m bakeoff.run --jobs 4         # tokenizers in parallel processes
    python -m bakeoff.run --force          # recount even if current
    python -m bakeoff.run --results /tmp/r # a trial run somewhere else

Writes, all deterministic except speed.json:

    results/corpus.json.gz           characters, bytes and words per document (bakeoff.metrics.profile)
    results/<name>/counts.json.gz    the tokenizer's counts on the corpus (bakeoff.metrics.measure)
    results/<name>/flores.json.gz    tokens per FLORES pair, once FLORES is built (make flores)
    results/<name>/speed.json        encoding speed on this machine; not part of any comparison

A count file is current when its key matches: the registry entry (pinned sources), the corpus
manifest, METRICS_VERSION, the cap and the library versions. Adding a tokenizer counts only it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from bakeoff import flores, metrics
from bakeoff.normalize import normalize
from bakeoff.registry import DEFAULT_PATH, load_registry
from bakeoff.words import count_words

RESULTS = Path(__file__).resolve().parent.parent / "results"


def dump_gz(path: Path, obj: Any) -> None:
    """Canonical JSON, gzip without a timestamp: the same counts give the same bytes."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    os.replace(tmp, path)


def load_gz(path: Path) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()))


def stored_key(path: Path) -> str | None:
    try:
        return load_gz(path).get("key")
    except (OSError, ValueError, EOFError):
        return None


# --- Worker ----------------------------------------------------------------------------------------

_STATE: dict[str, Any] = {}


def _init(registry_path: str, docs, lex, pairs, corpus: str, results: str) -> None:
    _STATE.update(registry=load_registry(registry_path), docs=docs, lex=lex, pairs=pairs, corpus=corpus)
    _STATE["results"] = Path(results)


def _count(name: str, parts: list[str]) -> dict[str, Any]:
    """Count one tokenizer (the parts that are stale) and write its files; never raises."""
    from bakeoff.adapters import load_adapter

    reg, out = _STATE["registry"], _STATE["results"] / name
    t0 = time.perf_counter()
    try:
        spec = reg.spec(name)
        tok = load_adapter(spec)
        today = dt.date.today().isoformat()
        if "corpus" in parts:
            counts, timing = metrics.measure(tok, _STATE["docs"], _STATE["lex"])
            key = metrics.cache_key(reg.get(name), _STATE["corpus"])
            dump_gz(
                out / "counts.json.gz",
                {"key": key, "tokenizer": name, "corpus": _STATE["corpus"], "computed_at": today, **counts},
            )
            (out / "speed.json").write_text(json.dumps({"tokenizer": name, "date": today, **timing}, indent=1) + "\n")
        if "flores" in parts:
            fl = metrics.measure_flores(tok, _STATE["pairs"])
            key = metrics.cache_key(reg.get(name), flores.pairs_sha256(_STATE["pairs"]), part="flores")
            dump_gz(out / "flores.json.gz", {"key": key, "tokenizer": name, "computed_at": today, **fl})
        return {"name": name, "ok": True, "parts": parts, "seconds": time.perf_counter() - t0}
    except Exception as exc:  # one tokenizer failing must not stop the others
        return {"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}


# --- Driver ----------------------------------------------------------------------------------------


def stale_parts(reg, name: str, corpus: str, pairs, results: Path, force: bool) -> list[str]:
    parts = []
    if force or stored_key(results / name / "counts.json.gz") != metrics.cache_key(reg.get(name), corpus):
        parts.append("corpus")
    if pairs is not None:
        key = metrics.cache_key(reg.get(name), flores.pairs_sha256(pairs), part="flores")
        if force or stored_key(results / name / "flores.json.gz") != key:
            parts.append("flores")
    return parts


def run(
    names: list[str] | None = None,
    include_gated: bool = False,
    jobs: int = 1,
    force: bool = False,
    registry_path: Path = DEFAULT_PATH,
    corpus_dir: Path = metrics.CORPUS_DIR,
    results: Path = RESULTS,
    pairs=None,
) -> int:
    reg = load_registry(registry_path)
    entries = reg.select(names, include_gated=include_gated)
    docs = metrics.load_docs(corpus_dir)
    corpus = metrics.corpus_key(corpus_dir / "manifest.jsonl")
    if pairs is None:
        pairs = flores.load_pairs(corpus_dir / "flores.json", corpus_dir / "data" / "flores.jsonl")
    profile = {"corpus": corpus, **metrics.profile(docs)}
    if pairs is not None:
        profile["flores"] = {
            "pairs_sha256": flores.pairs_sha256(pairs),
            "ids": [p[0] for p in pairs],
            "ro_chars": [len(normalize(p[1])) for p in pairs],
            "ro_words": [count_words(normalize(ro)) for _, ro, _ in pairs],
            "en_chars": [len(p[2]) for p in pairs],
            "ro_bytes": [len(normalize(p[1]).encode("utf-8")) for p in pairs],
            "en_bytes": [len(p[2].encode("utf-8")) for p in pairs],
        }
    dump_gz(results / "corpus.json.gz", profile)

    todo = [(e["name"], p) for e in entries if (p := stale_parts(reg, e["name"], corpus, pairs, results, force))]
    print(
        f"run: {len(entries)} tokenizers, {len(todo)} to count, corpus {corpus[:12]}, "
        f"FLORES {'yes' if pairs else 'not built'}",
        flush=True,
    )
    if not todo:
        return 0
    lex = metrics.lexicon(docs)
    init = (str(registry_path), docs, lex, pairs, corpus, str(results))
    failed = []
    if jobs > 1:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=init) as pool:
            outcomes = pool.map(_count, *zip(*todo, strict=True))
            for r in outcomes:
                failed += _report(r)
    else:
        _init(*init)
        for name, parts in todo:
            failed += _report(_count(name, parts))
    if failed:
        print(f"run: {len(failed)} failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _report(r: dict[str, Any]) -> list[str]:
    if r["ok"]:
        print(f"  {r['name']:28s} {'+'.join(r['parts']):14s} {r['seconds']:7.1f}s", flush=True)
        return []
    print(f"  {r['name']:28s} FAILED  {r['error']}", file=sys.stderr, flush=True)
    return [r["name"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="NAME", help="these tokenizers only")
    ap.add_argument("--include-gated", action="store_true", help="also gated tokenizers (needs a Hub token)")
    ap.add_argument("--jobs", type=int, default=1, help="tokenizers counted in parallel (default 1)")
    ap.add_argument("--force", action="store_true", help="recount even when the stored counts are current")
    ap.add_argument("--results", type=Path, default=RESULTS, help="where to write (default results/)")
    a = ap.parse_args(argv)
    return run(a.only, a.include_gated, max(1, a.jobs), a.force, results=a.results)


if __name__ == "__main__":
    raise SystemExit(main())

"""FLORES+ devtest, Romanian and English: the parallel text for RO/EN parity and English efficiency.

    python -m bakeoff.flores    # download (needs a Hugging Face token: the dataset is gated) and align

The dataset (openlanguagedata/flores_plus, CC BY-SA 4.0) is pinned to a commit. Its terms ask
that it not be used for training, so the text stays in corpus/data (not committed); what is
committed is corpus/flores.json: the source, the SHA-256 of both files and of the aligned pairs.
A later build checks the files against those hashes.

1,012 sentences, as pixel_core's parity numbers used (FLORES-200 devtest).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from bakeoff.adapters import fetch_file

REPO = "openlanguagedata/flores_plus"
REVISION = "678db6d442be1fba659c835c24dffb50e079ce38"
SPLIT = "devtest"
LANGS = {"ro": "ron_Latn", "en": "eng_Latn"}
LICENCE = "CC BY-SA 4.0"
CORPUS = Path(__file__).resolve().parent.parent / "corpus"
MANIFEST = CORPUS / "flores.json"
DATA = CORPUS / "data" / "flores.jsonl"

Pair = tuple[str, str, str]  # (id, Romanian, English)


def read_split(path: Path) -> dict[str, str]:
    """id -> text from one FLORES+ JSONL file."""
    out = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "id" not in row or not isinstance(row.get("text"), str):
            raise ValueError(f"{path.name}: line {n}: expected 'id' and 'text' fields, got {sorted(row)}")
        row_id = str(row["id"])
        if row_id in out:
            raise ValueError(f"{path.name}: line {n}: duplicate id {row_id!r}")
        out[row_id] = row["text"]
    return out


def align(ro: dict[str, str], en: dict[str, str]) -> list[Pair]:
    if set(ro) != set(en):
        raise ValueError(f"Romanian and English ids differ ({len(set(ro) ^ set(en))} unmatched)")
    # Numeric ids sort as numbers ("2" before "10").
    return [(i, ro[i], en[i]) for i in sorted(ro, key=lambda i: (len(i), i))]


def pairs_sha256(pairs: list[Pair]) -> str:
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()


def build(manifest: Path = MANIFEST, data: Path = DATA, paths: dict[str, Path] | None = None) -> dict:
    """Fetch (or take `paths`), align, write data and manifest; check the hashes a manifest pins."""
    pinned = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    files, local = {}, {}
    for lang, code in LANGS.items():
        filename = f"{SPLIT}/{code}.jsonl"
        sha = pinned["files"][lang]["sha256"] if pinned else None
        if paths:
            local[lang], prov = fetch_file(path=paths[lang], sha256=sha)
        else:
            try:
                local[lang], prov = fetch_file(
                    repo=REPO, repo_type="dataset", filename=filename, revision=REVISION, sha256=sha
                )
            except Exception as exc:
                if "gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
                    raise SystemExit(
                        f"{REPO} is gated: accept its terms on the Hub and log in (hf auth login) first"
                    ) from exc
                raise
        files[lang] = {"path": filename, "sha256": prov["files"][local[lang].name]}
    pairs = align(read_split(local["ro"]), read_split(local["en"]))
    out = {
        "source": f"datasets/{REPO}",
        "revision": REVISION,
        "split": SPLIT,
        "licence": LICENCE,
        "files": files,
        "pairs": len(pairs),
        "pairs_sha256": pairs_sha256(pairs),
    }
    if pinned and pinned["pairs_sha256"] != out["pairs_sha256"]:
        raise ValueError("the aligned pairs differ from corpus/flores.json")
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(
        "".join(json.dumps({"id": i, "ro": r, "en": e}, ensure_ascii=False) + "\n" for i, r, e in pairs),
        encoding="utf-8",
    )
    manifest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_pairs(manifest: Path = MANIFEST, data: Path = DATA) -> list[Pair] | None:
    """The aligned pairs if FLORES has been built here (checked against the manifest), else None."""
    if not (manifest.is_file() and data.is_file()):
        return None
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    pairs = [(r["id"], r["ro"], r["en"]) for r in rows]
    if pairs_sha256(pairs) != json.loads(manifest.read_text(encoding="utf-8"))["pairs_sha256"]:
        raise ValueError(f"{data} differs from {manifest.name}: rebuild it (make flores)")
    return pairs


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    out = build()
    print(f"flores: {out['pairs']} {SPLIT} pairs from {REPO}@{REVISION[:7]} -> {DATA.relative_to(CORPUS.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

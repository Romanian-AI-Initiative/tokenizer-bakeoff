"""Generate a small Romanian train/eval split from pinned and original sources."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from bakeoff.corpus import load_config, load_manifest, paragraph_hashes, parquet_rows, source_paths
from bakeoff.normalize import normalize

TERMS = (
    "convertizorul",
    "traductorul",
    "termocuplul",
    "electroventilul",
    "debitmetrul",
    "accelerometrul",
    "excentricitatea",
)
TEMPLATES = (
    "În atelier, echipa {team} a verificat {term} la ora {hour}.",
    "După oprirea instalației, echipa {team} a verificat {term} și a notat rezultatul.",
    "În fișa de mentenanță {hour}, echipa {team} a înregistrat datele pentru {term}.",
    "Testul echipei {team} include {term}, alimentarea și calibrarea la ora {hour}.",
)
TECHNICAL_EVAL = (
    "După remontare, accelerometrul a înregistrat o vibrație la pornire.",
    "Când electroventilul s-a deschis, debitmetrul a indicat un debit stabil.",
    "Temperatura raportată de termocuplul de rezervă indică o abatere.",
    "Tehnicianul a verificat excentricitatea după ce a înlocuit traductorul.",
    "În timpul probei, convertizorul a redus viteza fără întreruperi.",
    "Pentru o măsurare corectă, fixează accelerometrul aproape de rulment.",
    "Dacă debitmetrul nu răspunde, verifică mai întâi conexiunile electrice.",
    "Pe desen, termocuplul este amplasat în vecinătatea supapei.",
    "Înainte de pornire, citește traductorul și verifică excentricitatea.",
    "Echipamentul s-a oprit când convertizorul a primit semnalul de alarmă.",
    "Când presiunea a scăzut, electroventilul a rămas închis.",
    "Raportul compară datele pe care le-a măsurat accelerometrul cu traductorul.",
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def excerpt(text: str) -> str:
    flat = " ".join(normalize(text).split())
    if len(flat.encode("utf-8")) <= 120:
        return flat
    return flat.encode("utf-8")[:120].decode("utf-8", errors="ignore").rsplit(" ", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus
    cfg = load_config(corpus / "sources.yaml")
    manifest = load_manifest(corpus / "manifest.jsonl")
    heldout_ids = {row["source_id"] for row in manifest if row["domain"] == "wiki"}
    heldout_docs = {row["sha256_normalised"] for row in manifest}
    heldout_paragraphs = set((corpus / "heldout_paragraphs.sha256").read_text().splitlines())
    assert heldout_docs and heldout_paragraphs
    train, seen = [], set()
    rows = parquet_rows(source_paths(cfg["sources"]["wikipedia"]))
    for row in rows(["id", "text"]):
        if str(row["id"]) in heldout_ids:
            continue
        text = normalize(row["text"])
        if digest(text) in heldout_docs or paragraph_hashes(text) & heldout_paragraphs:
            continue
        snippet = excerpt(text)
        if len(snippet) < 70 or snippet in seen or digest(snippet) in heldout_paragraphs:
            continue
        seen.add(snippet)
        train.append({"id": f"wiki-{row['id']}", "text": snippet})
        if len(train) == 4096:
            break
    assert len(train) == 4096
    combinations = itertools.product(TEMPLATES, TERMS, ("A", "B", "C", "D"), range(8, 24))
    for index, (template, term, team, hour) in enumerate(combinations):
        text = template.format(term=term, team=team, hour=hour)
        if len(text.encode("utf-8")) <= 120:
            train.append({"id": f"synthetic-{index}", "text": text})
    train_text = {row["text"] for row in train}
    evaluation = []
    for path in sorted((corpus / "data").glob("*.jsonl")):
        if path.stem not in cfg["domains"]:
            continue
        examples = [json.loads(line) for line in path.read_text().splitlines()]
        chosen = set()
        for row in sorted(examples, key=lambda x: digest(x["id"])):
            text = excerpt(row["text"])
            if len(text) < 45 or text in train_text or text in chosen:
                continue
            chosen.add(text)
            evaluation.append({"id": row["id"], "domain": path.stem, "text": text})
            if len(chosen) == 48:
                break
        assert len(chosen) == 48
    for index, text in enumerate(TECHNICAL_EVAL):
        assert text not in train_text
        evaluation.append({"id": f"technical-{index}", "domain": "technical", "text": text})
    assert len(evaluation) == 252
    (args.out / "terms.json").write_text(json.dumps(TERMS, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, split in (("train", train), ("eval", evaluation)):
        path = args.out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split), encoding="utf-8")
        print(name, len(split), sum(len(row["text"].encode("utf-8")) for row in split), digest(path.read_text()))


if __name__ == "__main__":
    main()

"""Generate custom Inference Lab cases from the paired Romanian probes."""

import argparse
import csv
import json
from pathlib import Path

root = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
out = parser.parse_args().out / "ro"
out.mkdir(parents=True, exist_ok=True)
selected = {
    "reg-01",
    "reg-02",
    "reg-03",
    "reg-04",
    "abbr-02",
    "abbr-03",
    "punct-01",
    "punct-05",
}

with (root / "pairs.tsv").open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        if row["id"] not in selected and row["phenomenon"] != "ocr":
            continue
        expected = row["expected"]
        answers = [expected, f"{expected}."]
        if row["id"] == "ocr-03":
            answers += ["pe fotoliu", "pe fotoliu."]
        grader = (
            {
                "type": "numeric",
                "expected": int(expected),
                "tolerance": 0,
                "numberLocale": "ro",
            }
            if expected.isdecimal()
            else {
                "type": "normalized_text",
                "acceptedAnswers": answers,
                "caseInsensitive": True,
            }
        )
        for side in ("standard", "variant"):
            case = {
                "schemaVersion": "1",
                "corpusVersion": "0.1",
                "caseId": f"ro-pilot-{row['id']}-{side}",
                "caseVersion": 1,
                "language": "ro",
                "category": "mathematics" if expected.isdecimal() else "instruction_following",
                "title": f"Probă pereche {row['id']} ({side})",
                "prompt": "Răspunde doar cu valoarea cerută.\n" + row[side].replace(r"\n", "\n"),
                "maxOutputTokens": 128,
                "parameters": {"temperature": 0, "topP": 1, "seed": 107},
                "gradingMode": "deterministic",
                "grader": grader,
                "tags": ["paired-pilot", row["phenomenon"]],
                "difficulty": "easy",
                "author": "Dan Stan",
                "license": "MIT",
                "reviewStatus": "draft_review",
                "createdAt": "2027-01-01",
                "updatedAt": "2027-01-01",
            }
            (out / f"{case['caseId']}.json").write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")

"""Measure original Romanian paired probes using the bake-off's adapters and bootstrap."""

import argparse
import csv
import json
from pathlib import Path

from bakeoff.adapters import load_adapter
from bakeoff.bootstrap import Bootstrap
from bakeoff.registry import load_registry
from bakeoff.words import count_words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    with Path(__file__).with_name("pairs.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("The pair file must contain at least one pair and unique IDs.")
    registry = load_registry(args.registry)
    domains = [row["phenomenon"] for row in rows]
    texts = [[row[key].replace(r"\n", "\n") for row in rows] for key in ("standard", "variant")]
    words = [[count_words(text) for text in column] for column in texts]
    bootstrap = Bootstrap(domains)
    results = {}
    for name in args.names:
        tokenizer = load_adapter(registry.spec(name))
        ids = [[tokenizer.encode(text) for text in column] for column in texts]
        counts = [[len(item) for item in column] for column in ids]
        overhead = bootstrap.ratio(counts[1], counts[0]).map(lambda ratio: 100 * (ratio - 1))
        fertility = [bootstrap.ratio(tokens, n_words).domains for tokens, n_words in zip(counts, words, strict=True)]
        results[name] = {
            "provenance": tokenizer.provenance,
            "by_phenomenon": {
                domain: {
                    "pairs": domains.count(domain),
                    "overhead_pct_ci95": overhead.domains[domain].as_list(3),
                    "tokens_per_word": [estimate[domain].as_list(3) for estimate in fertility],
                }
                for domain in bootstrap.domains
            },
            "examples": {
                rows[i]["id"]: [[tokenizer.decode([token]) for token in column[i]] for column in ids]
                for i in sorted(domains.index(domain) for domain in bootstrap.domains)
            },
        }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

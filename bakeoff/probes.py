"""A synthetic set of Romanian number formats, for the number-handling metric.

Romanian writes 1.570,04 (dot for thousands, comma for decimals), 03/09/2031 or 03.09.2031, 10:30
and 12,5%. A tokenizer that splits numbers by fixed rules (Llama 3: digits in threes) splits every
"1.570,04" the same way; one that learned frequent numbers splits "2023" and "2031" differently.
For each format the metric reports tokens per number and the share of numbers split in the
format's most common pattern. The set is generated from a fixed seed, so it is the same everywhere.
"""

from __future__ import annotations

import random
from collections.abc import Callable

PER_FORMAT = 200
SEED = 20260101


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


# Every format has a fixed number of digits, so a change of split pattern within a format is the
# tokenizer's doing, not the length's.
FORMATS: dict[str, Callable[[random.Random], str]] = {
    "integer": lambda r: str(r.randint(10000, 99999)),  # 5 digits
    "year": lambda r: str(r.randint(1900, 2099)),
    "thousands": lambda r: _thousands(r.randint(1_000_000, 9_999_999)),  # 1.570.004
    "decimal": lambda r: f"{_thousands(r.randint(1000, 9999))},{r.randint(0, 99):02d}",  # 1.570,04
    "date_slash": lambda r: f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/{r.randint(1900, 2099)}",
    "date_dot": lambda r: f"{r.randint(1, 28):02d}.{r.randint(1, 12):02d}.{r.randint(1900, 2099)}",
    "time": lambda r: f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}",
    "percent": lambda r: f"{r.randint(10, 99)},{r.randint(0, 9)}%",  # 12,5%
    "money": lambda r: f"{_thousands(r.randint(1000, 9999))},{r.randint(0, 99):02d} lei",  # 1.570,04 lei
}


def probes() -> dict[str, list[str]]:
    """PER_FORMAT examples of every format, the same on every machine."""
    out = {}
    for name, make in FORMATS.items():
        r = random.Random(f"{SEED}:{name}")
        out[name] = [make(r) for _ in range(PER_FORMAT)]
    return out

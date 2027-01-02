"""bakeoff.report and bakeoff.chart, end to end on the tiny corpus: counts -> pages."""

from __future__ import annotations

import itertools
import json
import shutil
import xml.etree.ElementTree as ET

import pytest
import yaml

from bakeoff import chart, report
from bakeoff import run as runner

PAIRS = [("1", "Ţara mea are munți.", "My country has mountains."), ("2", "Bună ziua", "Good day")]


@pytest.fixture
def built(tmp_path, corpus_dir, bpe_json):
    shutil.copy(bpe_json, tmp_path / "bpe.json")
    common = {"status": "ready", "group": "reference", "licence": "apache-2.0"}
    entries = [
        {"name": "bytes", "kind": "custom", "entrypoint": "bakeoff.custom.utf8_bytes:load", **common},
        {
            "name": "bpe",
            "kind": "tokenizers_json",
            "path": "./bpe.json",
            **common,
            "group": "ro-native",
            "licence": "mit (see the card)",
            "notes": "A test tokenizer.",
        },
        {
            "name": "later",
            "kind": "hf",
            "source": "org/later",
            "revision": "a" * 40,
            **common,
            "status": "gated",
            "group": "multilingual",
        },
    ]
    reg = tmp_path / "tokenizers.yaml"
    reg.write_text(yaml.safe_dump({"version": 1, "baselines": ["bytes"], "tokenizers": entries}))
    results = tmp_path / "results"
    assert runner.run(registry_path=reg, corpus_dir=corpus_dir, results=results, pairs=PAIRS) == 0
    assert report.build(results, reg, replicates=50) == 0
    return results, reg


def test_writes_every_output(built):
    results, _ = built
    text = (results / "summary.md").read_text()
    assert "## Leaderboard" in text and "[bpe](bpe/README.md)" in text
    assert "Fewer tokens than bytes" in text and "RO/EN" in text and "FLORES RO tokens/word" in text
    assert "later (gated" in text  # not counted, and said so
    assert "mit*" in text  # a licence with a caveat is flagged
    page = (results / "bpe" / "README.md").read_text()
    assert page.startswith("# bpe") and "A test tokenizer." in page
    assert "RO/EN parity" in page and "Tokens per word, FLORES+ Romanian" in page
    assert "Fewer tokens than bytes" in page
    assert "Fewer tokens than" not in (results / "bytes" / "README.md").read_text()  # not against itself
    m = json.loads((results / "metrics.json").read_text())
    assert set(m["tokenizers"]) == {"bytes", "bpe"}
    fert = m["tokenizers"]["bpe"]["fertility"]["shared"]["macro"]
    assert fert[1] <= fert[0] <= fert[2]
    ET.fromstring((results / "fertility-vs-vocab.svg").read_text())  # well-formed SVG


def test_same_counts_give_the_same_bytes(built):
    results, reg = built
    before = {p: p.read_bytes() for p in results.rglob("*") if p.suffix in (".md", ".json", ".svg")}
    assert report.build(results, reg, replicates=50) == 0
    assert {p: p.read_bytes() for p in before} == before


def test_utf8_bytes_round_trip_and_ratios(built):
    results, _ = built
    t = json.loads((results / "metrics.json").read_text())["tokenizers"]["bytes"]
    assert t["lossless"]["micro"][0] == 1.0 and t["mapping"] == "kept"
    assert t["vs"] == {}  # the baseline itself
    prof = runner.load_gz(results / "corpus.json.gz")
    chars = sum(prof["chars"]["normalised"])
    nbytes = sum(prof["bytes"]["normalised"])
    assert t["chars_per_token"]["micro"][0] == pytest.approx(chars / nbytes, abs=1e-6)
    assert t["flores"]["parity"][0] == pytest.approx(
        sum(len(p[1].replace("Ţ", "Ț").encode()) for p in PAIRS) / sum(len(p[2]) for p in PAIRS), abs=1e-6
    )
    prof_fl = prof["flores"]
    assert prof_fl["ro_words"] == [4, 2]  # "Ţara mea are munți.", "Bună ziua"
    fl = runner.load_gz(results / "bytes" / "flores.json.gz")
    assert sum(fl["ro"]) == 31  # pt utf8-bytes 1token = 1 byte UTF-8
    est = t["flores"]["ro_tokens_per_word"]
    assert est[0] == pytest.approx(31 / 6, abs=1e-6) and est[1] <= est[0] <= est[2]


def test_missing_counts_are_an_error_not_a_crash(tmp_path, capsys):
    from bakeoff.registry import DEFAULT_PATH

    assert report.build(tmp_path, DEFAULT_PATH) == 1
    assert "make results" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("pattern", "fmt", "expected"),
    [
        ("2+1+3+1+2", "decimal", "`␣1 . 570 , 04`"),  # the space rides on the first piece
        ("1+3+1", "year", "`␣ 203 1`"),
        ("1+3", "year", "`2 031`"),  # SentencePiece-style decode that drops the space
        ("9+9", "year", "`9+9`"),  # pieces that do not add up: shown as lengths
    ],
)
def test_split_text(pattern, fmt, expected):
    assert report.split_text(fmt, pattern) == expected


def test_buckets():
    assert report.bucket(96_000) == report.bucket(95_989) == 96_000
    assert report.bucket(131_072) == 128_000 and report.bucket(250_002) == 256_000
    assert report.bucket(256) is None


def test_scatter_labels_do_not_overlap():
    pts = [chart.Point(f"t{i}", "ro-native", 96_000, 1.3 + i * 0.002, label=f"tokenizer-{i}") for i in range(6)]
    pts.append(chart.Point("eu", "european", 256_000, 1.8, label="eu", hollow=True))
    svg = chart.scatter(pts, "T", "sub\nsecond line")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    labels = [t for t in root.iter(f"{ns}text") if t.text and t.text.startswith(("tokenizer-", "eu"))]
    ys = sorted(float(t.get("y")) for t in labels if t.text.startswith("tokenizer-"))
    assert all(b - a >= 12 for a, b in itertools.pairwise(ys))
    assert any(t.text == "open marker: loses text" for t in root.iter(f"{ns}text"))
    assert chart._k(32_768) == "32K" and chart._k(96_000) == "96K" and chart._k(256) == "256"

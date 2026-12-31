"""bakeoff.run: counts are written once, kept while current, recounted when anything that matters changes."""

from __future__ import annotations

import shutil

import pytest
import yaml

from bakeoff import run as runner
from bakeoff.run import load_gz


def registry(tmp_path, bpe_json, extra=()):
    shutil.copy(bpe_json, tmp_path / "bpe.json")
    entries = [
        {
            "name": "bytes",
            "kind": "custom",
            "entrypoint": "bakeoff.custom.utf8_bytes:load",
            "status": "ready",
            "group": "reference",
            "licence": "apache-2.0",
            "vocab_size": 256,
        },
        {
            "name": "bpe",
            "kind": "tokenizers_json",
            "path": "./bpe.json",
            "status": "ready",
            "group": "reference",
            "licence": "apache-2.0",
        },
        *extra,
    ]
    path = tmp_path / "tokenizers.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "baselines": [], "tokenizers": entries}, allow_unicode=True))
    return path


@pytest.fixture
def setup(tmp_path, corpus_dir, bpe_json):
    reg = registry(tmp_path, bpe_json)
    results = tmp_path / "results"
    go = lambda **kw: runner.run(registry_path=reg, corpus_dir=corpus_dir, results=results, **kw)  # noqa: E731
    return go, reg, results, corpus_dir


def test_writes_counts_and_skips_current_ones(setup, capsys):
    go, _reg, results, _ = setup
    assert go() == 0
    first = (results / "bpe" / "counts.json.gz").read_bytes()
    c = load_gz(results / "bpe" / "counts.json.gz")
    assert c["tokenizer"] == "bpe" and c["docs"] == 3 and len(c["tokens"]["normalised"]) == 3
    assert c["key"] and c["corpus"] == load_gz(results / "corpus.json.gz")["corpus"]
    assert (results / "bytes" / "speed.json").is_file()
    assert "2 to count" in capsys.readouterr().out
    assert go() == 0
    assert "0 to count" in capsys.readouterr().out
    assert go(force=True) == 0
    assert (results / "bpe" / "counts.json.gz").read_bytes() == first  # deterministic, byte for byte


def test_editing_notes_recounts_nothing_but_a_source_change_does(setup, capsys):
    go, reg, _results, _ = setup
    go()
    data = yaml.safe_load(reg.read_text())
    data["tokenizers"][1]["notes"] = "a note"
    reg.write_text(yaml.safe_dump(data))
    go()
    assert "0 to count" in capsys.readouterr().out.splitlines()[-1]
    (reg.parent / "bpe.json").write_text((reg.parent / "bpe.json").read_text().replace('"<s>"', '"<S>"'))
    data["tokenizers"][1]["path"] = "./bpe2.json"
    shutil.copy(reg.parent / "bpe.json", reg.parent / "bpe2.json")
    reg.write_text(yaml.safe_dump(data))
    go()
    assert "1 to count" in capsys.readouterr().out


def test_a_corpus_change_recounts_everything(setup, capsys):
    go, _reg, results, corpus_dir = setup
    go()
    capsys.readouterr()
    from tests.conftest import CORPUS_DOCS, write_corpus

    write_corpus(corpus_dir, [*CORPUS_DOCS, ("news-2", "news", "Altă știre.")])
    go()
    assert "2 to count" in capsys.readouterr().out
    assert load_gz(results / "corpus.json.gz")["ids"][-1] == "news-2"


def test_one_failure_does_not_stop_the_rest(tmp_path, corpus_dir, bpe_json, capsys):
    broken = {
        "name": "broken",
        "kind": "custom",
        "entrypoint": "bakeoff.custom.utf8_bytes:nope",
        "status": "ready",
        "group": "reference",
        "licence": "apache-2.0",
    }
    reg = registry(tmp_path, bpe_json, [broken])
    rc = runner.run(registry_path=reg, corpus_dir=corpus_dir, results=tmp_path / "r")
    assert rc == 1
    assert (tmp_path / "r" / "bpe" / "counts.json.gz").is_file()
    assert "broken" in capsys.readouterr().err


def test_parallel_jobs_give_the_same_counts(setup, tmp_path, corpus_dir):
    go, reg, results, _ = setup
    go()
    par = tmp_path / "par"
    assert runner.run(registry_path=reg, corpus_dir=corpus_dir, results=par, jobs=2) == 0
    for name in ("bpe", "bytes"):
        assert (par / name / "counts.json.gz").read_bytes() == (results / name / "counts.json.gz").read_bytes()


def test_flores_pairs_are_counted_when_present(setup):
    go, _reg, results, _ = setup
    pairs = [("1", "Ţara mea", "My country"), ("2", "Bună ziua", "Good day")]
    assert go(pairs=pairs) == 0
    fl = load_gz(results / "bytes" / "flores.json.gz")
    assert fl["ro"] == [len(b"\xc8\x9bara mea"), len("Bună ziua".encode())] and fl["en"] == [10, 8]
    prof = load_gz(results / "corpus.json.gz")["flores"]
    assert prof["ids"] == ["1", "2"] and prof["en_chars"] == [10, 8]

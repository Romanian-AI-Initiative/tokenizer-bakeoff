"""bakeoff.flores with local files standing in for the gated Hub dataset."""

from __future__ import annotations

import json

import pytest

from bakeoff import flores


def write_split(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    ro = write_split(tmp_path / "ron_Latn.jsonl", [{"id": i, "text": f"Propoziția {i}"} for i in (10, 2, 1)])
    en = write_split(tmp_path / "eng_Latn.jsonl", [{"id": i, "text": f"Sentence {i}"} for i in (1, 2, 10)])
    return {"ro": ro, "en": en}


def test_build_aligns_writes_and_pins(tmp_path, files):
    manifest, data = tmp_path / "flores.json", tmp_path / "data" / "flores.jsonl"
    out = flores.build(manifest, data, paths=files)
    pairs = flores.load_pairs(manifest, data)
    assert [p[0] for p in pairs] == ["1", "2", "10"]  # numeric order
    assert pairs[2] == ("10", "Propoziția 10", "Sentence 10")
    assert out["pairs"] == 3 and out["revision"] == flores.REVISION and out["licence"] == "CC BY-SA 4.0"
    assert json.loads(manifest.read_text())["files"]["ro"]["path"] == "devtest/ron_Latn.jsonl"
    flores.build(manifest, data, paths=files)  # a rebuild against the pinned hashes passes
    write_split(files["ro"], [{"id": i, "text": "altceva"} for i in (1, 2, 10)])
    with pytest.raises(ValueError, match="sha256 mismatch"):
        flores.build(manifest, data, paths=files)


def test_load_pairs_checks_the_data(tmp_path, files):
    manifest, data = tmp_path / "flores.json", tmp_path / "data" / "flores.jsonl"
    assert flores.load_pairs(manifest, data) is None  # not built: parity is simply left out
    flores.build(manifest, data, paths=files)
    data.write_text(data.read_text(encoding="utf-8").replace("Sentence 2", "Sentence two"), encoding="utf-8")
    with pytest.raises(ValueError, match="make flores"):
        flores.load_pairs(manifest, data)


def test_bad_files_are_refused(tmp_path):
    ro = write_split(tmp_path / "ro.jsonl", [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}])
    en = write_split(tmp_path / "en.jsonl", [{"id": 1, "text": "a"}])
    with pytest.raises(ValueError, match="ids differ"):
        flores.align(flores.read_split(ro), flores.read_split(en))
    bad = write_split(tmp_path / "bad.jsonl", [{"id": 1, "sentence": "a"}])
    with pytest.raises(ValueError, match="'id' and 'text'"):
        flores.read_split(bad)


def test_read_split_rejects_duplicate_ids(tmp_path):
    path = write_split(tmp_path / "ro.jsonl", [{"id": 1, "text": "a"}, {"id": "1", "text": "b"}])
    with pytest.raises(ValueError, match=r"ro\.jsonl: line 2: duplicate id '1'"):
        flores.read_split(path)

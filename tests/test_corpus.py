"""Tests for bakeoff.corpus, offline: small Parquet files stand in for the pinned sources."""

import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from bakeoff import corpus
from bakeoff.adapters import sha256_file
from bakeoff.corpus import CorpusError, mojibake_markers, select_pax, select_web, site_of, stable_fraction

ROOT = Path(__file__).resolve().parent.parent


def rows_of(records):
    def rows(columns):
        for r in records:
            yield {c: r.get(c) for c in columns if c in r}

    return rows


# --- helpers ---------------------------------------------------------------------------------------


def test_stable_fraction_is_pax_definition():
    key = "wiki:41998"
    expected = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") / 2**64
    assert stable_fraction(key) == expected
    assert 0 <= stable_fraction("x") < 1


@pytest.mark.parametrize(
    ("text", "markers"),
    [
        ("Ștefan și-a văzut fața, știință.", 0),
        ("São Paulo, Canhão da Nazaré", 0),
        ("Dumitru Costin, informeazã AGERPRES.", 1),
        ("ºtiinþã", 3),  # ISO-8859-2 read as Latin-1
        ("È™i Äƒ Ã®n", 3),  # UTF-8 read as cp1252
        ("20º C, 1ª", 0),  # degree and ordinal signs after digits
    ],
)
def test_mojibake_markers(text, markers):
    assert mojibake_markers(text) == markers


def test_site_of_and_matching():
    assert site_of("https://www.Digi24.ro/stiri/x") == "digi24.ro"
    assert corpus._site_in("m.cugetliber.ro", ["cugetliber.ro"])
    assert not corpus._site_in("notcugetliber.ro", ["cugetliber.ro"])


def test_doc_id():
    assert corpus.doc_id("news", "<urn:uuid:1cec60c8-a885-4f71-a98e-2a9d48dac03f>") == (
        "news-1cec60c8-a885-4f71-a98e-2a9d48dac03f"
    )
    assert corpus.doc_id("wiki", "41998") == "wiki-41998"


# --- selection -------------------------------------------------------------------------------------


WIKI = [
    {"id": str(i), "title": f"Titlu {i}", "url": f"https://ro.wikipedia.org/wiki/{i}", "text": "ă" * 10}
    for i in range(400)
]


def test_select_pax_follows_hash_order_and_fraction():
    rule = {"fraction": 0.25, "max_chars": 10**9}
    docs, dropped = select_pax(rows_of(WIKI), "wiki", rule, None)
    expected = sorted(
        (i for i in (r["id"] for r in WIKI) if stable_fraction(f"wiki:{i}") < 0.25),
        key=lambda i: (stable_fraction(f"wiki:{i}"), i),
    )
    assert [d.row_id for d in docs] == expected and dropped == 0


def test_select_pax_max_chars_is_soft():
    docs, _ = select_pax(rows_of(WIKI), "wiki", {"fraction": 1.0, "max_chars": 25}, None)
    assert len(docs) == 3  # 10 + 10 < 25, the third is taken whole


def test_select_pax_title_rules_and_empty_text():
    recs = [*WIKI[:50], {"id": "x", "title": "Legea nr. 1", "text": ""}]
    legal = re.escape("Titlu 1") + r"\b"
    docs, _ = select_pax(rows_of(recs), "d", {"fraction": 1.0, "max_chars": 10**9, "title": legal}, None)
    assert {d.row_id for d in docs} == {"1"}
    docs, _ = select_pax(rows_of(recs), "d", {"fraction": 1.0, "max_chars": 10**9, "exclude_title": legal}, None)
    assert "1" not in {d.row_id for d in docs} and "x" not in {d.row_id for d in docs} and len(docs) == 49


def test_select_pax_drops_mojibake_only_when_asked():
    recs = [{"id": "a", "title": "a", "text": "Alþingi, Þorvaldsson, Þórður"}, {"id": "b", "title": "b", "text": "ok"}]
    assert len(select_pax(rows_of(recs), "d", {"fraction": 1.0, "max_chars": 99}, None)[0]) == 2
    docs, dropped = select_pax(rows_of(recs), "d", {"fraction": 1.0, "max_chars": 99}, 3)
    assert [d.row_id for d in docs] == ["b"] and dropped == 1


WEB = [
    {"id": "1", "url": "https://www.digi24.ro/a", "text": "x" * 40, "date": "2019-03-01T10:00:00Z"},
    {"id": "2", "url": "https://m.digi24.ro/b", "text": "x" * 40, "date": "2019-03-02T10:00:00Z"},
    {"id": "3", "url": "https://hotnews.ro/c", "text": "x" * 40, "date": "2019-03-03T10:00:00Z"},
    {"id": "4", "url": "https://forum.exemplu.ro/t/1", "text": "x" * 40, "date": "2020-01-01T00:00:00Z"},
    {"id": "5", "url": "https://spam.info/forum/x", "text": "x" * 40, "date": "2020-01-01T00:00:00Z"},
    {"id": "6", "url": "https://site.ro/viewtopic.php?t=1", "text": "informeazã cã sã", "date": "2020-01-01"},
    {"id": "7", "url": "https://blog.ro/post", "text": "x" * 40, "date": "2020-01-01"},
]


def test_select_web_by_site_with_subdomains_and_cap():
    rule = {"sites": ["digi24.ro", "hotnews.ro"], "max_chars": 1000, "max_site_share": 0.04}
    docs, _ = select_web(rows_of(WEB), "news", rule, 3)
    sites = sorted(site_of(d.url) for d in docs)
    assert sites == ["digi24.ro", "hotnews.ro", "m.digi24.ro"]  # cap is per host: 40 >= 0.04 * 1000
    rule["max_site_share"] = 1.0
    rule["max_chars"] = 50
    docs, _ = select_web(rows_of(WEB), "news", rule, 3)
    assert len(docs) == 2  # 40 < 50, the second whole, then stop


def test_select_web_by_pattern_with_exclusions_and_mojibake():
    rule = {
        "url_pattern": r"(^|\.)forum\.|/forums?/|viewtopic\.php",
        "exclude_site_pattern": r"\.info$",
        "max_chars": 10**6,
        "max_site_share": 1.0,
    }
    docs, dropped = select_web(rows_of(WEB), "forums", rule, 3)
    assert [d.row_id for d in docs] == ["4"] and dropped == 1  # 5 excluded, 6 is mojibake
    rule["exclude_sites"] = ["forum.exemplu.ro"]
    assert select_web(rows_of(WEB), "forums", rule, None)[0][0].row_id == "6"


# --- build -----------------------------------------------------------------------------------------


def write_parquet(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)
    return sha256_file(path)


STEFAN = "Ştefan cel Mare a domnit în Moldova, cu cedile ş şi ţ.\nA doua linie."


@pytest.fixture
def cfg(tmp_path):
    wiki_sha = write_parquet(
        tmp_path / "src" / "wiki.parquet",
        [
            {"id": "1", "url": "u1", "title": "Ştefan", "text": STEFAN},
            {"id": "2", "url": "u2", "title": "Două", "text": "Fără diacritice aici? Nu: ă, î, ș, ț. " * 3},
        ],
    )
    web_sha = write_parquet(
        tmp_path / "src" / "web.parquet",
        [
            {
                "id": "<urn:uuid:0000aaaa-0000-0000-0000-000000000001>",
                "url": "https://www.digi24.ro/a",
                "text": "Guvernul a anuntat azi noi masuri pentru economie si pentru agricultura. " * 8,
                "date": "2019-03-01T10:00:00Z",
            },
            {
                "id": "<urn:uuid:0000aaaa-0000-0000-0000-000000000002>",
                "url": "https://digi24.ro/b",
                "text": "Ministrul a declarat cã sã fie þinut în ºedinþã.",
                "date": "2019-03-02T10:00:00Z",
            },
        ],
    )
    return {
        "version": 1,
        "mojibake": {"min_markers": 3},
        "sources": {
            "wiki": {
                "path": str(tmp_path / "src"),
                "files": {"wiki.parquet": wiki_sha},
                "name": "wiki test",
                "register": "RAI-DS-005",
                "licence": "CC BY-SA 4.0",
                "retrieved_at": "2023-11-01",
            },
            "web": {
                "path": str(tmp_path / "src"),
                "files": {"web.parquet": web_sha},
                "name": "web test",
                "register": "RAI-DS-001",
                "licence": "ODC-By",
                "retrieved_at": "date",
            },
        },
        "domains": {
            "wiki": {"source": "wiki", "method": "pax", "fraction": 1.0, "max_chars": 10**6},
            "news": {
                "source": "web",
                "method": "web",
                "drop_mojibake": True,
                "sites": ["digi24.ro"],
                "max_chars": 10**6,
                "max_site_share": 1.0,
                "label": "news",
            },
        },
    }


def test_build_writes_manifest_text_stats_and_hashes(cfg, tmp_path):
    out = tmp_path / "out"
    stats = corpus.build(cfg, out)
    manifest = corpus.load_manifest(out / "manifest.jsonl")
    assert [r["id"] for r in manifest] == ["wiki-1", "wiki-2", "news-0000aaaa-0000-0000-0000-000000000001"]
    first = manifest[0]
    assert first["has_cedilla"] and first["register"] == "RAI-DS-005" and first["retrieved_at"] == "2023-11-01"
    assert first["sha256"] != first["sha256_normalised"]  # the raw text keeps its cedillas
    assert manifest[2]["retrieved_at"] == "2019-03-01" and manifest[2]["diacritic_rate"] == 0.0
    data = [json.loads(line) for line in (out / "data" / "wiki.jsonl").read_text().splitlines()]
    assert data[0]["text"] == STEFAN and hashlib.sha256(STEFAN.encode()).hexdigest() == first["sha256"]
    assert stats["domains"]["news"]["mojibake_dropped"] == 1 and stats["domains"]["news"]["docs"] == 1
    assert stats["domains"]["wiki"]["docs_with_cedilla"] == 1
    assert stats["sources"]["web"]["docs"] == 2 and stats["sources"]["web"]["mojibake_dropped_rule"] == 1
    hashes = (out / "heldout_paragraphs.sha256").read_text().split()
    assert hashes == sorted(set(hashes)) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
    line = corpus.normalize("Ştefan cel Mare a domnit în Moldova, cu cedile ş şi ţ.")
    assert hashlib.sha256(line.encode()).hexdigest() in hashes
    assert hashlib.sha256(b"A doua linie.").hexdigest() not in hashes  # shorter than PARAGRAPH_MIN_CHARS


def test_build_is_deterministic(cfg, tmp_path):
    corpus.build(cfg, tmp_path / "a")
    corpus.build(cfg, tmp_path / "b")
    for name in (*corpus.COMMITTED, "data/wiki.jsonl", "data/news.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_source_file_hash_is_checked(cfg, tmp_path):
    cfg["sources"]["wiki"]["files"]["wiki.parquet"] = "0" * 64
    with pytest.raises(CorpusError, match="sha256"):
        corpus.build(cfg, tmp_path / "out")


def test_check_mode(cfg, tmp_path):
    config = tmp_path / "sources.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    out = tmp_path / "out"
    assert corpus.main(["--config", str(config), "--out", str(out)]) == 0
    assert corpus.main(["--config", str(config), "--out", str(out), "--check"]) == 0
    (out / "stats.json").write_text("{}\n")
    assert corpus.main(["--config", str(config), "--out", str(out), "--check"]) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["domains"]["wiki"].update(method="random"), "method"),
        (lambda c: c["domains"]["wiki"].update(source="nope"), "unknown source"),
        (lambda c: c["domains"]["news"].pop("sites"), "sites, url_pattern"),
        (lambda c: c["domains"]["news"].update(url_pattern="("), "regular expression"),
        (lambda c: c["sources"]["web"].pop("register"), "register"),
        (lambda c: c["sources"]["web"]["files"].update({"web.parquet": "abc"}), "sha256"),
    ],
)
def test_validate_reports_problems(cfg, change, message):
    change(cfg)
    assert any(message in p for p in corpus.validate(cfg))


# --- the committed corpus files --------------------------------------------------------------------

MANIFEST = ROOT / "corpus" / "manifest.jsonl"
REQUIRED = {
    "id",
    "domain",
    "source",
    "source_id",
    "register",
    "licence",
    "retrieved_at",
    "chars",
    "bytes",
    "letters",
    "diacritic_rate",
    "has_cedilla",
    "sha256",
    "sha256_normalised",
}


def test_committed_sources_yaml_is_valid():
    assert corpus.validate(yaml.safe_load(corpus.CONFIG.read_text(encoding="utf-8"))) == []


@pytest.mark.skipif(not MANIFEST.exists(), reason="corpus not built")
def test_committed_manifest_matches_config_and_stats():
    cfg = corpus.load_config()
    manifest = corpus.load_manifest(MANIFEST)
    stats = json.loads((ROOT / "corpus" / "stats.json").read_text(encoding="utf-8"))
    assert len({r["id"] for r in manifest}) == len(manifest)
    for r in manifest:
        assert REQUIRED <= r.keys(), r["id"]
        assert r["domain"] in cfg["domains"] and r["licence"].strip()
        assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) and re.fullmatch(r"[0-9a-f]{64}", r["sha256_normalised"])
    for domain, entry in stats["domains"].items():
        rs = [r for r in manifest if r["domain"] == domain]
        assert entry["docs"] == len(rs) and entry["chars"] == sum(r["chars"] for r in rs)
    hashes = (ROOT / "corpus" / "heldout_paragraphs.sha256").read_text().split()
    assert hashes == sorted(set(hashes))

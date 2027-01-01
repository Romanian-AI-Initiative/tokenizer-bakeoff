"""Tests for bakeoff.registry and for the committed tokenizers.yaml."""

from types import SimpleNamespace

import pytest
import yaml

from bakeoff import registry as reg
from bakeoff.adapters import ADAPTERS, load_adapter

COMMIT = "a" * 40
SHA256 = "b" * 64


def hf_entry(**overrides):
    e = {
        "name": "tok",
        "kind": "hf",
        "source": "org/tok",
        "revision": COMMIT,
        "status": "ready",
        "group": "multilingual",
        "licence": "apache-2.0",
    }
    return {k: v for k, v in {**e, **overrides}.items() if v is not None}


def doc(*entries, baselines=()):
    return {"version": 1, "baselines": list(baselines), "tokenizers": list(entries)}


def errors_for(*entries, **kw):
    return reg.validate(doc(*entries, **kw))


# --- The committed registry ------------------------------------------------------------------------


def test_committed_registry_is_valid():
    data = yaml.safe_load(reg.DEFAULT_PATH.read_text(encoding="utf-8"))
    assert reg.validate(data) == []
    r = reg.load_registry()
    assert r.baselines and all(r.get(b) for b in r.baselines)


def test_every_kind_has_an_adapter():
    assert set(reg.KIND_KEYS) == set(ADAPTERS)


def test_committed_reference_tokenizer_loads_offline():
    r = reg.load_registry()
    tok = load_adapter(r.spec("utf8-bytes"))
    assert tok.vocab_size == r.get("utf8-bytes")["vocab_size"]


def test_superbpe_coverage_profiles_keep_the_original_b_fit():
    r = reg.load_registry()
    name = "rai-superbpe-ro65-dh-b"
    original = r.get(name)["options"]
    assert original["revision"] == "2353d3d8527d4c0ed7d4f6f5e85eaa78da1bf663"
    assert "subfolder" not in original
    manifests = {original["sha256"]["manifest.json"]}
    for mode, size in (("unicode", 96512), ("reuse", 96000)):
        entry = r.get(f"{name}-{mode}")
        assert entry["status"] == "ready" and entry["vocab_size"] == size
        assert entry["entrypoint"] == "bakeoff.custom.rai_superbpe:load"
        opts = entry["options"]
        assert opts["repo"] == original["repo"]
        assert opts["revision"] == "657b5142be022168fb9cb010163883ca323859c1"
        assert opts["subfolder"] == f"variants/ro65-digits-hyphens-b-{mode}"
        for filename in ("stage1.json", "rules.tsv"):
            assert opts["sha256"][filename] == original["sha256"][filename]
        assert reg.SHA256_RE.fullmatch(opts["sha256"]["manifest.json"])
        manifests.add(opts["sha256"]["manifest.json"])
    assert len(manifests) == 3


def test_superbpe_unicode_regional_pins_the_v14_root():
    r = reg.load_registry()
    name = "rai-superbpe-ro65-dh-b"
    original = r.get(name)["options"]
    entry = r.get(f"{name}-unicode-regional")
    assert entry["status"] == "ready" and entry["vocab_size"] == 98_304
    assert entry["entrypoint"] == "bakeoff.custom.rai_superbpe:load"
    opts = entry["options"]
    assert opts["repo"] == original["repo"]
    assert opts["revision"] == "1c0b3c328aaf5511ea83e328bd99c0dac30a77ac"
    assert "subfolder" not in opts
    hashes = opts["sha256"]
    assert hashes["stage1.json"] == original["sha256"]["stage1.json"]
    for filename in ("rules.tsv", "manifest.json"):
        assert reg.SHA256_RE.fullmatch(hashes[filename])
        assert hashes[filename] != original["sha256"][filename]


def test_cli_validates(tmp_path, capsys):
    assert reg.main([]) == 0
    assert "tokenizers (" in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(doc(hf_entry(revision="main"))))
    assert reg.main([str(bad)]) == 1
    assert "must be pinned" in capsys.readouterr().err


# --- Validation ------------------------------------------------------------------------------------


def test_minimal_entries_of_every_kind_are_valid():
    assert (
        errors_for(
            hf_entry(name="a"),
            hf_entry(name="b", source="./local/dir", revision=None),
            hf_entry(name="c", kind="tokenizers_json", source=None, revision=None, path="./t.json"),
            hf_entry(name="d", kind="sentencepiece", source=None, revision=None, url="https://x/m", sha256=SHA256),
            hf_entry(name="e", kind="tokenizers_json", source=None, repo="o/r", repo_type="space", filename="t.json"),
            hf_entry(name="f", kind="tiktoken", source=None, revision=None, encoding="o200k_base"),
            hf_entry(name="g", kind="tiktoken", source=None, revision=None, path="./r.tiktoken", pattern=r"\w+"),
            hf_entry(name="h", kind="custom", source=None, revision=None, entrypoint="pkg.mod:load"),
            hf_entry(name="i", status="gated"),
            {"name": "j", "kind": "tokenizers_json", "status": "planned", "group": "reference", "licence": "unknown"},
            baselines=["a"],
        )
        == []
    )


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (hf_entry(revision="main"), "must be pinned"),
        (hf_entry(revision=None), "must be pinned"),
        (hf_entry(source="not a repo"), "neither a Hub repo id"),
        (hf_entry(name="Llama 3"), "name must be lower-case"),
        (hf_entry(kind="gguf"), "kind must be one of"),
        (hf_entry(status="maybe"), "status must be one of"),
        (hf_entry(group="other"), "group must be one of"),
        (hf_entry(licence=None), "licence is required"),
        (hf_entry(vocab_size=0), "vocab_size must be a positive integer"),
        (hf_entry(revison=COMMIT), "unknown keys"),
        (hf_entry(trust_remote_code="yes"), "trust_remote_code"),
        (hf_entry(kind="tokenizers_json", source=None, revision=None), "exactly one of path, url or repo"),
        (hf_entry(kind="tokenizers_json", source=None, revision=None, url="https://x/t.json"), "pinned with sha256"),
        (
            hf_entry(kind="tokenizers_json", source=None, revision=None, url="http://x/t.json", sha256=SHA256),
            "https://",
        ),
        (hf_entry(kind="tokenizers_json", source=None, revision=None, path="t.json", sha256="abc"), "64 lower-case"),
        (hf_entry(kind="tokenizers_json", source=None, repo="o/r", filename="t.json", revision="main"), "pinned"),
        (hf_entry(kind="tokenizers_json", source=None, repo="o/r"), "needs filename"),
        (hf_entry(kind="tokenizers_json", source=None, path="t.json"), "revision applies only to a repo"),
        (hf_entry(kind="tiktoken", source=None, revision=None, path="r.tiktoken"), "pattern"),
        (hf_entry(kind="tiktoken", source=None, revision=None, encoding="o200k_base", pattern="x"), "no file keys"),
        (hf_entry(kind="custom", source=None, revision=None, entrypoint="pkg.mod"), "entrypoint"),
        (
            hf_entry(kind="custom", source=None, revision=None, entrypoint="pkg.mod:load", status="gated"),
            "only Hub sources can be gated",
        ),
    ],
)
def test_bad_entries_are_rejected(entry, message):
    errors = errors_for(entry)
    assert any(message in e for e in errors), errors


def test_registry_level_errors():
    assert any("duplicate names" in e for e in errors_for(hf_entry(), hf_entry()))
    assert any("baseline 'nope'" in e for e in errors_for(hf_entry(), baselines=["nope"]))
    assert any("version must be 1" in e for e in reg.validate({**doc(hf_entry()), "version": 2}))
    assert any("non-empty list" in e for e in reg.validate({"version": 1, "tokenizers": []}))
    assert reg.validate([]) != []


# --- Loading and selection -------------------------------------------------------------------------


@pytest.fixture
def small_registry(tmp_path):
    entries = [
        hf_entry(name="open"),
        hf_entry(name="locked", status="gated"),
        {"name": "later", "kind": "tokenizers_json", "status": "planned", "group": "reference", "licence": "x"},
        hf_entry(name="mine", kind="tokenizers_json", source=None, revision=None, path="./out/tokenizer.json"),
    ]
    path = tmp_path / "tokenizers.yaml"
    path.write_text(yaml.safe_dump(doc(*entries, baselines=["open"])))
    return reg.load_registry(path)


def test_select(small_registry):
    assert [e["name"] for e in small_registry.select()] == ["open", "mine"]
    assert [e["name"] for e in small_registry.select(include_gated=True)] == ["open", "locked", "mine"]
    assert [e["name"] for e in small_registry.select(["locked"])] == ["locked"]
    with pytest.raises(ValueError, match="planned"):
        small_registry.select(["later"])
    with pytest.raises(KeyError):
        small_registry.get("missing")


def test_spec_resolves_local_paths(small_registry, tmp_path):
    assert small_registry.spec("mine")["path"] == str((tmp_path / "out" / "tokenizer.json").resolve())
    assert small_registry.spec("open")["source"] == "org/tok"


def test_load_registry_raises_with_every_error(tmp_path):
    path = tmp_path / "tokenizers.yaml"
    path.write_text(yaml.safe_dump(doc(hf_entry(revision="main"), hf_entry(name="b", group="?"))))
    with pytest.raises(reg.RegistryError) as exc:
        reg.load_registry(path)
    assert len(exc.value.errors) == 2


# --- verify, against a fake Hub --------------------------------------------------------------------


def test_verify_reports_mismatches(tmp_path, monkeypatch):
    import huggingface_hub

    hub = {
        "org/moved": SimpleNamespace(sha="c" * 40, gated=False, card_data={"license": "apache-2.0"}),
        "org/now-gated": SimpleNamespace(sha=COMMIT, gated="manual", card_data={"license": "apache-2.0"}),
        "org/relicensed": SimpleNamespace(sha=COMMIT, gated=False, card_data={"license": "mit"}),
        "org/fine": SimpleNamespace(sha=COMMIT, gated=False, card_data={"license": "apache-2.0"}),
    }

    class FakeApi:
        def repo_info(self, repo, revision=None, repo_type=None):
            if repo not in hub:
                raise RuntimeError("404")
            return hub[repo]

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    entries = [hf_entry(name=r.split("/")[1], source=r) for r in [*hub, "org/missing"]]
    entries.append(
        hf_entry(name="bytes", kind="custom", source=None, revision=None, entrypoint="bakeoff.custom.utf8_bytes:load")
    )
    entries[-1]["vocab_size"] = 300  # wrong on purpose
    path = tmp_path / "tokenizers.yaml"
    path.write_text(yaml.safe_dump(doc(*entries)))
    r = reg.load_registry(path)

    problems = reg.verify(r, names=[e["name"] for e in entries if e["name"] != "bytes"], load=False)
    joined = "\n".join(problems)
    assert "moved: revision resolves to" in joined
    assert "now-gated: the Hub says gated=manual" in joined
    assert "relicensed: licence on the Hub is 'mit'" in joined
    assert "missing: cannot read org/missing" in joined
    assert "fine:" not in joined
    assert reg.verify(r, names=["bytes"]) == ["bytes: vocab_size is 256, registry says 300"]

"""Tests for bakeoff.custom.roen_entity, offline: a stand-in clitics.py replaces Kamvia's."""

import json
import shutil

import pytest
from conftest import EOT

from bakeoff.adapters import load_adapter, sha256_file
from bakeoff.custom import roen_entity

COMMIT = "f" * 40

# Same interface as roen_tokenizer/clitics.py: Inventory.load and EntityTokenizer(tok, inv).
FAKE_CLITICS = """
import json
from dataclasses import dataclass


@dataclass
class Inventory:
    codepoints: bool

    @classmethod
    def load(cls, path):
        return cls(json.loads(open(path, encoding="utf-8").read())["codepoints"])


class EntityTokenizer:
    def __init__(self, tokenizer, inventory):
        self.tok, self.inv = tokenizer, inventory

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)
"""


@pytest.fixture
def fake_roen(tmp_path, bpe_json, monkeypatch):
    """Files of a fake roen checkout, served by a fetch_file stand-in that checks the pinned hashes."""
    files = {"clitics.py": tmp_path / "clitics.py", "entities.json": tmp_path / "entities.json"}
    files["clitics.py"].write_text(FAKE_CLITICS)
    files["entities.json"].write_text(json.dumps({"codepoints": True}))
    files["tokenizer.json"] = tmp_path / "tokenizer.json"
    shutil.copy(bpe_json, files["tokenizer.json"])
    sha = {name: sha256_file(p) for name, p in files.items()}
    urls = []

    def fake_fetch(*, url, sha256):
        urls.append(url)
        local = files[url.rsplit("/", 1)[1]]
        assert sha256_file(local) == sha256
        return local, {}

    monkeypatch.setattr(roen_entity, "fetch_file", fake_fetch)
    return sha, urls


def test_load_fetches_pinned_files_and_round_trips(fake_roen):
    sha, urls = fake_roen
    tok = roen_entity.load(COMMIT, "roen-ent-64k", sha)
    assert urls == [
        f"https://raw.githubusercontent.com/Kamvia/roen/{COMMIT}/roen_tokenizer/clitics.py",
        f"https://raw.githubusercontent.com/Kamvia/roen/{COMMIT}/models/roen-ent-64k/tokenizer.json",
        f"https://raw.githubusercontent.com/Kamvia/roen/{COMMIT}/models/roen-ent-64k/entities.json",
    ]
    assert tok.provenance["revision"] == COMMIT and tok.provenance["files"] == sha
    text = f"Ștefan s-a dus într-o zi. {EOT}"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    # With code-point units, a literal special-token string in a document is ordinary text.
    assert tok._ent.tok.token_to_id(EOT) not in ids


def test_load_via_registry_entrypoint(fake_roen):
    sha, _ = fake_roen
    spec = {
        "name": "roen-ent-64k",
        "kind": "custom",
        "entrypoint": "bakeoff.custom.roen_entity:load",
        "options": {"commit": COMMIT, "model": "roen-ent-64k", "sha256": sha},
    }
    tok = load_adapter(spec)
    assert tok.kind == "custom" and tok.provenance["revision"] == COMMIT
    assert tok.decode(tok.encode("mi-l dă")) == "mi-l dă"


def test_every_file_must_be_pinned(fake_roen):
    sha, _ = fake_roen
    with pytest.raises(ValueError, match=r"entities\.json"):
        roen_entity.load(COMMIT, "roen-ent-64k", {k: v for k, v in sha.items() if k != "entities.json"})


def test_pinned_module_is_imported_once(fake_roen):
    sha, _ = fake_roen
    a = roen_entity.load(COMMIT, "roen-ent-64k", sha)
    b = roen_entity.load(COMMIT, "roen-ent-64k", sha)
    assert type(a._ent) is type(b._ent)

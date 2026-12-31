"""Tokenizer adapters: one small interface for every tokenizer format the bake-off runs.

Every adapter counts raw text the same way:

- no BOS/EOS or any other special token is added;
- literal special-token strings in the text (a web page that contains "<|endoftext|>") are
  encoded as ordinary text, never as the special token;
- nothing is truncated, whatever the tokenizer's model_max_length;
- decode applies no clean-up of its own (no skipped special tokens, no space clean-up), so
  `decode(encode(x)) == x` tests the tokenizer, not the adapter.

Adapters never normalise: the harness decides which text variant a tokenizer sees.

Kinds: `hf` (transformers AutoTokenizer), `tokenizers_json` (a raw tokenizer.json),
`sentencepiece` (a .model file), `tiktoken` (a named encoding or a .tiktoken ranks file) and
`custom` (any object with encode/decode/vocab_size, loaded from a "module:factory" entry point).
`load_adapter(spec)` builds one from a registry entry.
"""

from __future__ import annotations

import fnmatch
import hashlib
import importlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TokenizerAdapter(Protocol):
    """What the harness needs from a tokenizer."""

    name: str
    kind: str
    vocab_size: int  # every id the tokenizer can emit, special and added tokens included
    provenance: dict[str, Any]  # source, revision and file hashes, copied into every result

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    # Optional, for the metrics (bakeoff.metrics falls back to "none"):
    #   unk_ids: frozenset[int]            ids that stand for unknown text ([UNK], <unk>)
    #   special_tokens() -> list[str]      special and added tokens (chat, tool, infilling markers)


# --- Files and provenance --------------------------------------------------------------------------

# Files a tokenizer can need on the Hugging Face Hub. Model weights never match, so loading a
# tokenizer never downloads a model.
HF_TOKENIZER_PATTERNS = ("*.json", "*.model", "*.txt", "*.tiktoken", "*.vocab")

# Short texts on which an `hf` tokenizer must agree with its own files (HFAdapter.disagreements):
# diacritics and cedillas, capitals, numbers, blank lines, runs of spaces and tabs, CRLF, code.
CONSISTENCY_PROBES = (
    "Ștefan cel Mare și-a luat cartea. ÎNTR-O ZI, Ţara a plătit 1.570,04 lei pe 03/09/2031.",
    "Primul paragraf.\n\nAl doilea,  cu două spații\tși un tab.\r\nLinie nouă: x = f(y)  # cod",
    "  spații la început, NBSP\u00a0aici și la sfârșit  ",
)
WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.onnx", "*.h5", "*.msgpack")


def cache_dir() -> Path:
    """Where URL downloads are kept: $BAKEOFF_CACHE, else ~/.cache/tokenizer-bakeoff."""
    return Path(os.environ.get("BAKEOFF_CACHE") or Path.home() / ".cache" / "tokenizer-bakeoff")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path, patterns: Sequence[str] = HF_TOKENIZER_PATTERNS) -> dict[str, str]:
    """SHA-256 of every file under `root` that matches `patterns`, keyed by relative POSIX path."""
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and not rel.startswith(".") and any(fnmatch.fnmatch(rel, pat) for pat in patterns):
            out[rel] = sha256_file(p)
    return out


def _local_provenance(path: Path) -> dict[str, Any]:
    return {"source": str(path), "revision": None, "files": {path.name: sha256_file(path)}}


def _snapshot_revision(path: Path, depth: int = 0) -> str | None:
    """The commit of a Hub cache path (.../snapshots/<commit>/<file>), `depth` levels below the snapshot."""
    snap = path
    for _ in range(depth):
        snap = snap.parent
    return snap.name if snap.parent.name == "snapshots" else None


def fetch_file(
    *,
    path: str | os.PathLike | None = None,
    url: str | None = None,
    repo: str | None = None,
    repo_type: str | None = None,
    filename: str | None = None,
    revision: str | None = None,
    sha256: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve one tokenizer file from exactly one of: a local `path`, a `url`, or a Hub `repo` + `filename`.

    `repo_type` is "model" (the default), "space" or "dataset". Returns the local path and its
    provenance. A `url` must be pinned with `sha256` (its content could change); the error for a
    missing or wrong hash gives the actual one. `sha256` is checked for every source when given.
    """
    if sum(x is not None for x in (path, url, repo)) != 1:
        raise ValueError("give exactly one of path, url or repo")
    rev = None
    if path is not None:
        local, source = Path(path), str(path)
        if not local.is_file():
            raise FileNotFoundError(f"no such tokenizer file: {local}")
    elif url is not None:
        local, source = _download(url, sha256), url
    else:
        if not filename:
            raise ValueError(f"repo {repo!r} needs a filename")
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(repo, filename, revision=revision, repo_type=repo_type))
        source = f"{repo_type + 's/' if repo_type and repo_type != 'model' else ''}{repo}/{filename}"
        rev = _snapshot_revision(local, depth=len(Path(filename).parts)) or revision
    digest = sha256_file(local)
    if url is not None and sha256 is None:
        raise ValueError(f"url sources must be pinned: add sha256: {digest} (for {url})")
    if sha256 is not None and digest != sha256:
        raise ValueError(f"sha256 mismatch for {source}: expected {sha256}, got {digest}")
    return local, {"source": source, "revision": rev, "files": {local.name: digest}}


def _download(url: str, sha256: str | None) -> Path:
    """Download `url` into the cache once; a cached copy is reused only if it matches `sha256`."""
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    dest = cache_dir() / "downloads" / key / (Path(url.split("?", 1)[0]).name or "file")
    if dest.is_file() and sha256 is not None and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent)
    try:
        # URLs come from reviewed registry entries and are pinned by sha256.
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            shutil.copyfileobj(resp, out)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


# --- Adapters --------------------------------------------------------------------------------------

_MARKER = re.compile(r"^<[^<>\s]+>$|^\[[A-Z_]+\]$")


def _unk_ids(tok: Any) -> frozenset[int]:
    """The unknown-token id of a `tokenizers` Tokenizer, if its model has one."""
    model = json.loads(tok.to_str()).get("model", {})
    if isinstance(model.get("unk_token"), str) and (i := tok.token_to_id(model["unk_token"])) is not None:
        return frozenset({i})
    if isinstance(model.get("unk_id"), int):
        return frozenset({model["unk_id"]})
    return frozenset()


class _Base:
    kind = ""

    def __init__(self, name: str, provenance: dict[str, Any]):
        self.name = name
        self.provenance = {"kind": self.kind, **provenance}
        self.vocab_size = 0
        self.unk_ids: frozenset[int] = frozenset()

    def special_tokens(self) -> list[str]:
        return []

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, vocab_size={self.vocab_size})"


class HFAdapter(_Base):
    """A transformers AutoTokenizer from a Hub repo (pinned by `revision`) or a local directory.

    From the Hub, only tokenizer and config files are downloaded (HF_TOKENIZER_PATTERNS), never
    weights. `trust_remote_code` runs the repo's Python code, so a registry entry that sets it
    needs review.
    """

    kind = "hf"

    def __init__(self, name: str, source: str, revision: str | None = None, trust_remote_code: bool = False):
        from transformers import AutoTokenizer

        local = Path(source)
        if local.is_dir():
            rev = revision
        else:
            from huggingface_hub import snapshot_download

            patterns = [*HF_TOKENIZER_PATTERNS, *(["*.py"] if trust_remote_code else [])]
            local = Path(snapshot_download(source, revision=revision, allow_patterns=patterns))
            rev = _snapshot_revision(local) or revision
        super().__init__(name, {"source": source, "revision": rev, "files": hash_tree(local)})
        self._dir = local
        self._tok = AutoTokenizer.from_pretrained(str(local), trust_remote_code=trust_remote_code)
        self._tok.model_max_length = 1 << 62  # counting only: never warn about or truncate long documents
        self.vocab_size = len(self._tok)
        unk = getattr(self._tok, "unk_token_id", None)
        self.unk_ids = frozenset() if unk is None else frozenset({unk})

    def special_tokens(self) -> list[str]:
        added = {t.content for t in self._tok.added_tokens_decoder.values()}
        return sorted(added | set(self._tok.all_special_tokens))

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False, split_special_tokens=True, truncation=False))

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def disagreements(self, texts: Sequence[str] = CONSISTENCY_PROBES) -> list[str]:
        """Where transformers' tokenizer differs from the tokenizer files in its own snapshot.

        transformers 5 rebuilds some tokenizers from their class instead of loading tokenizer.json
        as it is, and can drop a normalizer or split added tokens (LLMic, Salamandra and umT5 did).
        Compares ids with tokenizer.json and, as ids may be offset (XLM-R), token counts with any
        SentencePiece .model file. Empty when they agree; the registry entry should otherwise
        load the original file with kind tokenizers_json or sentencepiece.
        """
        from tokenizers import Tokenizer

        out = []
        if (tj := self._dir / "tokenizer.json").is_file():
            raw = Tokenizer.from_file(str(tj))
            raw.encode_special_tokens = True
            raw.no_truncation()
            raw.no_padding()
            bad = [i for i, t in enumerate(texts) if self.encode(t) != raw.encode(t, add_special_tokens=False).ids]
            if bad:
                out.append(f"transformers and tokenizer.json give different ids on probe texts {bad}")
        for model in sorted(self._dir.glob("*.model")):
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=str(model))
            bad = [i for i, t in enumerate(texts) if len(self.encode(t)) != len(sp.encode(t))]
            if bad:
                out.append(f"transformers and {model.name} give different token counts on probe texts {bad}")
        return out


class TokenizersJSONAdapter(_Base):
    """A raw Hugging Face `tokenizers` file (tokenizer.json), as it is: no transformers config."""

    kind = "tokenizers_json"

    def __init__(self, name: str, path: str | os.PathLike, provenance: dict[str, Any] | None = None):
        from tokenizers import Tokenizer

        path = Path(path)
        super().__init__(name, provenance or _local_provenance(path))
        self._tok = Tokenizer.from_file(str(path))
        self._tok.encode_special_tokens = True  # literal "<|endoftext|>" in a document is text
        self._tok.no_truncation()
        self.vocab_size = self._tok.get_vocab_size(with_added_tokens=True)
        self.unk_ids = _unk_ids(self._tok)

    def special_tokens(self) -> list[str]:
        return sorted(t.content for t in self._tok.get_added_tokens_decoder().values())

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False)


class SentencePieceAdapter(_Base):
    """A SentencePiece .model file, with the normalisation rules stored in it."""

    kind = "sentencepiece"

    def __init__(self, name: str, path: str | os.PathLike, provenance: dict[str, Any] | None = None):
        import sentencepiece as spm

        path = Path(path)
        super().__init__(name, provenance or _local_provenance(path))
        self._sp = spm.SentencePieceProcessor(model_file=str(path))
        self.vocab_size = self._sp.get_piece_size()
        unk = self._sp.unk_id()
        self.unk_ids = frozenset({unk}) if unk >= 0 else frozenset()

    def special_tokens(self) -> list[str]:
        """Control and unknown pieces, and user-defined ones written like markers (<start_of_turn>)."""
        sp, out = self._sp, []
        for i in range(self.vocab_size):
            piece = sp.id_to_piece(i)
            if sp.is_control(i) or sp.is_unknown(i) or (_MARKER.match(piece) and not sp.is_byte(i)):
                out.append(piece)
        return sorted(out)

    def encode(self, text: str) -> list[int]:
        return self._sp.encode(text, add_bos=False, add_eos=False)

    def decode(self, ids: Sequence[int]) -> str:
        return self._sp.decode(list(ids))


class TiktokenAdapter(_Base):
    """A tiktoken encoding: a named one (`encoding: o200k_base`) or a ranks file with its split `pattern`."""

    kind = "tiktoken"

    def __init__(
        self,
        name: str,
        encoding: str | None = None,
        path: str | os.PathLike | None = None,
        pattern: str | None = None,
        special_tokens: Mapping[str, int] | None = None,
        provenance: dict[str, Any] | None = None,
    ):
        import tiktoken

        if (encoding is None) == (path is None):
            raise ValueError("tiktoken: give exactly one of encoding or path")
        if encoding is not None:
            enc = tiktoken.get_encoding(encoding)
            prov = {"source": f"tiktoken:{encoding}", "revision": tiktoken.__version__, "files": {}}
        else:
            if not pattern:
                raise ValueError("tiktoken: a ranks file needs its pre-tokenisation pattern")
            from tiktoken.load import load_tiktoken_bpe

            path = Path(path)
            ranks = load_tiktoken_bpe(str(path))
            enc = tiktoken.Encoding(
                name, pat_str=pattern, mergeable_ranks=ranks, special_tokens=dict(special_tokens or {})
            )
            prov = _local_provenance(path)
        super().__init__(name, provenance or prov)
        self._enc = enc
        self.vocab_size = enc.n_vocab

    def special_tokens(self) -> list[str]:
        return sorted(self._enc.special_tokens_set)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)  # special-token strings are ordinary text here

    def decode(self, ids: Sequence[int]) -> str:
        return self._enc.decode(list(ids))


class CustomAdapter(_Base):
    """Any tokenizer built by a factory, given as "package.module:factory" plus keyword options.

    The factory returns an object with encode(text) -> list[int], decode(ids) -> str and an int
    vocab_size. It must follow the same counting rules as the other adapters (no special tokens,
    no truncation).
    """

    kind = "custom"

    def __init__(self, name: str, entrypoint: str, options: Mapping[str, Any] | None = None):
        module, sep, attr = entrypoint.partition(":")
        if not sep or not module or not attr:
            raise ValueError(f"custom entrypoint must look like 'package.module:factory', got {entrypoint!r}")
        obj = getattr(importlib.import_module(module), attr)(**dict(options or {}))
        missing = [m for m in ("encode", "decode") if not callable(getattr(obj, m, None))]
        if missing or not isinstance(getattr(obj, "vocab_size", None), int):
            raise TypeError(f"{entrypoint} must return an object with encode, decode and an int vocab_size")
        prov = {"source": entrypoint, "revision": None, "files": {}, "options": dict(options or {})}
        prov.update(getattr(obj, "provenance", {}))
        super().__init__(name, prov)
        self._obj = obj
        self.vocab_size = obj.vocab_size
        self.unk_ids = frozenset(getattr(obj, "unk_ids", ()))

    def special_tokens(self) -> list[str]:
        fn = getattr(self._obj, "special_tokens", None)
        return sorted(fn()) if callable(fn) else []

    def encode(self, text: str) -> list[int]:
        return [int(i) for i in self._obj.encode(text)]

    def decode(self, ids: Sequence[int]) -> str:
        return self._obj.decode(list(ids))


# --- Registry entry -> adapter ---------------------------------------------------------------------

ADAPTERS = {
    cls.kind: cls for cls in (HFAdapter, TokenizersJSONAdapter, SentencePieceAdapter, TiktokenAdapter, CustomAdapter)
}
_FILE_KEYS = ("path", "url", "repo", "repo_type", "filename", "revision", "sha256")


def load_adapter(spec: Mapping[str, Any]) -> TokenizerAdapter:
    """Build an adapter from a registry entry (a mapping with at least `name` and `kind`).

    hf:              source (Hub repo id or local dir), revision, trust_remote_code
    tokenizers_json: one of path | url + sha256 | repo + filename (+ revision)
    sentencepiece:   as tokenizers_json
    tiktoken:        encoding, or a file as above plus pattern and special_tokens
    custom:          entrypoint ("package.module:factory"), options
    """
    kind, name = spec.get("kind"), spec.get("name")
    if kind not in ADAPTERS:
        raise ValueError(f"{name!r}: unknown kind {kind!r}; expected one of {sorted(ADAPTERS)}")
    if not name:
        raise ValueError("every tokenizer needs a name")
    if kind == "hf":
        return HFAdapter(name, spec["source"], spec.get("revision"), bool(spec.get("trust_remote_code", False)))
    if kind == "custom":
        return CustomAdapter(name, spec["entrypoint"], spec.get("options"))
    if kind == "tiktoken" and spec.get("encoding"):
        return TiktokenAdapter(name, encoding=spec["encoding"])
    local, prov = fetch_file(**{k: spec[k] for k in _FILE_KEYS if spec.get(k) is not None})
    if kind == "tiktoken":
        return TiktokenAdapter(
            name, path=local, pattern=spec.get("pattern"), special_tokens=spec.get("special_tokens"), provenance=prov
        )
    return ADAPTERS[kind](name, local, provenance=prov)

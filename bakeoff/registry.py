"""The candidate registry, tokenizers.yaml: load it, validate it, choose what a run includes.

    python -m bakeoff.registry            # validate the schema (what CI runs; no network)
    python -m bakeoff.registry --verify   # also check each entry on the Hub and load the ready ones

An entry names one tokenizer: how to load it (the keys of bakeoff.adapters.load_adapter for its
kind), its licence, group and status. Status is one of:

    ready    anyone can load it; pinned to a Hub commit, or to a URL plus its sha256
    gated    pinned, but the Hub needs a token and an accepted licence; runs only when asked for
    planned  not available yet (to be trained here, or not released); needs no source

Every source is pinned so a result can always be traced to the exact tokenizer files. --verify
downloads tokenizer files only, never model weights, and never touches gated repos' files.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "tokenizers.yaml"

STATUSES = ("ready", "gated", "planned")
GROUPS = ("ro-native", "european", "multilingual", "reference")
REPO_TYPES = ("model", "space", "dataset")

COMMON_KEYS = {"name", "kind", "status", "group", "licence", "vocab_size", "homepage", "notes"}
FILE_KEYS = {"path", "url", "repo", "repo_type", "filename", "revision", "sha256"}
KIND_KEYS = {
    "hf": {"source", "revision", "trust_remote_code"},
    "tokenizers_json": FILE_KEYS,
    "sentencepiece": FILE_KEYS,
    "tiktoken": FILE_KEYS | {"encoding", "pattern", "special_tokens"},
    "custom": {"entrypoint", "options"},
}

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HUB_ID_RE = re.compile(r"^[\w-][\w.-]*/[\w.-]+$")
ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
LOCAL_PREFIXES = ("./", "../", "/")


class RegistryError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("invalid tokenizer registry:\n  " + "\n  ".join(errors))
        self.errors = errors


# --- Validation ------------------------------------------------------------------------------------


def _pinned_commit(e: dict, what: str) -> list[str]:
    if COMMIT_RE.match(str(e.get("revision", ""))):
        return []
    return [f"{what} must be pinned: revision must be a full 40-character commit hash"]


def _check_hf(e: dict) -> list[str]:
    src = e.get("source")
    if not isinstance(src, str) or not src:
        return ["hf needs source: a Hub repo id (org/name) or a local directory starting with ./"]
    errs = []
    if src.startswith(LOCAL_PREFIXES):
        pass
    elif HUB_ID_RE.match(src):
        errs += _pinned_commit(e, "a Hub source")
    else:
        errs.append(f"source {src!r} is neither a Hub repo id (org/name) nor a local path starting with ./")
    if not isinstance(e.get("trust_remote_code", False), bool):
        errs.append("trust_remote_code must be true or false")
    return errs


def _check_file(e: dict) -> list[str]:
    given = [k for k in ("path", "url", "repo") if e.get(k) is not None]
    if len(given) != 1:
        return [f"give exactly one of path, url or repo (got {', '.join(given) or 'none'})"]
    errs = []
    sha = e.get("sha256")
    if sha is not None and not SHA256_RE.match(str(sha)):
        errs.append("sha256 must be 64 lower-case hex characters")
    if given == ["url"]:
        if not str(e["url"]).startswith("https://"):
            errs.append("url must start with https://")
        if sha is None:
            errs.append("a url source must be pinned with sha256")
    if given == ["repo"]:
        if not HUB_ID_RE.match(str(e["repo"])):
            errs.append(f"repo {e['repo']!r} is not a Hub repo id (org/name)")
        if not e.get("filename"):
            errs.append("a repo source needs filename")
        if e.get("repo_type", "model") not in REPO_TYPES:
            errs.append(f"repo_type must be one of {list(REPO_TYPES)}")
        errs += _pinned_commit(e, "a repo source")
    else:
        errs += [f"{k} applies only to a repo source" for k in ("repo_type", "filename", "revision") if k in e]
    return errs


def _check_tiktoken(e: dict) -> list[str]:
    if e.get("encoding") is not None:
        if extra := sorted(k for k in FILE_KEYS | {"pattern", "special_tokens"} if k in e):
            return [f"a named encoding takes no file keys, got {extra}"]
        return [] if isinstance(e["encoding"], str) else ["encoding must be a string"]
    errs = _check_file(e)
    if not e.get("pattern"):
        errs.append("a tiktoken ranks file needs its pre-tokenisation pattern")
    specials = e.get("special_tokens", {})
    if not isinstance(specials, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) for k, v in specials.items()
    ):
        errs.append("special_tokens must map strings to integer ids")
    return errs


def _check_custom(e: dict) -> list[str]:
    errs = []
    if not ENTRYPOINT_RE.match(str(e.get("entrypoint", ""))):
        errs.append("custom needs entrypoint: 'package.module:factory'")
    if not isinstance(e.get("options", {}), dict):
        errs.append("options must be a mapping")
    return errs


SOURCE_CHECKS: dict[str, Callable[[dict], list[str]]] = {
    "hf": _check_hf,
    "tokenizers_json": _check_file,
    "sentencepiece": _check_file,
    "tiktoken": _check_tiktoken,
    "custom": _check_custom,
}


def _check_entry(e: dict) -> list[str]:
    errs = []
    name, kind, status = e.get("name"), e.get("kind"), e.get("status")
    if not isinstance(name, str) or not NAME_RE.match(name):
        errs.append("name must be lower-case letters, digits, '.', '_' or '-' (it names results/<name>/)")
    if kind not in KIND_KEYS:
        return [*errs, f"kind must be one of {sorted(KIND_KEYS)}, got {kind!r}"]
    if status not in STATUSES:
        errs.append(f"status must be one of {list(STATUSES)}, got {status!r}")
    if e.get("group") not in GROUPS:
        errs.append(f"group must be one of {list(GROUPS)}, got {e.get('group')!r}")
    if not isinstance(e.get("licence"), str) or not e["licence"].strip():
        errs.append("licence is required (write 'unknown' if it is)")
    vocab = e.get("vocab_size")
    if vocab is not None and (not isinstance(vocab, int) or isinstance(vocab, bool) or vocab <= 0):
        errs.append("vocab_size must be a positive integer")
    if unknown := sorted(set(e) - COMMON_KEYS - KIND_KEYS[kind]):
        errs.append(f"unknown keys for kind {kind}: {unknown}")
    if status == "planned":
        return errs
    errs += SOURCE_CHECKS[kind](e)
    if status == "gated" and not (kind == "hf" or e.get("repo")):
        errs.append("only Hub sources can be gated")
    return errs


def validate(data: Any) -> list[str]:
    """Every problem with a parsed tokenizers.yaml, as readable messages; empty if it is valid."""
    if not isinstance(data, dict):
        return ["the top level must be a mapping with version, baselines and tokenizers"]
    errors = []
    if unknown := sorted(set(data) - {"version", "baselines", "tokenizers"}):
        errors.append(f"unknown top-level keys: {unknown}")
    if data.get("version") != 1:
        errors.append("version must be 1")
    entries = data.get("tokenizers")
    if not isinstance(entries, list) or not entries:
        return [*errors, "tokenizers must be a non-empty list"]
    names = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            errors.append(f"tokenizers[{i}]: must be a mapping")
            continue
        where = e["name"] if isinstance(e.get("name"), str) else f"tokenizers[{i}]"
        errors += [f"{where}: {msg}" for msg in _check_entry(e)]
        names.append(e.get("name"))
    if dups := sorted({n for n in names if isinstance(n, str) and names.count(n) > 1}):
        errors.append(f"duplicate names: {dups}")
    baselines = data.get("baselines", [])
    if not isinstance(baselines, list):
        errors.append("baselines must be a list of tokenizer names")
    else:
        errors += [f"baseline {b!r} is not a tokenizer in the registry" for b in baselines if b not in names]
    return errors


# --- Loading and selection -------------------------------------------------------------------------


@dataclass
class Registry:
    tokenizers: list[dict[str, Any]]
    baselines: list[str]
    root: Path  # local paths in entries are relative to the registry file's directory

    def get(self, name: str) -> dict[str, Any]:
        for e in self.tokenizers:
            if e["name"] == name:
                return e
        raise KeyError(f"no tokenizer named {name!r} in the registry")

    def select(self, names: Sequence[str] | None = None, include_gated: bool = False) -> list[dict[str, Any]]:
        """The entries a run includes: exactly `names` if given, else every ready one (plus gated if asked)."""
        if names:
            chosen = [self.get(n) for n in names]
            if planned := [e["name"] for e in chosen if e["status"] == "planned"]:
                raise ValueError(f"not available yet (status planned): {planned}")
            return chosen
        allowed = {"ready", "gated"} if include_gated else {"ready"}
        return [e for e in self.tokenizers if e["status"] in allowed]

    def spec(self, name: str) -> dict[str, Any]:
        """The entry ready for bakeoff.adapters.load_adapter, with local paths resolved."""
        e = dict(self.get(name))
        for key in ("path", "source"):
            if isinstance(e.get(key), str) and e[key].startswith(("./", "../")):
                e[key] = str((self.root / e[key]).resolve())
        return e


def load_registry(path: str | Path = DEFAULT_PATH) -> Registry:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if errors := validate(data):
        raise RegistryError(errors)
    return Registry(tokenizers=data["tokenizers"], baselines=list(data.get("baselines", [])), root=path.parent)


# --- Verification against the Hub (network; maintainers, not CI) -----------------------------------


def _hub_target(e: dict) -> tuple[str, str, str] | None:
    """(repo id, repo type, revision) of an entry that comes from the Hub, else None.

    A custom entry counts when its options name a Hub repo and revision (rost-tok, rai-superbpe).
    """
    if e["kind"] == "hf" and HUB_ID_RE.match(e["source"]) and not e["source"].startswith(LOCAL_PREFIXES):
        return e["source"], "model", e["revision"]
    if e.get("repo"):
        return e["repo"], e.get("repo_type", "model"), e["revision"]
    opts = e.get("options") or {}
    if e["kind"] == "custom" and opts.get("repo") and opts.get("revision"):
        return opts["repo"], opts.get("repo_type", "model"), opts["revision"]
    return None


def verify(registry: Registry, names: Sequence[str] | None = None, load: bool = True) -> list[str]:
    """Problems found by checking entries on the Hub and loading the ready ones; empty if none.

    Checks that the pinned revision exists, that `gated` matches the Hub, and that the licence
    matches the model card's; then loads each ready entry and compares vocab_size.
    """
    from huggingface_hub import HfApi

    from bakeoff.adapters import HFAdapter, load_adapter

    api, problems = HfApi(), []
    entries = [registry.get(n) for n in names] if names else registry.tokenizers
    for e in entries:
        name = e["name"]
        if e["status"] == "planned":
            continue
        if target := _hub_target(e):
            repo, repo_type, revision = target
            try:
                info = api.repo_info(repo, revision=revision, repo_type=repo_type)
            except Exception as exc:  # any Hub failure (404, auth, network) is one problem; check the rest
                problems.append(f"{name}: cannot read {repo}@{revision} on the Hub ({type(exc).__name__})")
                continue
            if info.sha != revision:
                problems.append(f"{name}: revision resolves to {info.sha}, not {revision}")
            gated = bool(getattr(info, "gated", False))
            if gated != (e["status"] == "gated"):
                problems.append(f"{name}: the Hub says gated={getattr(info, 'gated', False)}, status is {e['status']}")
            card = getattr(info, "card_data", None)
            hub_licence = card.get("license") if card else None
            # A copy's entry names both licences ("gemma (... card says cc-by-nc-4.0)"); either may match.
            if hub_licence and hub_licence.lower() not in re.split(r"[\s(),;]+", e["licence"].lower()):
                problems.append(f"{name}: licence on the Hub is {hub_licence!r}, registry says {e['licence']!r}")
        if load and e["status"] == "ready":
            try:
                tok = load_adapter(registry.spec(name))
            except Exception as exc:  # any load failure is one problem; check the rest
                problems.append(f"{name}: cannot load ({type(exc).__name__}: {exc})")
                continue
            if e.get("vocab_size") != tok.vocab_size:
                problems.append(f"{name}: vocab_size is {tok.vocab_size}, registry says {e.get('vocab_size')}")
            if isinstance(tok, HFAdapter):
                problems += [f"{name}: {m}" for m in tok.disagreements()]
    return problems


# --- CLI -------------------------------------------------------------------------------------------


def _table(registry: Registry) -> str:
    rows = [("name", "status", "group", "kind", "vocab", "licence")]
    for e in registry.tokenizers:
        vocab = f"{e['vocab_size']:,}" if e.get("vocab_size") else "?"
        rows.append((e["name"], e["status"], e["group"], e["kind"], vocab, e["licence"]))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--verify", action="store_true", help="check entries on the Hub and load the ready ones")
    ap.add_argument("--no-load", action="store_true", help="with --verify: Hub metadata only, no downloads")
    ap.add_argument("--only", nargs="+", default=None, metavar="NAME", help="with --verify: just these entries")
    args = ap.parse_args(argv)
    try:
        registry = load_registry(args.path)
    except RegistryError as e:
        print(e, file=sys.stderr)
        return 1
    print(_table(registry))
    counts = {s: sum(e["status"] == s for e in registry.tokenizers) for s in STATUSES}
    print(
        f"\n{len(registry.tokenizers)} tokenizers ({', '.join(f'{n} {s}' for s, n in counts.items())}); "
        f"baselines: {', '.join(registry.baselines) or 'none'}"
    )
    if not args.verify:
        return 0
    problems = verify(registry, args.only, load=not args.no_load)
    for p in problems:
        print(f"problem: {p}", file=sys.stderr)
    print("verified: no problems" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

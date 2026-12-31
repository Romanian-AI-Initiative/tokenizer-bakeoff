# tokenizer-bakeoff

Shared Romanian test corpus and harness for comparing tokenizers on the same data: chars/token, fertility, diacritic handling, RO/EN parity and bits per byte. Part of the Romanian AI Initiative (RAI), working group G2 (data and tokenizer); results go to G1 (model and pre-training).

> **Status:** M0 (scaffold, adapters, registry) done. M1: corpus v0 built (five domains); FLORES-200 waits for a Hugging Face token. M2 (metrics) next. No results yet.

## Why

Several people in RAI have already compared tokenizers, each on different text, so their numbers can't be compared. This repo provides one held-out Romanian test corpus, split by domain, and one harness that runs every candidate tokenizer on it and reports the same metrics, per domain, with confidence intervals.

Choosing the final RAI tokenizer is **not** in scope: this repo supplies the evidence; G2 and G1 decide.

**Fewer tokens per word is not automatically better.** Phase 1 metrics measure compression only. Phase 2 trains small proxy models (~125M) per finalist and compares bits per byte, which measures modelling quality independently of the tokenizer.

## What gets measured (Phase 1)

Per tokenizer × domain × variant (`original`, `normalised`, `cedilla`, `stripped`):

| Metric | Definition |
| --- | --- |
| chars/token, bytes/token | Unicode characters (UTF-8 bytes) / tokens |
| tokens/word (fertility) | tokens / words, one fixed word regex for all tokenizers, always shown next to vocab size |
| token reduction vs baselines | 1 − tokens(candidate) / tokens(baseline), 95% paired-bootstrap interval over documents |
| RO/EN parity | tokens(RO) / tokens(EN) on FLORES-200 pairs |
| exact round-trip | share of documents where `decode(encode(x)) == x` |
| cedilla consistency | share of words where the ş-spelling and the ș-spelling give the same tokens |
| stripped-text penalty | tokens/word on `stripped` ÷ tokens/word on `normalised` |
| byte-fallback rate | share of tokens that are raw byte tokens |
| embedding cost | vocab × hidden size at 768 / 1,536 / 2,048 / 3,072 |

Special tokens (BOS/EOS) are never added when counting.

## Normalisation

The rules G2 agreed on, implemented once in [`bakeoff/normalize.py`](bakeoff/normalize.py) and shared by the corpus builder and the harness:

- Unicode NFC
- legacy cedilla ş ţ Ş Ţ (U+015F, U+0163, U+015E, U+0162) → comma-below ș ț Ș Ț (U+0219, U+021B, U+0218, U+021A)
- never lowercase, never strip diacritics

The `cedilla` and `stripped` corpus variants are generated from the normalised text (`to_cedilla`, `strip_diacritics`), never edited by hand.

## Corpus rules

- **Held out.** The test corpus is never used to train any tokenizer or model in RAI. SHA-256 hashes of every document and normalised paragraph are published so data pipelines can exclude them.
- **Licensed.** Every document records its source, source ID and licence. Text whose licence doesn't allow redistribution is not committed: the repo holds a manifest (source, ID, hash, stats) and a script that rebuilds the text.

## The corpus (v0)

[`corpus/sources.yaml`](corpus/sources.yaml) pins every source file (Hub revision and sha256) and the selection rules; `make corpus` rebuilds the same documents byte for byte. No text is committed yet: news and forum pages belong to their publishers, and whether Wikipedia's share-alike clause binds the corpus is open with G6. What is committed:

- [`corpus/manifest.jsonl`](corpus/manifest.jsonl): one line per document with source, source ID, URL, licence, register ID, crawl or dump date, sizes, diacritic rate, cedilla flag and the SHA-256 of the raw and normalised text.
- [`corpus/heldout_paragraphs.sha256`](corpus/heldout_paragraphs.sha256): SHA-256 of every normalised paragraph of 40+ characters, so RAI's data pipeline and SFT toolkit can exclude them.
- [`corpus/stats.json`](corpus/stats.json): counts per domain and for the whole FineWeb-2 test split.

| Domain | Docs | Characters | Source | Selection |
| --- | --: | --: | --- | --- |
| wiki | 2,759 | 5.0M | Wikipedia dump 2023-11-01 | pax's held-out set, same documents |
| books | 235 | 2.0M | Wikisource dump 2023-12-01 | pax's held-out set, same documents |
| legal (Wikisource stand-in) | 132 | 4.1M | Wikisource legislation pages | pax's held-out set, same documents |
| news | 355 | 1.0M | FineWeb-2 Romanian test split | 78 listed news sites (91 hosts present), at most 5% per host |
| forums / informal | 325 | 0.8M | FineWeb-2 Romanian test split | forum-like URLs plus tpu.ro, minus spam; at most 15% per host |

- **wiki, books, legal** reproduce pax's held-out set: his selection rule on the same dump files (same sha256), so the same IDs, and normalising our text gives his text byte for byte for all 3,126 documents. The difference is that the raw text is kept, so the `original` variant has the cedillas as typed (only 5 Wikipedia articles have any). pax's tokenizers were trained with these documents excluded.
- **news and forums** come from FineWeb-2's Romanian test split, which FineWeb-2 keeps out of its own training split. Sites are matched with their subdomains; the site lists are in `sources.yaml` for G2 to edit. Nothing is crawled here.
- **Mojibake** (Romanian read with the wrong code page, e.g. "informeazã", "ºtiinþã", "È™i") is dropped from the web domains and counted: 1 forum page. It isn't applied to Wikipedia and Wikisource, where the only hits are real Icelandic names and Aromanian spelling.
- **In the whole FineWeb-2 test split** (45,783 pages): 37% contain cedilla letters, 21% of pages with 500+ letters have no Romanian diacritics at all, and 0.4% are mojibake by the rule above. In the selected domains, news pages are 50% with cedillas and 22% without diacritics; forum pages 32% and 28%.
- **Not yet in:** FLORES-200 devtest for RO/EN parity (gated on the Hub with automatic approval: needs a token) and karina's linguistic set.

## Quick start

Requires Python 3.11+. Published results use Python 3.12 with the exact versions in `requirements.lock`.

```bash
make install          # .venv with pinned versions
make check            # ruff + pytest + registry check (what CI runs)
make verify-registry  # check every candidate on the Hub and load it (downloads tokenizer files, never weights)
make corpus           # build the test corpus from the pinned sources (downloads ~620 MB once)
make corpus-check     # rebuild elsewhere and fail if a committed corpus file would change
make flores           # FLORES+ devtest RO/EN for parity (gated: accept its terms and log in to the Hub first)
make results          # count every ready tokenizer whose counts are stale (JOBS=4 in parallel, ~10 min for all)
```

## Adding a tokenizer

Candidates live in [`tokenizers.yaml`](tokenizers.yaml). Add yours with a pull request: one entry, no code. For example:

```yaml
  - name: my-ro-bpe-64k                 # lower-case; names results/<name>/
    kind: hf                            # hf | tokenizers_json | sentencepiece | tiktoken | custom
    source: my-org/my-ro-bpe-64k        # Hugging Face repo id
    revision: 0123456789abcdef0123456789abcdef01234567   # full commit hash
    status: ready                       # ready | gated | planned
    group: ro-native                    # ro-native | european | multilingual | reference
    licence: apache-2.0
    vocab_size: 64000                   # every id, special tokens included
    notes: What it is and how it was trained.
```

A `tokenizer.json` or SentencePiece file can also come from a URL (pinned with `sha256`) or from a file in a Hub repo or Space (`repo`, `filename`, `revision`). Every source must be pinned, so each result can be traced to the exact tokenizer files. A format none of the kinds can load gets a small adapter in `bakeoff/custom/` (see `utf8_bytes.py`). Three exist already: `tiktoken_pickle.py` reads a nanochat `tokenizer.pkl` without running any code from the file, `roen_entity.py` runs Kamvia's clitic units from a pinned, hash-checked `clitics.py`, and `rai_superbpe.py` runs George Deac's two-stage SuperBPE (a `tokenizer.json` plus cross-word merge rules) with a re-implementation of its second stage, so no code from that repo runs. On pax's held-out documents it gives exactly the token counts published for all 12 variants, as do our adapters for `rai-bpe-*`, `neurograf-80k`, `qwen3`, `mistral-nemo` and `gemma-2`. `make verify-registry` also checks that every `hf` entry gives the same tokens as the tokenizer files in its own snapshot: transformers 5 rebuilds some tokenizers from their class rather than loading `tokenizer.json` as it is, which changed LLMic's count by +54%, umT5's by −6.6% and Salamandra's by +1.4%. Those three load their original file instead (`tokenizer.json` or the SentencePiece model). Run `make check` and `make verify-registry` before opening the PR.

Gated models (Llama 3, Gemma 3, EuroLLM-9B) run only when asked for, with a Hugging Face token and their licences accepted.

## Layout

```
tokenizers.yaml   # candidate registry (bakeoff/registry.py validates it)
bakeoff/          # harness: normalize.py, adapters.py, custom/, registry.py, corpus.py, flores.py; words.py,
                  #   variants.py, probes.py, metrics.py (what is counted), run.py (make results); bootstrap and report (coming)
corpus/           # sources.yaml, manifest.jsonl, stats.json, heldout_paragraphs.sha256; data/ is built locally, not committed
train_ref/        # quick Romanian reference BPE, later SuperBPE (M3)
proxy/            # Phase 2: proxy models, Slurm and Apptainer for FEP (M4)
results/          # results/<tokenizer>/<date>.json and summary.md (M2)
tests/
```

## Milestones

| | Content |
| --- | --- |
| M0 | Scaffold, licence, CI, adapters with tests, normaliser with tests |
| M1 | Corpus v0: Wikipedia, Wikisource, FineWeb-2 news/forum samples, FLORES; variants; manifest and hashes |
| M2 | First results for open (non-gated) tokenizers; summary table |
| M3 | Gated models, pax's and Kamvia's tokenizers, reference BPE, karina's linguistic set |
| M4 | Phase 2 proxies on FEP for the finalists, after the corpus and harness are reviewed |

## Prior art and credits

This harness reuses and builds on earlier RAI work:

- **pax-k/rai** ([repo](https://github.com/pax-k/rai)): the normaliser in `bakeoff/normalize.py` and its property tests are taken from `src/rai/text.py` (Apache-2.0); the held-out set and its selection rule (`select_heldout`, `stable_fraction`) define the wiki, books and legal domains; the tokenizer gate design (paired bootstrap, round-trip and diacritic checks) informs the metrics. See [NOTICE](NOTICE).
- **ciprianursu_** ([rai-lab](https://github.com/ursuciprian/rai-lab)): the first 10-tokenizer G2 bake-off, the cedilla audit and the linguistic stress tests.
- **Leonard Hrihoreanu**: the RAI source register (`rai-data-sources`), whose IDs each source cites.
- **pixel_core**: FLORES-200 RO/EN parity framing.
- **Kamvia** ([roen](https://github.com/Kamvia/roen), [rai-lab report](https://github.com/Kamvia/rai-lab/tree/feat/g2-roen-tokenizer/tokenization)): RO–EN tokenizers and benchmark, the clitic-unit code `roen_entity.py` runs, and most of the candidate list.
- **George Deac** ([RAI SuperBPE](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer)): the 12 two-stage SuperBPE tokenizers; `rai_superbpe.py` re-implements their second stage from `runtime.py` (Apache-2.0), and their published counts on pax's held-out set cross-check our adapters.
- **Neurograf v1** ([arXiv 2610.13134](https://arxiv.org/abs/2610.13134), §3): chars/token methodology and the Romanian byte premium.

## Licence

Code: Apache-2.0 ([LICENSE](LICENSE)). Corpus text and manifests carry the licence of their source, recorded per document.

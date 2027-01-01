# Romanian vocabulary extension proxy pilot

This pilot compares two Romanian causal language models with the same 941,696 parameters, architecture and number of padded training positions. Each seed uses the same documents in the same order and the same byte budget for both variants. The extended tokenizer adds seven technical terms. The baseline reserves the same number of embedding slots. Padding contributes zero loss.

The base BPE is trained on 4,096 fragments from the Wikipedia snapshot pinned by tokenizer-bakeoff. Data preparation excludes held-out document IDs and exact matches against the published document and paragraph hashes before extracting training fragments. Both models train on those fragments and original synthetic maintenance examples. Evaluation uses 48 excerpts from each of the five held-out corpus domains and 12 separate technical examples. Both tokenizers round-trip every used fragment.

## Reproduce

From the repository root, use Python 3.12 and the lock file via the normal project setup. The training and evaluation inputs are generated locally under the ignored corpus data directory.

```sh
make install
make corpus
.venv/bin/python experiments/proxy/prepare.py \
  --corpus corpus --out corpus/data/proxy-pilot

uv venv --python 3.12 /tmp/rai-proxy-venv
uv pip install --python /tmp/rai-proxy-venv/bin/python \
  'torch==2.8.0' 'tokenizers==0.23.3' 'numpy==2.6.0'

/tmp/rai-proxy-venv/bin/python experiments/proxy/train.py \
  --data corpus/data/proxy-pilot > /tmp/rai-proxy-metrics.json
```

## Results

Bits per byte. The general column pools bytes across the five corpus domains.

| Seed | Technical base | Technical extended | General base | General extended |
| --- | ---: | ---: | ---: | ---: |
| 12 | 4.0809 | 3.2556 | 4.4516 | 4.4368 |
| 42 | 4.1476 | 3.3112 | 4.5874 | 4.4629 |

The technical evaluation uses original sentences that deliberately include terms seen during training. This CPU-scale pilot measures the effect of this vocabulary extension on those inputs. The planned M4 comparison uses finalist tokenizers and proxy models of roughly 125M parameters under a matched compute budget.

See [aggregate metrics and input hashes](pilot-metrics.json).

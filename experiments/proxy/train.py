"""Train equal-shape Romanian causal models and score held-out UTF-8 bytes."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, positions, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, positions, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attention.transpose(1, 2).reshape(batch, positions, width))
        return x + self.ff(x)


class Proxy(nn.Module):
    def __init__(self, capacity: int, width: int, layers: int, heads: int, context: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(capacity, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device)
        h = self.blocks(self.embed(x) + self.position(positions))
        return F.linear(self.norm(h), self.embed.weight)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def get_tokenizers(rows, vocab_size, candidates):
    base = Tokenizer(models.BPE())
    base.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    base.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[PAD]", "[BOS]"],
        show_progress=False,
    )
    base.train_from_iterator((row["text"] for row in rows if row["id"].startswith("wiki-")), trainer)
    expanded = Tokenizer.from_str(base.to_str())
    terms = [term for term in candidates if len(base.encode(term).ids) > 1]
    if not terms:
        raise ValueError("The fixed base vocabulary already encodes all proposed domain additions.")
    assert expanded.add_tokens([AddedToken(term, single_word=True) for term in terms]) == len(terms)
    return {"base": base, "expanded": expanded}, terms


def encode(tokenizer, rows, context):
    encoded = tokenizer.encode_batch([row["text"] for row in rows], add_special_tokens=False)
    for row, item in zip(rows, encoded, strict=True):
        if not 0 < len(item.ids) <= context or tokenizer.decode(item.ids) != row["text"]:
            raise ValueError(f"{row['id']}: incomplete or non-reversible tokenisation.")
    return [item.ids for item in encoded]


def batch(ids, rows, context, device):
    x = torch.zeros((len(rows), context), dtype=torch.long)
    y = torch.full((len(rows), context), -100, dtype=torch.long)
    for i, index in enumerate(rows):
        seq = ids[index]
        x[i, : len(seq)] = torch.tensor([1, *seq[:-1]])
        y[i, : len(seq)] = torch.tensor(seq)
    return x.to(device), y.to(device)


def loss(model, x, y, reduction):
    return F.cross_entropy(model(x).transpose(1, 2), y, reduction=reduction)


@torch.inference_mode()
def evaluate(model, ids, rows, args):
    model.eval()
    totals = defaultdict(lambda: {"nll_nats": 0.0, "bytes": 0, "tokens": 0, "examples": 0})
    for start in range(0, len(rows), args.batch):
        group = list(range(start, min(start + args.batch, len(rows))))
        x, y = batch(ids, group, args.context, args.device)
        nll = loss(model, x, y, "none").sum(dim=1).cpu().tolist()
        for index, nats in zip(group, nll, strict=True):
            row = rows[index]
            entry = totals[row["domain"]]
            entry["nll_nats"] += nats
            entry["bytes"] += len(row["text"].encode("utf-8"))
            entry["tokens"] += len(ids[index])
            entry["examples"] += 1
    for entry in totals.values():
        entry["bits_per_byte"] = entry["nll_nats"] / (math.log(2) * entry["bytes"])
    return dict(totals)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    train = read_rows(args.data / "train.jsonl")
    evaluation = read_rows(args.data / "eval.jsonl")
    candidates = json.loads((args.data / "terms.json").read_text())
    tokenizers, terms = get_tokenizers(train, args.vocab_size, candidates)
    train_ids = {name: encode(tok, train, args.context) for name, tok in tokenizers.items()}
    eval_ids = {name: encode(tok, evaluation, args.context) for name, tok in tokenizers.items()}
    capacity = tokenizers["expanded"].get_vocab_size()
    results = []
    for seed in args.seeds:
        rng = random.Random(seed)
        sample = [rng.sample(range(len(train)), args.batch) for _ in range(args.steps)]
        bytes_seen = sum(len(train[i]["text"].encode("utf-8")) for group in sample for i in group)
        for name in tokenizers:
            torch.manual_seed(seed)
            model = Proxy(capacity, args.width, args.layers, args.heads, args.context).to(args.device)
            optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
            totals = 0.0
            running_bytes = 0
            for i, indexes in enumerate(sample, 1):
                x, y = batch(train_ids[name], indexes, args.context, args.device)
                optimiser.zero_grad(set_to_none=True)
                nll = loss(model, x, y, "sum")
                (nll / (args.batch * args.context)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                totals += nll.detach().item()
                running_bytes += sum(len(train[index]["text"].encode("utf-8")) for index in indexes)
                if i % 80 == 0 or i == len(sample):
                    print(
                        f"seed={seed} variant={name} step={i}/{args.steps} "
                        f"train_bpb={totals / (math.log(2) * running_bytes):.4f}",
                        file=sys.stderr,
                        flush=True,
                    )
            params = sum(param.numel() for param in model.parameters())
            results.append(
                {
                    "seed": seed,
                    "variant": name,
                    "parameters": params,
                    "training_bytes": bytes_seen,
                    "training_tokens": sum(len(train_ids[name][i]) for group in sample for i in group),
                    "padded_training_positions": args.batch * args.steps * args.context,
                    "eval": evaluate(model, eval_ids[name], evaluation, args),
                }
            )
    config = {**vars(args), "data": str(args.data)}
    return {
        "torch": torch.__version__,
        "config": config,
        "hashes": {
            key: hashlib.sha256((args.data / key).read_bytes()).hexdigest()
            for key in ("train.jsonl", "eval.jsonl", "terms.json")
        },
        "reserved_vocabulary_size": capacity,
        "added_terms": terms,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 42])
    args = parser.parse_args()
    if args.width % args.heads:
        parser.error("--width must be divisible by --heads")
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

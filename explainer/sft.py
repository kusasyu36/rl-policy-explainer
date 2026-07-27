"""SFT — プロンプト部分をマスクした教師あり学習。

損失はコンプリーション (説明文 + EOS) のトークンにのみかける。

実行:
    python -m explainer.sft --steps 1500 --out artifacts/sft.pt
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import EOS, Config, TinyLM, Vocab, pick_device


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]


def make_example(vocab: Vocab, row: dict, block_size: int):
    p = vocab.encode(row["prompt"])
    c = vocab.encode(row["completion"]) + [vocab.stoi[EOS]]
    ids = (p + c)[-block_size:]
    n_prompt = len(ids) - len(c)
    x = ids[:-1]
    y = ids[1:]
    # プロンプト部分の教師信号は無視 (-100)
    y = [-100] * (n_prompt - 1) + y[n_prompt - 1:]
    return x, y


def batchify(examples, device):
    maxlen = max(len(x) for x, _ in examples)
    X = torch.zeros(len(examples), maxlen, dtype=torch.long)
    Y = torch.full((len(examples), maxlen), -100, dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X.to(device), Y.to(device)


def train(
    train_rows: list[dict],
    val_rows: list[dict],
    steps: int = 1500,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 0,
    device: str | None = None,
    log_every: int = 100,
) -> tuple[TinyLM, Vocab, list[float]]:
    device = device or pick_device()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    all_texts = [r["prompt"] + r["completion"] for r in train_rows + val_rows]
    vocab = Vocab.build(all_texts)
    cfg = Config(vocab_size=len(vocab))
    model = TinyLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    losses: list[float] = []
    model.train()
    for step in range(steps):
        rows = [train_rows[rng.randrange(len(train_rows))] for _ in range(batch_size)]
        X, Y = batchify([make_example(vocab, r, cfg.block_size) for r in rows], device)
        logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step+1}/{steps} loss {sum(losses[-log_every:])/log_every:.4f}")
    return model, vocab, losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("artifacts/sft.pt"))
    args = ap.parse_args()

    train_rows = load_jsonl(args.data / "train.jsonl")
    val_rows = load_jsonl(args.data / "val.jsonl")
    model, vocab, losses = train(
        train_rows, val_rows, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, seed=args.seed,
    )
    print(f"params={model.num_params():,} final_loss={losses[-1]:.4f}")
    model.save(args.out)
    vocab.save(args.out.with_suffix(".vocab.json"))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()

"""評価 — 意図一致率と検証器報酬でチェックポイントを比較する。

実行:
    python -m explainer.evaluate --ckpt artifacts/sft.pt artifacts/grpo.pt
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from .model import TinyLM, Vocab, pick_device
from .sft import load_jsonl
from .verify import score


def evaluate(model: TinyLM, vocab: Vocab, rows: list[dict]) -> dict:
    ms, avoids, rewards, wf = [], [], [], []
    for row in rows:
        text = model.generate(vocab, row["prompt"], temperature=0.0)
        s = score(text, row["milestone"], row["avoid"])
        ms.append(s.milestone_ok)
        avoids.append(s.avoid_ok)
        rewards.append(s.reward)
        wf.append(s.wellformed)
    return {
        "n": len(rows),
        "milestone_acc": round(statistics.mean(ms), 3),
        "avoid_acc": round(statistics.mean(avoids), 3),
        "wellformed": round(statistics.mean(wf), 3),
        "mean_reward": round(statistics.mean(rewards), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--show-samples", type=int, default=0)
    args = ap.parse_args()

    device = pick_device()
    val = load_jsonl(args.data / "val.jsonl")
    train = load_jsonl(args.data / "train.jsonl")

    print(f"{'checkpoint':<24} {'split':<6} {'意図一致':>8} {'回避一致':>8} {'整形':>6} {'報酬':>6}")
    for ckpt in args.ckpt:
        model = TinyLM.load(ckpt, device)
        vocab = Vocab.load(ckpt.with_suffix(".vocab.json"))
        for name, rows in [("train", train), ("val", val)]:
            r = evaluate(model, vocab, rows)
            print(
                f"{ckpt.name:<24} {name:<6} {r['milestone_acc']:>8.1%} "
                f"{r['avoid_acc']:>8.1%} {r['wellformed']:>6.1%} {r['mean_reward']:>6.2f}"
            )
        if args.show_samples:
            print("--- 生成例 (val) ---")
            for row in val[: args.show_samples]:
                text = model.generate(vocab, row["prompt"], temperature=0.0)
                print(f"  正解: {row['completion']}")
                print(f"  生成: {text}\n")


if __name__ == "__main__":
    main()

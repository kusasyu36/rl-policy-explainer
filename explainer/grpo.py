"""GRPO (Group Relative Policy Optimization) — 検証器報酬で SFT モデルを強化学習。

DeepSeekMath (Shao et al., 2024) の GRPO を最小構成で実装する:
    1. 各プロンプトに対して G 個のコンプリーションをサンプリング
    2. 検証器 (verify.score) で報酬を計算
    3. グループ内で正規化した相対アドバンテージ A_i = (r_i - mean) / std
    4. 損失 L = -Σ A_i · log π(completion_i | prompt) + β·KL(π‖π_ref)

価値関数 (critic) を持たないのが GRPO の特徴。KL は参照モデル (SFT 直後の
凍結コピー) とのトークン平均 logprob 差で近似する。

実行:
    python -m explainer.grpo --sft artifacts/sft.pt --iters 40 --out artifacts/grpo.pt
"""
from __future__ import annotations

import argparse
import copy
import random
import statistics
from pathlib import Path

import torch

from .model import TinyLM, Vocab, pick_device
from .sft import load_jsonl
from .verify import score


def grpo_train(
    model: TinyLM,
    vocab: Vocab,
    rows: list[dict],
    iters: int = 40,
    group_size: int = 8,
    prompts_per_iter: int = 8,
    lr: float = 5e-5,
    beta_kl: float = 0.02,
    temperature: float = 0.9,
    seed: int = 0,
    log_every: int = 5,
) -> list[dict]:
    rng = random.Random(seed)
    # サンプリングは常に CPU 側で行う (model.generate が probs を CPU に寄せる)
    gen = torch.Generator()
    gen.manual_seed(seed)

    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history: list[dict] = []

    for it in range(iters):
        batch = [rows[rng.randrange(len(rows))] for _ in range(prompts_per_iter)]
        losses = []
        rewards_all = []

        opt.zero_grad()
        for row in batch:
            # 1. グループサンプリング
            samples = [
                model.generate(vocab, row["prompt"], temperature=temperature, generator=gen)
                for _ in range(group_size)
            ]
            rewards = [
                score(s, row["milestone"], row["avoid"]).reward for s in samples
            ]
            rewards_all.extend(rewards)

            mean_r = statistics.mean(rewards)
            std_r = statistics.pstdev(rewards)
            if std_r < 1e-6:
                continue  # 全サンプル同報酬なら学習信号なし

            # 2. 相対アドバンテージで方策勾配 (+ KL 正則化)
            model.train()
            for s, r in zip(samples, rewards):
                adv = (r - mean_r) / std_r
                n_tok = max(len(s) + 1, 1)
                logp = model.completion_logprob(vocab, row["prompt"], s)
                with torch.no_grad():
                    logp_ref = ref.completion_logprob(vocab, row["prompt"], s)
                kl = (logp - logp_ref) / n_tok  # トークン平均の logratio ≈ KL 推定
                loss = (-adv * logp / n_tok + beta_kl * kl) / (group_size * prompts_per_iter)
                loss.backward()
                losses.append(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        mean_reward = statistics.mean(rewards_all) if rewards_all else 0.0
        history.append({"iter": it + 1, "mean_reward": mean_reward})
        if log_every and (it + 1) % log_every == 0:
            print(f"iter {it+1}/{iters} mean_reward {mean_reward:.3f}")
    return history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", type=Path, default=Path("artifacts/sft.pt"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("artifacts/grpo.pt"))
    args = ap.parse_args()

    device = pick_device()
    model = TinyLM.load(args.sft, device)
    vocab = Vocab.load(args.sft.with_suffix(".vocab.json"))
    rows = load_jsonl(args.data / "train.jsonl")

    history = grpo_train(
        model, vocab, rows,
        iters=args.iters, group_size=args.group_size,
        lr=args.lr, beta_kl=args.beta_kl, seed=args.seed,
    )
    print(f"報酬推移: {history[0]['mean_reward']:.3f} → {history[-1]['mean_reward']:.3f}")
    model.save(args.out)
    vocab.save(args.out.with_suffix(".vocab.json"))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()

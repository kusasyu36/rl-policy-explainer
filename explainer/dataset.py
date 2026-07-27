"""SFT 用データセット生成。

入力  = 盤面の ASCII 描画 (render) + "意図:"
出力  = 意図の説明文 (intent.explanation_text)

全ての到達可能状態 (存在可能セル × has_key) を列挙して生成するので、
train/val 分割は状態単位で行う (同一状態のリークなし)。

実行:
    python -m explainer.dataset --qtable artifacts/qtable.json --out data/
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .gridworld import GridWorld, State
from .intent import explanation_text, intent_of

PROMPT_SUFFIX = "\n意図:"
EOS = "\x00"  # 生成打ち切り用の終端文字


def reachable_states(env: GridWorld, start: State = (1, 1, False)) -> set[State]:
    """開始状態から実際に到達できる状態集合 (BFS)。

    例: ゴール部屋に鍵なしで立つ状態は物理的に発生しないので除外される。
    """
    seen = {start}
    frontier = [start]
    while frontier:
        s = frontier.pop()
        for a in range(4):
            res = env.step(s, a)
            if res.done:
                continue
            if res.state not in seen:
                seen.add(res.state)
                frontier.append(res.state)
    return seen


def enumerate_states(env: GridWorld) -> list[State]:
    reachable = reachable_states(env)
    out = []
    for (x, y) in env.free_cells():
        cell = env.cell(x, y)
        if cell in "DG":     # ドア/ゴール上は説明対象外 (通過・終了マス)
            continue
        for has_key in (False, True):
            if (x, y, has_key) in reachable:
                out.append((x, y, has_key))
    return out


def build_pairs(env: GridWorld, q: dict) -> list[dict]:
    pairs = []
    for s in enumerate_states(env):
        intent = intent_of(env, q, s)
        pairs.append({
            "state": list(s),
            "prompt": env.render(s) + PROMPT_SUFFIX,
            "completion": explanation_text(intent),
            "milestone": intent.milestone,
            "avoid": intent.avoid,
        })
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable", type=Path, default=Path("artifacts/qtable.json"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--val-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = GridWorld()
    q = json.loads(args.qtable.read_text(encoding="utf-8"))
    pairs = build_pairs(env, q)

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = int(len(pairs) * args.val_ratio)
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        p = args.out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        from collections import Counter
        dist = Counter(r["milestone"] for r in rows)
        print(f"{name}: {len(rows)}件 {dict(dist)} avoid={sum(r['avoid'] for r in rows)} → {p}")


if __name__ == "__main__":
    main()

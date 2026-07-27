"""表形式 Q 学習 — 説明対象となる「凍結方策」を作る。

実行:
    python -m explainer.qlearn --episodes 3000 --out artifacts/qtable.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .gridworld import ACTIONS, GridWorld, State


def state_key(s: State) -> str:
    return f"{s[0]},{s[1]},{int(s[2])}"


def train(
    env: GridWorld,
    episodes: int = 3000,
    alpha: float = 0.3,
    gamma: float = 0.97,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    max_steps: int = 120,
    seed: int = 0,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    q: dict[str, list[float]] = {}

    def q_of(s: State) -> list[float]:
        return q.setdefault(state_key(s), [0.0] * len(ACTIONS))

    starts = [c for c in env.free_cells() if env.cell(*c) == "."]
    for ep in range(episodes):
        eps = eps_start + (eps_end - eps_start) * ep / max(episodes - 1, 1)
        s = env.reset(rng.choice(starts))
        for _ in range(max_steps):
            qs = q_of(s)
            a = rng.randrange(len(ACTIONS)) if rng.random() < eps else qs.index(max(qs))
            res = env.step(s, a)
            target = res.reward + (0.0 if res.done else gamma * max(q_of(res.state)))
            qs[a] += alpha * (target - qs[a])
            s = res.state
            if res.done:
                break
    return q


def greedy_action(q: dict[str, list[float]], s: State) -> int:
    qs = q.get(state_key(s))
    if qs is None:
        return 0
    return qs.index(max(qs))


def rollout(env: GridWorld, q: dict[str, list[float]], start: State, max_steps: int = 60):
    """凍結方策の greedy 軌跡を返す。"""
    traj = [start]
    s = start
    total = 0.0
    for _ in range(max_steps):
        a = greedy_action(q, s)
        res = env.step(s, a)
        total += res.reward
        s = res.state
        traj.append(s)
        if res.done:
            break
    return traj, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("artifacts/qtable.json"))
    args = ap.parse_args()

    env = GridWorld()
    q = train(env, episodes=args.episodes, seed=args.seed)

    # 学習結果の確認: スタート (1,1) からの greedy 軌跡
    traj, total = rollout(env, q, env.reset((1, 1)))
    reached_goal = traj[-1][:2] == env.goal_pos
    print(f"episodes={args.episodes} 軌跡長={len(traj)-1} 収益={total:.0f} ゴール到達={reached_goal}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(q), encoding="utf-8")
    print(f"Q-table 保存: {args.out} ({len(q)} states)")


if __name__ == "__main__":
    main()

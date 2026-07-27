"""意図の正解ラベル抽出 — 凍結方策の Q テーブルから機械的に決める。

「この状態でエージェントが何を狙っているか」を、greedy 軌跡を先読みして
最初に到達するマイルストーンで定義する:

    key  — 鍵をまだ持っておらず、先読みで鍵マスに到達する
    door — 鍵を持っていて、先読みでドアを通過する
    goal — 先読みでゴールに到達する (ドア通過後)

さらに、狙い先への直進方向が落とし穴で塞がれているのに別方向を選んでいる
場合は「回避 (avoid)」フラグを立てる。

このラベルは人手アノテーション不要で、検証器 (verify.py) の正解にもなる。
"""
from __future__ import annotations

from dataclasses import dataclass

from .gridworld import ACTIONS, GridWorld, State
from .qlearn import greedy_action

MILESTONE_JA = {"key": "鍵", "door": "ドア", "goal": "ゴール"}


@dataclass(frozen=True)
class Intent:
    milestone: str        # key / door / goal
    avoid: bool           # 落とし穴回避の迂回中か
    action: int           # この状態で方策が選ぶ行動


def milestone_of(env: GridWorld, q: dict, state: State, max_steps: int = 60) -> str:
    """greedy 先読みで最初に到達するマイルストーン。"""
    s = state
    for _ in range(max_steps):
        a = greedy_action(q, s)
        res = env.step(s, a)
        ns = res.state
        if not s[2] and ns[2]:
            return "key"
        if ns[:2] == env.door_pos:
            return "door"
        if ns[:2] == env.goal_pos:
            return "goal"
        if res.done:
            break
        s = ns
    # 先読みで何にも届かない場合 (未学習状態など) は現在の所持状況から推定
    return "goal" if state[2] else "key"


def target_pos(env: GridWorld, milestone: str) -> tuple[int, int]:
    return {"key": env.key_pos, "door": env.door_pos, "goal": env.goal_pos}[milestone]


def is_avoiding(env: GridWorld, state: State, action: int, milestone: str) -> bool:
    """狙い先への直進方向が落とし穴で、実際は別の行動を選んでいるか。"""
    x, y, _ = state
    tx, ty = target_pos(env, milestone)
    dx, dy = tx - x, ty - y
    # 差が大きい軸方向を「直進方向」とみなす
    if abs(dx) >= abs(dy) and dx != 0:
        straight = 3 if dx > 0 else 2
    elif dy != 0:
        straight = 1 if dy > 0 else 0
    else:
        return False
    sx, sy = ACTIONS[straight]
    blocked_by_pit = env.cell(x + sx, y + sy) == "P"
    return blocked_by_pit and action != straight


def intent_of(env: GridWorld, q: dict, state: State) -> Intent:
    a = greedy_action(q, state)
    m = milestone_of(env, q, state)
    return Intent(milestone=m, avoid=is_avoiding(env, state, a, m), action=a)


def explanation_text(intent: Intent) -> str:
    """正解意図 → 教師データの説明文 (テンプレート)。"""
    ja = MILESTONE_JA[intent.milestone]
    base = {
        "key": "まず鍵を取りに向かっている。",
        "door": "鍵を持っているので、ドアを開けに向かっている。",
        "goal": "ゴールへ向かっている。",
    }[intent.milestone]
    if intent.avoid:
        return f"{ja}へ直進すると落とし穴があるため、迂回しながら{base}"
    return base

"""検証器 — 生成された説明文をプログラムで採点する (GRPO の報酬)。

正解意図は Q テーブルから機械的に決まるので、報酬も人手なしで計算できる。

    milestone 一致: +1.0 (不一致/判定不能: 0)
    回避 (avoid) の言及一致: +0.25 / 誤って回避に言及: -0.25
    整形 (「。」で終わる・60字以内): +0.25
"""
from __future__ import annotations

from dataclasses import dataclass

# 生成文からマイルストーンを判定するための表現 (テンプレートに対応)
_MARKERS = [
    ("key", "取りに向かっ"),
    ("door", "開けに向かっ"),
    ("goal", "ゴールへ向かっ"),
]
AVOID_MARKERS = ("迂回", "避け")


def classify_milestone(text: str) -> str | None:
    hits = [m for m, marker in _MARKERS if marker in text]
    if len(hits) == 1:
        return hits[0]
    return None  # 言及なし or 複数言及 (曖昧) は判定不能


def mentions_avoid(text: str) -> bool:
    return any(m in text for m in AVOID_MARKERS)


@dataclass(frozen=True)
class Score:
    reward: float
    milestone_ok: bool
    avoid_ok: bool
    wellformed: bool


def score(text: str, expected_milestone: str, expected_avoid: bool) -> Score:
    milestone_ok = classify_milestone(text) == expected_milestone
    r = 1.0 if milestone_ok else 0.0

    avoid_mentioned = mentions_avoid(text)
    avoid_ok = avoid_mentioned == expected_avoid
    if expected_avoid and avoid_mentioned:
        r += 0.25
    elif not expected_avoid and avoid_mentioned:
        r -= 0.25

    wellformed = text.strip().endswith("。") and 0 < len(text.strip()) <= 60
    if wellformed:
        r += 0.25

    return Score(reward=r, milestone_ok=milestone_ok, avoid_ok=avoid_ok, wellformed=wellformed)

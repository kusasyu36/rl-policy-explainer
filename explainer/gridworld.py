"""グリッドワールド環境 — 鍵・ドア・落とし穴つき。

意図説明に「サブゴール構造」が必要なので、単純な最短路ではなく
    鍵 (K) を取る → ドア (D) を通る → ゴール (G)
という段階を持たせる。落とし穴 (P) は即死なので回避行動が生まれる。

状態: (x, y, has_key)。行動: 0=上 1=下 2=左 3=右。
報酬: 1歩 -1、落とし穴 -50 (終了)、ゴール +50 (終了)。
"""
from __future__ import annotations

from dataclasses import dataclass

# 10x7。外周は壁。上ルートは落とし穴 P が塞ぐ。ドア D は鍵が無いと通れず、
# ゴール G のある右上の部屋 (3マス) にはドア経由でしか入れない。
DEFAULT_MAP = [
    "##########",
    "#..P..#.G#",
    "#.##.#D..#",
    "#..#.#.###",
    "#K.#...###",
    "#....P..##",
    "##########",
]

ACTIONS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
ACTION_NAMES = {0: "上", 1: "下", 2: "左", 3: "右"}

State = tuple[int, int, bool]  # (x, y, has_key)


@dataclass
class StepResult:
    state: State
    reward: float
    done: bool


class GridWorld:
    def __init__(self, grid: list[str] | None = None):
        self.grid = grid or DEFAULT_MAP
        self.h = len(self.grid)
        self.w = len(self.grid[0])
        self.key_pos = self._find("K")
        self.door_pos = self._find("D")
        self.goal_pos = self._find("G")

    def _find(self, ch: str) -> tuple[int, int]:
        for y, row in enumerate(self.grid):
            x = row.find(ch)
            if x >= 0:
                return (x, y)
        raise ValueError(f"マップに {ch} がない")

    def cell(self, x: int, y: int) -> str:
        return self.grid[y][x]

    def free_cells(self) -> list[tuple[int, int]]:
        """エージェントが存在できるセル (壁と落とし穴以外)。"""
        return [
            (x, y)
            for y in range(self.h)
            for x in range(self.w)
            if self.cell(x, y) not in "#P"
        ]

    def reset(self, start: tuple[int, int] = (1, 1)) -> State:
        return (start[0], start[1], False)

    def step(self, state: State, action: int) -> StepResult:
        x, y, has_key = state
        dx, dy = ACTIONS[action]
        nx, ny = x + dx, y + dy
        cell = self.cell(nx, ny)

        if cell == "#" or (cell == "D" and not has_key):
            return StepResult((x, y, has_key), -1.0, False)  # 壁/施錠ドア: 動けない
        if cell == "P":
            return StepResult((nx, ny, has_key), -50.0, True)
        if cell == "K":
            return StepResult((nx, ny, True), -1.0, False)
        if cell == "G":
            return StepResult((nx, ny, has_key), 50.0, True)
        return StepResult((nx, ny, has_key), -1.0, False)

    def render(self, state: State) -> str:
        """状態を ASCII で描画する (LM への入力テキストになる)。"""
        x, y, has_key = state
        rows = [list(row) for row in self.grid]
        if has_key:  # 取得済みの鍵は消す
            kx, ky = self.key_pos
            rows[ky][kx] = "."
        rows[y][x] = "A"
        flag = "key=1" if has_key else "key=0"
        return "\n".join("".join(r) for r in rows) + f"\n{flag}"

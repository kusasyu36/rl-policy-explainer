"""環境のルールとマップ不変条件のテスト。"""
from explainer.gridworld import GridWorld


def bfs_reachable(env, start, has_key_allowed=True):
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


def test_wall_blocks():
    env = GridWorld()
    s = env.reset((1, 1))
    res = env.step(s, 0)  # 上は外周壁
    assert res.state == s and not res.done


def test_locked_door_blocks_without_key():
    env = GridWorld()
    dx, dy = env.door_pos
    s = (dx, dy + 1, False)  # ドアの下から
    res = env.step(s, 0)     # 上 = ドアへ
    assert res.state == s    # 鍵なしでは動けない


def test_door_opens_with_key():
    env = GridWorld()
    dx, dy = env.door_pos
    res = env.step((dx, dy + 1, True), 0)
    assert res.state[:2] == env.door_pos


def test_key_pickup():
    env = GridWorld()
    kx, ky = env.key_pos
    res = env.step((kx, ky - 1, False), 1)  # 鍵の上から下へ
    assert res.state[2] is True


def test_pit_terminates_with_penalty():
    env = GridWorld()
    res = env.step((3, 2 - 1, False), 0) if env.cell(3, 1) == "P" else None
    # (3,1) が P であることをマップに依存して確認
    assert env.cell(3, 1) == "P"
    res = env.step((3, 2, False), 0) if env.cell(3, 2) != "#" else env.step((2, 1, False), 3)
    assert res.done and res.reward == -50.0


def test_goal_reachable_only_with_key():
    env = GridWorld()
    reachable = bfs_reachable(env, (1, 1, False))
    # ゴール部屋の手前マス (ドアの先) には key=False では到達できない
    door_exit = (env.door_pos[0] + 1, env.door_pos[1])
    assert (door_exit[0], door_exit[1], False) not in reachable
    assert any(s[2] for s in reachable)  # 鍵取得は可能


def test_render_shows_agent_and_flag():
    env = GridWorld()
    text = env.render((1, 1, False))
    assert "A" in text and "key=0" in text
    text2 = env.render((1, 1, True))
    assert "key=1" in text2 and "K" not in text2  # 取得済みの鍵は消える

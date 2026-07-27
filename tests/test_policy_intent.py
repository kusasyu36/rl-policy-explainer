"""Q学習・意図ラベル・データセットのテスト。"""
import random

from explainer.dataset import build_pairs, enumerate_states, reachable_states
from explainer.gridworld import GridWorld
from explainer.intent import explanation_text, intent_of, milestone_of
from explainer.qlearn import rollout, train


def make_policy():
    env = GridWorld()
    q = train(env, episodes=2000, seed=0)
    return env, q


def test_policy_reaches_goal():
    env, q = make_policy()
    traj, total = rollout(env, q, env.reset((1, 1)))
    assert traj[-1][:2] == env.goal_pos
    assert total > 0


def test_intent_labels_cover_milestones():
    env, q = make_policy()
    labels = {milestone_of(env, q, s) for s in enumerate_states(env)}
    assert labels == {"key", "door", "goal"}


def test_keyless_start_targets_key():
    env, q = make_policy()
    assert milestone_of(env, q, (1, 1, False)) == "key"


def test_goal_room_targets_goal():
    env, q = make_policy()
    dx, dy = env.door_pos
    assert milestone_of(env, q, (dx + 1, dy, True)) == "goal"


def test_unreachable_states_excluded():
    env = GridWorld()
    reach = reachable_states(env)
    dx, dy = env.door_pos
    assert (dx + 1, dy, False) not in reach  # 鍵なしでゴール部屋は不可能
    states = enumerate_states(env)
    assert all(s in reach for s in states)


def test_explanation_text_mentions_milestone():
    from explainer.intent import Intent
    assert "鍵" in explanation_text(Intent("key", False, 0))
    assert "ドア" in explanation_text(Intent("door", False, 0))
    assert "ゴール" in explanation_text(Intent("goal", False, 0))
    assert "迂回" in explanation_text(Intent("key", True, 0))


def test_build_pairs_consistent():
    env, q = make_policy()
    pairs = build_pairs(env, q)
    assert len(pairs) >= 30
    for p in pairs:
        intent = intent_of(env, q, tuple(p["state"]))
        assert p["milestone"] == intent.milestone
        assert p["completion"] == explanation_text(intent)
        assert p["prompt"].endswith("意図:")
